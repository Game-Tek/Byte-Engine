//! Lowers BEMX material graphs into BESL shader bodies for evaluation, hits, coverage, displacement, decals, and impostors.

use besl::parser::Node;
use resource_management::asset::impostor::IMPOSTOR_PROPERTIES;
use resource_management::formats::bemx::{
	self,
	besl::{Backdrop, Coordinates, Expression, Input, LowerError, Lowering, March, ScreenAxis, Stage, component, construct},
};
use resource_management::shader::program::{MaterialParameter, ParameterKind};

use super::ast::MaterialReconstructionFeatures;
use crate::rendering::pipelines::visibility::layout::MAX_MATERIAL_FIELDS;

/// BEMX lowering stage for material evaluation and ray hits, tracking optional attributes (UVs, tangent frame) so prefixes omit unused work.
struct MaterialStage<'a> {
	graph: &'a bemx::Graph,
	parameters: &'a [MaterialParameter],
	features: MaterialReconstructionFeatures,
	/// Whether the stage shades a ray tracing hit rather than a pixel.
	hit: bool,
	/// True for anisotropic channels (`base_color`, `normal`), false for isotropic explicit-LOD auxiliary channels.
	anisotropic: bool,
}

impl<'a> MaterialStage<'a> {
	/// Returns a `vec3f` reading the half-precision tangent-frame axis `axis`.
	fn tangent_frame_axis(&mut self, axis: &'static str) -> Node<'a> {
		self.features.reads_tangent_frame = true;

		Node::call("vec3f", vec![Node::member_expression(axis)])
	}
}

impl<'a> Stage<'a> for MaterialStage<'a> {
	fn input(&mut self, input: Input) -> Option<Node<'a>> {
		Some(match input {
			Input::Position => Node::member_expression("world_space_vertex_position"),
			Input::Normal => Node::member_expression("N"),
			Input::View => Node::member_expression("V"),
			Input::Tangent => self.tangent_frame_axis("T"),
			Input::Bitangent => self.tangent_frame_axis("B"),
			Input::TexCoord => {
				self.features.reads_uv = true;

				Node::member_expression("vertex_uv")
			}
			Input::Time => frame_time(),
			// A hit lies at no place on the screen, so it reads the screen's middle.
			Input::ScreenPosition if self.hit => bemx::besl::constant(&bemx::Value::Vector2([0.5, 0.5])),
			// Map pixel-center NDC to [0, 1] top-left screen coordinates.
			Input::ScreenPosition => Node::call(
				"vec2f",
				[("x", "+"), ("y", "-")]
					.into_iter()
					.map(|(lane, sign)| {
						let half = Node::operator(
							"*",
							Node::accessor(Node::member_expression("nc"), Node::member_expression(lane)),
							Node::literal_expression("0.5"),
						);

						Node::operator(sign, Node::literal_expression("0.5"), half)
					})
					.collect(),
			),
		})
	}

	fn difference(&mut self, input: Input, axis: ScreenAxis) -> Option<Node<'a>> {
		let name = match input {
			Input::Position => {
				self.features.reads_position_difference = true;

				["position_derivative_x", "position_derivative_y"]
			}
			Input::TexCoord => {
				self.features.reads_uv = true;

				["uv_derivative_x", "uv_derivative_y"]
			}
			// Screen position step is 0 on hits, else half the 2-unit NDC step per pixel.
			Input::ScreenPosition => {
				let step = if self.hit {
					Node::literal_expression("0.0")
				} else {
					let ndc_step = Node::member_expression(["ndc_step_x", "ndc_step_y"][axis as usize]);

					Node::operator("*", ndc_step, Node::literal_expression("0.5"))
				};
				let zero = Node::literal_expression("0.0");

				return Some(Node::call(
					"vec2f",
					match axis {
						ScreenAxis::X => vec![step, zero],
						ScreenAxis::Y => vec![zero, step],
					},
				));
			}
			Input::Normal | Input::Tangent | Input::Bitangent | Input::View | Input::Time => return None,
		};

		Some(Node::member_expression(name[axis as usize]))
	}

	fn backdrop(&mut self, backdrop: Backdrop, at: Node<'a>) -> Option<Node<'a>> {
		let evaluation = || Node::member_expression("material_evaluation");
		// Material evaluation reads its sink's camera; ray hits, which no sink owns, read the frame-wide one in view 0.
		let hit = self.hit;
		let camera = || {
			let views = Node::accessor(scene_member("views"), Node::member_expression("views"));
			let index = if hit {
				Node::literal_expression("0")
			} else {
				Node::accessor(
					Node::member_expression("push_constant"),
					Node::member_expression("camera_view"),
				)
			};
			Node::accessor(views, Node::sentence(vec![index]))
		};

		Some(match (backdrop, self.hit) {
			// Rays see no scene behind the surfaces they hit.
			(Backdrop::Color, true) => bemx::besl::constant(&bemx::Value::Vector3([0.0, 0.0, 0.0])),
			(Backdrop::Position, true) => Node::operator(
				"-",
				Node::member_expression("world_space_vertex_position"),
				Node::operator(
					"*",
					Node::member_expression("V"),
					Node::accessor(camera(), Node::member_expression("far")),
				),
			),
			// The copy holds light multiplied by exposure, and emission is light before it.
			(Backdrop::Color, false) => {
				let texel = Node::call(
					"texture_lod",
					vec![
						Node::accessor(evaluation(), Node::member_expression("backdrop_color")),
						at,
						Node::literal_expression("0.0"),
					],
				);
				let light = construct((0..3).map(|lane| component(&texel, lane, 4)).collect());
				let exposure = Node::accessor(
					Node::accessor(evaluation(), Node::member_expression("lighting_data")),
					Node::member_expression("exposure"),
				);

				Node::operator("/", light, exposure)
			}
			(Backdrop::Position, false) => Node::call(
				"backdrop_position",
				vec![
					evaluation(),
					Node::accessor(camera(), Node::member_expression("inverse_view")),
					at,
				],
			),
		})
	}

	/// Turns `normal` by the instance's matrix the way both prefixes turn the vertex normal, with the `model` local
	/// each declares.
	fn object_normal(&mut self, normal: Node<'a>) -> Option<Node<'a>> {
		let column = |index: &'static str| {
			Node::accessor(
				Node::member_expression("model"),
				Node::sentence(vec![Node::literal_expression(index)]),
			)
		};

		Some(Node::call(
			"normalize",
			vec![Node::call(
				"transform_normal",
				vec![column("0"), column("1"), column("2"), normal],
			)],
		))
	}

	fn field(&mut self, name: &'a str, at: Node<'a>) -> Result<Node<'a>, LowerError> {
		field_read(self.graph, name, Node::member_expression("material"), at)
	}

	fn sample(&mut self, texture: &'a str, coordinates: Coordinates<'a>) -> Result<Node<'a>, LowerError> {
		let slot = texture_slot(self.parameters, texture)?;
		let [along_x, along_y] = coordinates
			.differences
			.expect("The material stage measures how position and texture coordinates change across the pixel.");

		if !self.anisotropic && !self.hit {
			return Ok(Node::call(
				"sample_material_isotropic",
				vec![
					Node::member_expression("scene"),
					material_texture(Node::member_expression("material"), slot),
					coordinates.value,
					along_x,
					along_y,
				],
			));
		}

		Ok(Node::call(
			"sample_texture_2d_array_grad",
			vec![
				scene_member("textures"),
				material_texture(Node::member_expression("material"), slot),
				coordinates.value,
				along_x,
				along_y,
			],
		))
	}

	fn march(&mut self, march: March<'a>) -> Result<Node<'a>, LowerError> {
		let slot = texture_slot(self.parameters, march.texture)?;
		let [along_x, along_y] = march
			.coordinates
			.differences
			.expect("The material stage measures how position and texture coordinates change across the pixel.");

		Ok(Node::call(
			"march_height_field",
			vec![
				Node::member_expression("scene"),
				material_texture(Node::member_expression("material"), slot),
				march.coordinates.value,
				along_x,
				along_y,
				march.view,
				march.scale,
				Node::literal_expression(format!("{}.0", march.min_steps)),
				Node::literal_expression(format!("{}.0", march.max_steps)),
			],
		))
	}

	fn parameter(&mut self, name: &'a str, r#type: bemx::Type) -> Result<Node<'a>, LowerError> {
		parameter_read(
			self.parameters,
			name,
			r#type,
			Node::accessor(Node::member_expression("mesh_instance"), Node::member_expression("material")),
		)
	}
}

/// BEMX lowering stage for masked raster coverage passes (only UV, time, and per-field material lookups).
struct CoverageStage<'a> {
	parameters: &'a [MaterialParameter],
}

impl<'a> Stage<'a> for CoverageStage<'a> {
	fn input(&mut self, input: Input) -> Option<Node<'a>> {
		match input {
			Input::TexCoord => Some(Node::member_expression("vertex_uv")),
			Input::Time => Some(frame_time()),
			Input::Position | Input::Normal | Input::Tangent | Input::Bitangent | Input::View | Input::ScreenPosition => None,
		}
	}

	fn sample(&mut self, texture: &'a str, coordinates: Coordinates<'a>) -> Result<Node<'a>, LowerError> {
		let slot = texture_slot(self.parameters, texture)?;
		let material = indexed_material();
		// Sample isotropically with explicit mip LOD so masked alpha-test bypasses 16x anisotropy on `scene.textures`.
		Ok(Node::call(
			"coverage_sample",
			vec![
				Node::member_expression("scene"),
				material_texture(material, slot),
				coordinates.value,
			],
		))
	}

	fn parameter(&mut self, name: &'a str, r#type: bemx::Type) -> Result<Node<'a>, LowerError> {
		parameter_read(self.parameters, name, r#type, Node::member_expression("material_word"))
	}
}

/// MaterialX object-space rest-position property, supported only in the displacement stage.
const OBJECT_POSITION_PROPERTY: &str = "Pobject";

/// BEMX lowering stage for per-vertex displacement (rest position/normal, UV, `Pobject`; no screen/tangents, mip 0 textures).
struct DisplacementStage<'a> {
	graph: &'a bemx::Graph,
	parameters: &'a [MaterialParameter],
}

/// Indexes `scene.materials.materials[material_index]` for stages that don't copy the material entry.
fn indexed_material<'a>() -> Node<'a> {
	Node::accessor(
		Node::accessor(scene_member("materials"), Node::member_expression("materials")),
		Node::sentence(vec![Node::member_expression("material_index")]),
	)
}

impl<'a> Stage<'a> for DisplacementStage<'a> {
	fn input(&mut self, input: Input) -> Option<Node<'a>> {
		match input {
			Input::Position => Some(Node::member_expression("rest_position")),
			Input::Normal => Some(Node::member_expression("rest_normal")),
			Input::TexCoord => Some(Node::member_expression("vertex_uv")),
			Input::Time => Some(frame_time()),
			Input::Tangent | Input::Bitangent | Input::View | Input::ScreenPosition => None,
		}
	}

	/// Supplies `Pobject` (object-space rest position) so graphs can anchor bases regardless of world placement.
	fn property(&mut self, name: &'a str, r#type: bemx::Type) -> Option<Node<'a>> {
		(name == OBJECT_POSITION_PROPERTY && r#type == bemx::Type::Vector3).then(|| Node::member_expression("object_position"))
	}

	/// Samples vector fields at rest position by default so wind displacement doesn't feed back into itself.
	fn field(&mut self, name: &'a str, at: Node<'a>) -> Result<Node<'a>, LowerError> {
		field_read(self.graph, name, indexed_material(), at)
	}

	fn sample(&mut self, texture: &'a str, coordinates: Coordinates<'a>) -> Result<Node<'a>, LowerError> {
		let slot = texture_slot(self.parameters, texture)?;
		let material = indexed_material();
		// Vertices have no screen-space footprint, so always sample mip 0.
		Ok(Node::call(
			"texture_lod",
			vec![
				Node::accessor(
					scene_member("textures"),
					Node::sentence(vec![material_texture(material, slot)]),
				),
				coordinates.value,
				Node::literal_expression("0.0"),
			],
		))
	}

	fn parameter(&mut self, name: &'a str, r#type: bemx::Type) -> Result<Node<'a>, LowerError> {
		parameter_read(self.parameters, name, r#type, Node::member_expression("material_word"))
	}
}

/// Lowers `graph`'s `displacement` into the `displacement` local; fails on unavailable vertex inputs.
pub(super) fn displacement_body<'a>(
	graph: &'a bemx::Graph,
	parameters: &'a [MaterialParameter],
) -> Result<Vec<Node<'a>>, LowerError> {
	let mut lowering = Lowering::new(graph, DisplacementStage { graph, parameters });
	let displacement = match graph.surface().displacement {
		Some(displacement) => lowering.value(displacement)?.syntax,
		None => bemx::besl::constant(&bemx::Surface::DEFAULT_DISPLACEMENT),
	};
	let (mut statements, _) = lowering.finish();
	statements.push(Node::member_assignment("displacement", displacement));
	Ok(statements)
}

/// Returns `texture`'s slot in `material.textures` (matches declaration and variant binding order).
fn texture_slot(parameters: &[MaterialParameter], texture: &str) -> Result<usize, LowerError> {
	parameters
		.iter()
		.filter(|parameter| parameter.kind == ParameterKind::Texture)
		.position(|parameter| parameter.name == texture)
		.ok_or_else(|| LowerError::UnknownTexture {
			name: texture.to_string(),
		})
}

/// Lowers a vector-field read at `at` through `material.fields` (in graph-discovery order).
fn field_read<'a>(graph: &bemx::Graph, name: &str, material: Node<'a>, at: Node<'a>) -> Result<Node<'a>, LowerError> {
	let index = graph
		.fields()
		.position(|field| field == name)
		.expect("A field node's name is among its graph's fields.");
	if index >= MAX_MATERIAL_FIELDS {
		return Err(LowerError::TooManyFields {
			name: name.to_string(),
			limit: MAX_MATERIAL_FIELDS,
		});
	}
	let slot = Node::accessor(
		Node::accessor(material, Node::member_expression("fields")),
		Node::sentence(vec![Node::literal_expression(index.to_string())]),
	);
	Ok(Node::call(
		"scene_field_vector",
		vec![Node::member_expression("scene"), slot, at],
	))
}

/// Returns a read of the bindless texture index in slot `slot` of the material table entry `material`.
fn material_texture<'a>(material: Node<'a>, slot: usize) -> Node<'a> {
	// Keep index as an expression node so the AST distinguishes `textures[slot]` from `.field`.
	let material_textures = Node::accessor(material, Node::member_expression("textures"));
	Node::accessor(
		material_textures,
		Node::sentence(vec![Node::literal_expression(slot.to_string())]),
	)
}

/// Lowers static or dynamic value parameter `name` (dynamic offsets use `material_word >> 16`).
fn parameter_read<'a>(
	parameters: &[MaterialParameter],
	name: &'a str,
	r#type: bemx::Type,
	material_word: Node<'a>,
) -> Result<Node<'a>, LowerError> {
	// Dynamic entries follow material declaration order to match renderer uploads.
	let mut entry = 0u32;
	for parameter in parameters {
		match parameter.kind {
			ParameterKind::Value(declared) if parameter.name == name && declared == r#type => {
				return Ok(Node::member_expression(name));
			}
			ParameterKind::Dynamic(declared) if parameter.name == name && declared == r#type => {
				let block = Node::operator(">>", material_word, Node::literal_expression("16"));
				let index = Node::operator("+", block, Node::literal_expression(entry.to_string()));
				let value = Node::accessor(scene_member("material_parameters"), Node::sentence(vec![index]));

				return Ok(construct(
					(0..r#type.width()).map(|index| component(&value, index, 4)).collect(),
				));
			}
			ParameterKind::Dynamic(_) => entry += 1,
			_ => {}
		}
	}

	Err(LowerError::UnknownParameter {
		name: name.to_string(),
		r#type,
	})
}

/// Lowers `graph`'s `opacity` into `opacity` for masked raster passes; fails on non-UV geometry inputs.
pub(super) fn coverage_body<'a>(
	graph: &'a bemx::Graph,
	parameters: &'a [MaterialParameter],
) -> Result<Vec<Node<'a>>, LowerError> {
	opacity_body(graph, CoverageStage { parameters })
}

/// Lowers `graph`'s `opacity` (or default) into the `opacity` local under `stage`.
fn opacity_body<'a, S: Stage<'a>>(graph: &'a bemx::Graph, stage: S) -> Result<Vec<Node<'a>>, LowerError> {
	let mut lowering = Lowering::new(graph, stage);
	let opacity = value_or_default(&mut lowering, graph.surface().opacity, bemx::Surface::DEFAULT_OPACITY)?;
	let (mut statements, _) = lowering.finish();
	statements.push(Node::member_assignment("opacity", opacity.syntax));
	Ok(statements)
}

/// Lowers and assigns `albedo`, `metalness`, `roughness`, `occlusion`, and `emission` at suffix precision.
fn assign_surface_channels<'a, S: Stage<'a>>(
	statements: &mut Vec<Node<'a>>,
	lowering: &mut Lowering<'a, S>,
	surface: &bemx::Surface,
	base_color: Expression<'a>,
) -> Result<(), LowerError> {
	let opacity = value_or_default(lowering, surface.opacity, bemx::Surface::DEFAULT_OPACITY)?;
	let albedo = Node::call(
		"vec4f",
		vec![
			base_color.component(0),
			base_color.component(1),
			base_color.component(2),
			opacity.syntax,
		],
	);
	assign(statements, lowering, "albedo", "vec4f16", albedo);
	for (name, input, default) in [
		("metalness", surface.metalness, bemx::Surface::DEFAULT_METALNESS),
		("roughness", surface.roughness, bemx::Surface::DEFAULT_ROUGHNESS),
		("occlusion", surface.occlusion, bemx::Surface::DEFAULT_OCCLUSION),
	] {
		let value = value_or_default(lowering, input, default)?;
		assign(statements, lowering, name, "f16", value.syntax);
	}
	// Emitted light can exceed half-float range before exposure scales it, so it stays in full precision.
	let emission = value_or_default(lowering, surface.emission, bemx::Surface::DEFAULT_EMISSION)?;
	lowering.drain_statements_into(statements);
	statements.push(Node::member_assignment("emission", emission.syntax));
	Ok(())
}

/// Lowers `graph` into material-evaluation outputs and returns required reconstruction features.
/// Emits statements immediately before each assignment to minimize live register pressure; unset inputs use BEMX defaults.
pub(super) fn material_body<'a>(
	graph: &'a bemx::Graph,
	parameters: &'a [MaterialParameter],
) -> Result<(Vec<Node<'a>>, MaterialReconstructionFeatures), LowerError> {
	let surface = *graph.surface();
	let mut lowering = Lowering::new(
		graph,
		MaterialStage {
			graph,
			parameters,
			features: MaterialReconstructionFeatures::default(),
			hit: false,
			anisotropic: true,
		},
	);
	let mut statements = Vec::with_capacity(graph.nodes().len() + 6);

	let base_color = value_or_default(&mut lowering, surface.base_color, bemx::Surface::DEFAULT_BASE_COLOR)?;
	let base_color = lowering.addressable(base_color);
	// Sample auxiliary channels isotropically with explicit LOD to avoid anisotropic overhead.
	lowering.stage().anisotropic = false;
	assign_surface_channels(&mut statements, &mut lowering, &surface, base_color)?;

	// Keep transmission in f32 (can exceed f16 before exposure) and only emit when authored.
	if let Some(transmission) = surface.transmission {
		let value = lowering.value(transmission)?;
		lowering.stage().features.writes_transmission = true;
		// The value is already a full-precision `vec3f`, and BESL converts only from other widths.
		lowering.drain_statements_into(&mut statements);
		statements.push(Node::member_assignment("transmission", value.syntax));
	}

	// Only translucent materials include far-side lighting in their suffix.
	if let Some(translucency) = surface.translucency {
		let value = lowering.value(translucency)?;
		lowering.stage().features.writes_translucency = true;
		assign(&mut statements, &mut lowering, "translucency", "vec3f16", value.syntax);
	}

	// Subsurface outputs default negative (unset) so uber-shader arms without them skip scattering at runtime.
	if let Some(radius) = surface.subsurface_radius {
		let value = lowering.value(radius)?;
		assign(&mut statements, &mut lowering, "subsurface_radius", "vec3f16", value.syntax);
	}
	if let Some(thickness) = surface.thickness {
		let value = lowering.value(thickness)?;
		// The thickness stands in for `translucency`, so the far-side lighting stays in the material's code.
		lowering.stage().features.writes_translucency = true;
		assign(&mut statements, &mut lowering, "subsurface_thickness", "f16", value.syntax);
	}

	assign_tangent_normal(&mut statements, &mut lowering, &surface)?;

	let (remaining, stage) = lowering.finish();
	statements.extend(remaining);

	Ok((statements, stage.features))
}

/// Lowers `graph` into ray-hit diffuse outputs (`albedo`, `metalness`, `emission`), skipping unused channels.
pub(super) fn material_hit_body<'a>(
	graph: &'a bemx::Graph,
	parameters: &'a [MaterialParameter],
) -> Result<(Vec<Node<'a>>, MaterialReconstructionFeatures), LowerError> {
	let surface = *graph.surface();
	let mut lowering = Lowering::new(
		graph,
		MaterialStage {
			graph,
			parameters,
			features: MaterialReconstructionFeatures::default(),
			hit: true,
			anisotropic: true,
		},
	);
	let mut statements = Vec::with_capacity(graph.nodes().len() + 3);

	let base_color = value_or_default(&mut lowering, surface.base_color, bemx::Surface::DEFAULT_BASE_COLOR)?;
	let base_color = lowering.addressable(base_color);
	let color = Node::call("vec3f", (0..3).map(|index| base_color.component(index)).collect());
	assign(&mut statements, &mut lowering, "albedo", "vec3f16", color);
	let metalness = value_or_default(&mut lowering, surface.metalness, bemx::Surface::DEFAULT_METALNESS)?;
	assign(&mut statements, &mut lowering, "metalness", "f16", metalness.syntax);
	// Emitted light can exceed half-float range before exposure scales it, so it stays in full precision.
	let emission = value_or_default(&mut lowering, surface.emission, bemx::Surface::DEFAULT_EMISSION)?;
	lowering.drain_statements_into(&mut statements);
	statements.push(Node::member_assignment("emission", emission.syntax));

	let (remaining, stage) = lowering.finish();
	statements.extend(remaining);

	Ok((statements, stage.features))
}

/// Assigns the graph's `normal`, in the tangent frame, to the output `normal`, for a graph that sets one. The stage's
/// suffix turns it out of the frame.
fn assign_tangent_normal<'a>(
	statements: &mut Vec<Node<'a>>,
	lowering: &mut Lowering<'a, MaterialStage<'a>>,
	surface: &bemx::Surface,
) -> Result<(), LowerError> {
	if let Some(normal) = surface.normal {
		lowering.stage().anisotropic = true;
		let tangent = match lowering.tangent_normal(normal)? {
			// A normal map already holds the normal in the tangent frame the suffix rotates it out of.
			Some(tangent) => tangent.syntax,
			// Any other normal is in world space; the frame is orthonormal, so projecting onto it is exact.
			None => {
				let world = lowering.value(normal)?;
				let world = lowering.addressable(world);
				let tangent = lowering.stage().tangent_frame_axis("T");
				let bitangent = lowering.stage().tangent_frame_axis("B");
				let geometric = Node::member_expression("N");

				Node::call(
					"vec3f",
					[tangent, bitangent, geometric]
						.into_iter()
						.map(|axis| Node::call("dot", vec![world.syntax.clone(), axis]))
						.collect(),
				)
			}
		};

		lowering.stage().features.writes_normal = true;
		assign(statements, lowering, "normal", "vec3f16", tangent);
	}

	Ok(())
}

/// Returns the statements that compute everything a proxy's surface bake records of `graph`'s surface at a ray's hit,
/// with the hit attributes they need reconstructed.
///
/// The outputs are the locals [`super::sources::PROXY_TRANSFER_DEFAULTS_SOURCE`] declares: `albedo` with the opacity
/// in its alpha, `metalness`, `roughness`, `occlusion`, `emission`, and `normal` in the tangent frame for a graph
/// that sets one. Unlike [`material_hit_body`], which reports only what diffuse light needs, it lowers the whole
/// surface.
pub(super) fn material_transfer_body<'a>(
	graph: &'a bemx::Graph,
	parameters: &'a [MaterialParameter],
) -> Result<(Vec<Node<'a>>, MaterialReconstructionFeatures), LowerError> {
	let surface = *graph.surface();
	let mut lowering = Lowering::new(
		graph,
		MaterialStage {
			graph,
			parameters,
			features: MaterialReconstructionFeatures::default(),
			hit: true,
			anisotropic: true,
		},
	);
	let mut statements = Vec::with_capacity(graph.nodes().len() + 6);

	let base_color = value_or_default(&mut lowering, surface.base_color, bemx::Surface::DEFAULT_BASE_COLOR)?;
	let base_color = lowering.addressable(base_color);
	assign_surface_channels(&mut statements, &mut lowering, &surface, base_color)?;
	assign_tangent_normal(&mut statements, &mut lowering, &surface)?;

	let (remaining, stage) = lowering.finish();
	statements.extend(remaining);

	Ok((statements, stage.features))
}

/// Returns the value of a surface input, or the constant `default` when the graph leaves it out.
fn value_or_default<'a, S: Stage<'a>>(
	lowering: &mut Lowering<'a, S>,
	input: Option<bemx::NodeId>,
	default: bemx::Value,
) -> Result<Expression<'a>, LowerError> {
	match input {
		Some(input) => lowering.value(input),
		None => Ok(Expression::new(bemx::besl::constant(&default), default.r#type())),
	}
}

/// Drains pending statements and assigns `narrow(value)` to `name`.
fn assign<'a, S: Stage<'a>>(
	statements: &mut Vec<Node<'a>>,
	lowering: &mut Lowering<'a, S>,
	name: &'static str,
	narrow: &'static str,
	value: Node<'a>,
) {
	lowering.drain_statements_into(statements);
	statements.push(Node::member_assignment(name, Node::call(narrow, vec![value])));
}

/// Returns a read of the scene layer's member `name` through the `scene` parameter every generated `main` takes.
fn scene_member<'a>(name: &'a str) -> Node<'a> {
	Node::accessor(Node::member_expression("scene"), Node::member_expression(name))
}

/// Returns a read of the frame's time from the scene layer's frame record.
fn frame_time<'a>() -> Node<'a> {
	Node::accessor(scene_member("frame"), Node::member_expression("time"))
}

/// BEMX lowering stage for `Decal` graphs inside [`super::sources::MATERIAL_EVALUATION_DECALS_SOURCE`].
struct DecalStage<'a> {
	surface: MaterialStage<'a>,
}

/// Returns a read of the decal material's table entry, which the decal loop names by `decal_material_index`.
fn decal_material<'a>() -> Node<'a> {
	Node::accessor(
		Node::accessor(scene_member("materials"), Node::member_expression("materials")),
		Node::sentence(vec![Node::member_expression("decal_material_index")]),
	)
}

impl<'a> Stage<'a> for DecalStage<'a> {
	fn input(&mut self, input: Input) -> Option<Node<'a>> {
		Some(Node::member_expression(match input {
			Input::TexCoord => "decal_uv",
			// The shading normal of the surface with the decals before this one already blended in.
			Input::Normal => "decal_normal",
			Input::Tangent => "decal_tangent",
			Input::Bitangent => "decal_bitangent",
			Input::Position | Input::View | Input::Time | Input::ScreenPosition => return self.surface.input(input),
		}))
	}

	fn difference(&mut self, input: Input, axis: ScreenAxis) -> Option<Node<'a>> {
		match input {
			Input::TexCoord => Some(Node::member_expression(["decal_uv_dx", "decal_uv_dy"][axis as usize])),
			_ => self.surface.difference(input, axis),
		}
	}

	fn field(&mut self, name: &'a str, at: Node<'a>) -> Result<Node<'a>, LowerError> {
		field_read(self.surface.graph, name, decal_material(), at)
	}

	fn sample(&mut self, texture: &'a str, coordinates: Coordinates<'a>) -> Result<Node<'a>, LowerError> {
		let slot = texture_slot(self.surface.parameters, texture)?;
		let [along_x, along_y] = coordinates
			.differences
			.expect("The decal stage measures how every varying input changes across the pixel.");

		Ok(Node::call(
			"sample_texture_2d_array_grad",
			vec![
				scene_member("textures"),
				material_texture(decal_material(), slot),
				coordinates.value,
				along_x,
				along_y,
			],
		))
	}

	fn parameter(&mut self, name: &'a str, r#type: bemx::Type) -> Result<Node<'a>, LowerError> {
		parameter_read(
			self.surface.parameters,
			name,
			r#type,
			Node::member_expression("decal_material_word"),
		)
	}
}

/// Lowers a `Decal` arm: computes coverage, early-exits when 0, and blends connected surface channels into the surface.
pub(super) fn decal_body<'a>(graph: &'a bemx::Graph, parameters: &'a [MaterialParameter]) -> Result<Vec<Node<'a>>, String> {
	let surface = *graph.surface();
	for (name, input) in [
		("transmission", surface.transmission),
		("translucency", surface.translucency),
		("subsurface_radius", surface.subsurface_radius),
		("thickness", surface.thickness),
		("displacement", surface.displacement),
	] {
		if input.is_some() {
			return Err(format!(
				"A decal material sets `{name}`. The most likely cause is a graph written for the `World` domain. Disconnect `{name}`, or give the material the `World` domain."
			));
		}
	}
	let mut lowering = Lowering::new(
		graph,
		DecalStage {
			surface: MaterialStage {
				graph,
				parameters,
				features: MaterialReconstructionFeatures::default(),
				hit: false,
				anisotropic: true,
			},
		},
	);
	let lower_error = |error: LowerError| error.to_string();
	let mut statements = Vec::with_capacity(graph.nodes().len() + 8);
	let coverage = || Node::member_expression("decal_coverage");

	let opacity = value_or_default(&mut lowering, surface.opacity, bemx::Surface::DEFAULT_OPACITY).map_err(lower_error)?;
	lowering.drain_statements_into(&mut statements);
	let clamped = Node::call(
		"clamp",
		vec![
			opacity.syntax,
			Node::literal_expression("0.0"),
			Node::literal_expression("1.0"),
		],
	);
	statements.push(Node::let_assignment(
		"decal_coverage",
		"f32",
		Node::operator("*", clamped, Node::member_expression("decal_fade")),
	));
	// Nothing after this runs for a pixel the decal doesn't cover, so the other inputs' images aren't read there.
	statements.extend(super::ast::parse_besl_statements(super::sources::DECAL_COVERAGE_TEST_SOURCE));

	for (output, input) in [
		("decal_albedo", surface.base_color),
		("decal_metalness", surface.metalness),
		("decal_roughness", surface.roughness),
		("decal_occlusion", surface.occlusion),
		("decal_emission", surface.emission),
	] {
		let Some(input) = input else {
			continue;
		};
		let value = lowering.value(input).map_err(lower_error)?;
		lowering.drain_statements_into(&mut statements);
		let blended = Node::call("mix", vec![Node::member_expression(output), value.syntax, coverage()]);
		statements.push(Node::member_assignment(output, blended));
	}

	if let Some(normal) = surface.normal {
		let world = match lowering.tangent_normal(normal).map_err(lower_error)? {
			// A normal map holds the normal in the frame the box's axes make on the surface.
			Some(tangent) => {
				let tangent = lowering.addressable(tangent);
				["decal_tangent", "decal_bitangent", "decal_normal"]
					.into_iter()
					.enumerate()
					.map(|(lane, axis)| Node::operator("*", Node::member_expression(axis), tangent.component(lane)))
					.reduce(|sum, term| Node::operator("+", sum, term))
					.expect("A tangent frame has three axes.")
			}
			None => lowering.value(normal).map_err(lower_error)?.syntax,
		};
		lowering.drain_statements_into(&mut statements);
		let blended = Node::call(
			"mix",
			vec![
				Node::member_expression("decal_normal"),
				Node::call("normalize", vec![world]),
				coverage(),
			],
		);
		statements.push(Node::member_assignment(
			"decal_normal",
			Node::call("normalize", vec![blended]),
		));
	}

	let (remaining, _) = lowering.finish();
	statements.extend(remaining);

	Ok(statements)
}

/// The properties the impostor raster shaders blend, which an Impostor material's `opacity` can read there. The raster
/// prologue, [`super::sources::IMPOSTOR_RASTER_PROLOGUE_SOURCE`], reads no normal or surface layer.
const IMPOSTOR_RASTER_PROPERTIES: [&str; 2] = ["impostor_base_color", "impostor_coverage"];

/// The `ImpostorStage` struct supplies what an `Impostor` domain graph reads: the blended values of the impostor's
/// frames, as geometric properties, its parameters, and the time. The prologues, such as
/// [`super::sources::IMPOSTOR_EVALUATION_PROLOGUE_SOURCE`], declare each property under its own name.
///
/// An impostor replaces a mesh's geometry, so the stage carries none of it, and its surface comes from its baked
/// views, so it samples no image. In the raster shaders it carries only [`IMPOSTOR_RASTER_PROPERTIES`].
struct ImpostorStage<'a> {
	parameters: &'a [MaterialParameter],
	/// True in impostor raster shaders (reads `material_word` and only [`IMPOSTOR_RASTER_PROPERTIES`]).
	raster: bool,
}

impl<'a> Stage<'a> for ImpostorStage<'a> {
	fn input(&mut self, input: Input) -> Option<Node<'a>> {
		matches!(input, Input::Time).then(frame_time)
	}

	fn property(&mut self, name: &'a str, r#type: bemx::Type) -> Option<Node<'a>> {
		let carried =
			IMPOSTOR_PROPERTIES.contains(&(name, r#type)) && (!self.raster || IMPOSTOR_RASTER_PROPERTIES.contains(&name));
		carried.then(|| Node::member_expression(name))
	}

	fn sample(&mut self, texture: &'a str, _: Coordinates<'a>) -> Result<Node<'a>, LowerError> {
		Err(LowerError::UnavailableImage {
			name: texture.to_string(),
		})
	}

	fn parameter(&mut self, name: &'a str, r#type: bemx::Type) -> Result<Node<'a>, LowerError> {
		let material_word = if self.raster {
			Node::member_expression("material_word")
		} else {
			Node::accessor(Node::member_expression("mesh_instance"), Node::member_expression("material"))
		};
		parameter_read(self.parameters, name, r#type, material_word)
	}
}

/// The texture variables an Impostor material binds its atlas layers to, in the order the frame blend reads them.
const IMPOSTOR_TEXTURES: [&str; 3] = ["albedo", "normal_depth", "surface"];

/// The static `float` variables an Impostor material holds its bake's settings in.
const IMPOSTOR_STATIC_VALUES: [&str; 2] = ["frames", "projection"];

/// Emits `impostor_textures` and the frame-blend prologue after validating required Impostor variables.
pub(super) fn impostor_prologue<'a>(parameters: &[MaterialParameter], raster: bool) -> Result<Vec<Node<'a>>, String> {
	let missing = |name: &str, kind: &str| {
		format!(
			"An `Impostor` material declares no {kind} variable `{name}`. The most likely cause is an Impostor material written without the variables its impostor binds. Declare `albedo`, `normal_depth`, and `surface` as `Texture2D`, and `frames` and `projection` as static `float`. See {}.",
			crate::online_docs_url("reference/rendering/visibility/impostors#impostor-domain")
		)
	};
	for name in IMPOSTOR_STATIC_VALUES {
		let declared = parameters
			.iter()
			.any(|parameter| parameter.name == name && parameter.kind == ParameterKind::Value(bemx::Type::Float));
		if !declared {
			return Err(missing(name, "static `float`"));
		}
	}
	let material = || {
		if raster {
			Node::accessor(
				Node::accessor(scene_member("materials"), Node::member_expression("materials")),
				Node::sentence(vec![Node::member_expression("material_index")]),
			)
		} else {
			Node::member_expression("material")
		}
	};
	let textures = IMPOSTOR_TEXTURES
		.into_iter()
		.map(|name| {
			let slot = texture_slot(parameters, name).map_err(|_| missing(name, "`Texture2D`"))?;
			Ok(material_texture(material(), slot))
		})
		.collect::<Result<Vec<_>, String>>()?;
	let mut statements = vec![Node::let_assignment(
		"impostor_textures",
		"vec3u",
		Node::call("vec3u", textures),
	)];
	statements.extend(super::ast::parse_besl_statements(if raster {
		super::sources::IMPOSTOR_RASTER_PROLOGUE_SOURCE
	} else {
		super::sources::IMPOSTOR_EVALUATION_PROLOGUE_SOURCE
	}));
	Ok(statements)
}

/// Lowers an `Impostor` graph's surface into evaluation outputs (world-space `normal` writes `base_normal`); rejects unsupported outputs.
pub(super) fn impostor_material_body<'a>(
	graph: &'a bemx::Graph,
	parameters: &'a [MaterialParameter],
) -> Result<Vec<Node<'a>>, String> {
	let surface = *graph.surface();
	let left_out = [
		("displacement", surface.displacement.is_some()),
		("transmission", surface.transmission.is_some()),
		("translucency", surface.translucency.is_some()),
		("subsurface_radius", surface.subsurface_radius.is_some()),
		("thickness", surface.thickness.is_some()),
	];
	if let Some((name, _)) = left_out.into_iter().find(|(_, connected)| *connected) {
		return Err(format!(
			"An `Impostor` material's graph connects `{name}`, which the Impostor domain leaves out. The most likely cause is a graph written for the World domain; an impostor bakes no {name}. Disconnect `{name}`. See {}.",
			crate::online_docs_url("reference/rendering/visibility/impostors#impostor-domain")
		));
	}
	let mut lowering = Lowering::new(
		graph,
		ImpostorStage {
			parameters,
			raster: false,
		},
	);
	let mut statements = Vec::with_capacity(graph.nodes().len() + 6);
	let lowered = |error: LowerError| error.to_string();

	let base_color = value_or_default(&mut lowering, surface.base_color, bemx::Surface::DEFAULT_BASE_COLOR).map_err(lowered)?;
	let base_color = lowering.addressable(base_color);
	assign_surface_channels(&mut statements, &mut lowering, &surface, base_color).map_err(lowered)?;
	if let Some(normal) = surface.normal {
		let value = lowering.value(normal).map_err(lowered)?;
		let normalized = Node::call("normalize", vec![value.syntax]);
		assign(&mut statements, &mut lowering, "base_normal", "vec3f16", normalized);
	}
	let (remaining, _) = lowering.finish();
	statements.extend(remaining);
	Ok(statements)
}

/// Lowers an `Impostor` graph's `opacity` into `opacity` after the raster [`impostor_prologue`].
pub(super) fn impostor_coverage_body<'a>(
	graph: &'a bemx::Graph,
	parameters: &'a [MaterialParameter],
) -> Result<Vec<Node<'a>>, LowerError> {
	opacity_body(
		graph,
		ImpostorStage {
			parameters,
			raster: true,
		},
	)
}
