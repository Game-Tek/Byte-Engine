//! Writes the BESL compute program that draws a material on a sphere into a thumbnail.
//!
//! The program is `common.besl` and `material.besl`, with the material's textures and the lowered statements of its
//! surface written in. Values are literals: a thumbnail draws one variant once, so nothing is left to bind.

use std::fmt::Write as _;

use besl::parser::Node;

use super::{THUMBNAIL_EXTENT, impostor_view};
use crate::{
	asset::impostor::{IMPOSTOR_DOMAIN, IMPOSTOR_PROPERTIES},
	formats::bemx::{
		self,
		besl::{Backdrop, Coordinates, Input, LowerError, Lowering, March, Stage},
	},
	processing::processors::impostor::{ImpostorLayer, ImpostorProjection},
};

/// The kernel helpers every thumbnail program starts with.
pub(super) const COMMON_SOURCE: &str = include_str!("common.besl");

/// The material kernel, with markers where [`material_program`] writes the textures and the surface.
const MATERIAL_SOURCE: &str = include_str!("material.besl");

/// The descriptor slot a material program writes its pixels to.
pub(super) const MATERIAL_OUTPUT_SLOT: u32 = 0;

/// The descriptor slot of the first texture a material program samples; the next ones follow it, since BESL numbers a
/// set's bindings without gaps.
pub(super) const FIRST_TEXTURE_SLOT: u32 = MATERIAL_OUTPUT_SLOT + 1;

/// The `ParameterValue` enum is one value a material program reads for a parameter, as the variant or its material
/// gives it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ParameterValue {
	/// One to four float components.
	Components(Vec<f32>),
	/// The ID of the image a texture parameter samples.
	Image(String),
}

/// The `MaterialProgram` struct is a material thumbnail's kernel source and the images it samples, so the GPU worker
/// can bind the images in order and compile the source.
#[derive(Debug)]
pub(crate) struct MaterialProgram {
	pub(crate) source: String,
	/// The image of each texture the source samples, in slot order from [`FIRST_TEXTURE_SLOT`].
	pub(crate) images: Vec<String>,
	/// The least longer side, in texels, of the image levels that show the material sharply.
	pub(crate) image_side: u32,
}

/// Writes the program that draws the surface `graph` describes, reading each parameter from `parameters` by name.
///
/// A material of the `Impostor` domain shows one frame of its atlas, which spans the circle other materials show their
/// sphere in.
///
/// Fails when the graph reads a value a thumbnail has none of, such as the scene behind the surface, or a parameter
/// `parameters` doesn't give.
pub(crate) fn material_program(
	domain: &str,
	graph: &bemx::Graph,
	parameters: &[(String, ParameterValue)],
) -> Result<MaterialProgram, String> {
	let surface = *graph.surface();
	let mut stage = ThumbnailStage {
		parameters,
		textures: Vec::new(),
		impostor: domain == IMPOSTOR_DOMAIN,
	};
	let mut surface_source = String::with_capacity(1024);
	let mut image_side = THUMBNAIL_EXTENT;
	if stage.impostor {
		let (prologue, frames) = impostor_prologue(&mut stage).map_err(describe_lower_error)?;
		surface_source.push_str(&prologue);
		image_side *= frames;
	}
	let mut lowering = Lowering::new(graph, stage);

	// The surface's inputs, each written as a local of the name `material.besl` reads, or as its default.
	let defaults: [(&str, Option<bemx::NodeId>, &str); 7] = [
		("base_color", surface.base_color, "vec3f(0.8, 0.8, 0.8)"),
		("opacity", surface.opacity, "1.0"),
		("metalness", surface.metalness, "0.0"),
		("roughness", surface.roughness, "0.5"),
		("shading_normal", surface.normal, "thumbnail_normal"),
		("emission", surface.emission, "vec3f(0.0, 0.0, 0.0)"),
		("occlusion", surface.occlusion, "1.0"),
	];
	let types = ["vec3f", "f32", "f32", "f32", "vec3f", "vec3f", "f32"];
	let mut values = Vec::with_capacity(defaults.len());
	for (name, input, default) in defaults {
		let value = match input {
			// A written expression ends like a statement, which the local's declaration supplies itself.
			Some(input) => besl::write(&lowering.value(input).map_err(describe_lower_error)?.syntax)
				.trim()
				.trim_end_matches(';')
				.to_string(),
			None => default.to_string(),
		};
		values.push((name, value));
	}
	let (statements, stage) = lowering.finish();

	for statement in &statements {
		writeln!(surface_source, "\t{}", besl::write(statement).trim()).expect("Writing to a string never fails.");
	}
	for ((name, value), r#type) in values.iter().zip(types) {
		writeln!(surface_source, "\tlet {name}: {type} = {value};").expect("Writing to a string never fails.");
	}

	let mut textures_source = String::new();
	for (index, _) in stage.textures.iter().enumerate() {
		writeln!(
			textures_source,
			"texture_{index}: descriptor<{{ type: Texture2D, binding: {}, access: read }}>;",
			FIRST_TEXTURE_SLOT + index as u32
		)
		.expect("Writing to a string never fails.");
	}

	let mut source = String::with_capacity(COMMON_SOURCE.len() + MATERIAL_SOURCE.len() + surface_source.len() + 256);
	source.push_str(COMMON_SOURCE);
	source.push_str(
		&MATERIAL_SOURCE
			.replace("//{textures}", &textures_source)
			.replace("//{surface}", &surface_source),
	);

	let images = stage
		.textures
		.into_iter()
		.map(|texture| {
			parameters
				.iter()
				.find_map(|(name, value)| match value {
					ParameterValue::Image(image) if *name == texture => Some(image.clone()),
					_ => None,
				})
				.expect("The stage only records textures the parameters give an image.")
		})
		.collect();
	Ok(MaterialProgram {
		source,
		images,
		image_side,
	})
}

/// Writes the statements that read an impostor's atlas at the pixel and declare [`IMPOSTOR_PROPERTIES`], and returns
/// them with the atlas's frames per side.
///
/// The picture looks along the frame's own direction, so it is the frame as baked, without parallax or blending.
fn impostor_prologue(stage: &mut ThumbnailStage) -> Result<(String, u32), LowerError> {
	let mut layers = [0; 3];
	for (slot, layer) in layers.iter_mut().zip(ImpostorLayer::ALL) {
		*slot = stage.texture(layer.name())?;
	}
	let [albedo, normal_depth, surface] = layers;
	let [frames, projection] = [stage.scalar("frames")?, stage.scalar("projection")?];
	let frames = (frames as u32).max(2);
	let (frame, axes) = impostor_view(ImpostorProjection::from_material_value(projection), frames);

	let [column, row] = frame.map(|index| float_literal(index as f32));
	let scale = float_literal(1.0 / frames as f32);
	let [right, up, backward] = axes.map(|axis| format!("vec3f({})", axis.map(float_literal).join(", ")));
	// A frame's columns run toward the viewer's left. Texels no frame covers hold no normal to normalize.
	let source = format!(
		"	let impostor_uv: vec2f = vec2f({column} + 0.5 - px * 0.5, {row} + 0.5 - py * 0.5) * {scale};
	let impostor_albedo: vec4f = texture_lod(texture_{albedo}, impostor_uv, 0.0);
	let impostor_normal_depth: vec4f = texture_lod(texture_{normal_depth}, impostor_uv, 0.0);
	let impostor_surface: vec4f = texture_lod(texture_{surface}, impostor_uv, 0.0);
	let impostor_base_color: vec3f = vec3f(impostor_albedo.x, impostor_albedo.y, impostor_albedo.z);
	let impostor_coverage: f32 = impostor_albedo.w;
	let impostor_mesh_normal: vec3f = vec3f(impostor_normal_depth.x, impostor_normal_depth.y, impostor_normal_depth.z) * 2.0 - vec3f(1.0, 1.0, 1.0);
	let impostor_view_normal: vec3f = vec3f(dot(impostor_mesh_normal, {right}), dot(impostor_mesh_normal, {up}), dot(impostor_mesh_normal, {backward}));
	let impostor_normal: vec3f = when dot(impostor_view_normal, impostor_view_normal) > 0.0001 {{
		true => {{ normalize(impostor_view_normal) }}
		false => {{ thumbnail_view }}
	}};
	let impostor_roughness: f32 = impostor_surface.x;
	let impostor_metalness: f32 = impostor_surface.y;
	let impostor_occlusion: f32 = impostor_surface.z;
"
	);
	Ok((source, frames))
}

/// Rewords a lowering error for a thumbnail, whose sphere carries every input but the scene behind it.
fn describe_lower_error(error: LowerError) -> String {
	match error {
		LowerError::UnavailableBackdrop { node } => format!(
			"BEMX node #{} reads the scene behind the surface, which a thumbnail's sphere has none of. The most likely cause is a blended material, such as water or glass, that thumbnails can't show.",
			node.index()
		),
		error => error.to_string(),
	}
}

/// The `ThumbnailStage` struct supplies what a BEMX graph reads on a thumbnail's sphere: the locals `material.besl`
/// declares for the shaded point, and each parameter's value as a literal.
struct ThumbnailStage<'p> {
	parameters: &'p [(String, ParameterValue)],
	/// The texture parameters the graph samples, in the order their slots follow [`FIRST_TEXTURE_SLOT`].
	textures: Vec<String>,
	/// Whether the material belongs to the `Impostor` domain, so [`impostor_prologue`] declares its properties.
	impostor: bool,
}

impl ThumbnailStage<'_> {
	/// Returns the index of the texture parameter `name` among the program's textures, adding it the first time.
	fn texture(&mut self, name: &str) -> Result<usize, LowerError> {
		let known = self
			.parameters
			.iter()
			.any(|(parameter, value)| parameter == name && matches!(value, ParameterValue::Image(_)));
		if !known {
			return Err(LowerError::UnknownTexture { name: name.to_string() });
		}
		Ok(self.textures.iter().position(|known| known == name).unwrap_or_else(|| {
			self.textures.push(name.to_string());
			self.textures.len() - 1
		}))
	}

	/// Returns the components of the parameter `name`, which must be of type `type`.
	fn components(&self, name: &str, r#type: bemx::Type) -> Result<&[f32], LowerError> {
		self.parameters
			.iter()
			.find_map(|(parameter, value)| match value {
				ParameterValue::Components(components) if parameter == name && components.len() == r#type.width() => {
					Some(components.as_slice())
				}
				_ => None,
			})
			.ok_or_else(|| LowerError::UnknownParameter {
				name: name.to_string(),
				r#type,
			})
	}

	fn scalar(&self, name: &str) -> Result<f32, LowerError> {
		self.components(name, bemx::Type::Float).map(|components| components[0])
	}
}

impl<'a> Stage<'a> for ThumbnailStage<'_> {
	fn input(&mut self, input: Input) -> Option<Node<'a>> {
		Some(Node::member_expression(match input {
			Input::Position => "thumbnail_position",
			Input::Normal => "thumbnail_normal",
			Input::Tangent => "thumbnail_tangent",
			Input::Bitangent => "thumbnail_bitangent",
			Input::View => "thumbnail_view",
			Input::TexCoord => "thumbnail_uv",
			Input::Time => {
				return Some(Node::accessor(
					Node::member_expression("push_constant"),
					Node::member_expression("time"),
				));
			}
			Input::ScreenPosition => "thumbnail_screen",
		}))
	}

	fn property(&mut self, name: &'a str, r#type: bemx::Type) -> Option<Node<'a>> {
		(self.impostor && IMPOSTOR_PROPERTIES.contains(&(name, r#type))).then(|| Node::member_expression(name))
	}

	fn backdrop(&mut self, _: Backdrop, _: Node<'a>) -> Option<Node<'a>> {
		None
	}

	/// A thumbnail's sphere isn't placed, so its object space is the world's and the normal only needs its length.
	fn object_normal(&mut self, normal: Node<'a>) -> Option<Node<'a>> {
		Some(Node::call("normalize", vec![normal]))
	}

	fn sample(&mut self, texture: &'a str, coordinates: Coordinates<'a>) -> Result<Node<'a>, LowerError> {
		let index = self.texture(texture)?;
		// Compute kernels have no derivatives to pick a level with; the uploaded level is already near the sphere's size.
		Ok(Node::call(
			"texture_lod",
			vec![
				Node::member_expression(format!("texture_{index}")),
				coordinates.value,
				Node::literal_expression("0.0"),
			],
		))
	}

	/// Shows the surface flat: a thumbnail is too small to read relief in, and skips its march.
	fn march(&mut self, march: March<'a>) -> Result<Node<'a>, LowerError> {
		Ok(march.coordinates.value)
	}

	fn parameter(&mut self, name: &'a str, r#type: bemx::Type) -> Result<Node<'a>, LowerError> {
		self.components(name, r#type).map(literal)
	}
}

/// Writes float components as a BESL literal: a scalar, or a vector constructor of their width.
fn literal<'a>(components: &[f32]) -> Node<'a> {
	let scalar = |value: f32| Node::literal_expression(float_literal(value));
	match components {
		[value] => scalar(*value),
		_ => Node::call(
			["", "", "vec2f", "vec3f", "vec4f"][components.len()],
			components.iter().map(|value| scalar(*value)).collect(),
		),
	}
}

/// Writes one float as BESL source: fixed-point, since BESL has no exponents, and zero for a value that isn't finite.
fn float_literal(value: f32) -> String {
	if !value.is_finite() {
		return "0.0".to_string();
	}
	let mut literal = format!("{value:.9}");
	// Trailing zeros past the first decimal carry nothing.
	while literal.ends_with('0') && !literal.ends_with(".0") {
		literal.pop();
	}
	literal
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn the_image_kernel_compiles() {
		let builtins = besl::Builtins::new();
		besl::compile_to_besl(
			&[COMMON_SOURCE, include_str!("texture.besl")].concat(),
			besl::Program::new(&builtins),
		)
		.unwrap_or_else(|error| panic!("The image thumbnail kernel should compile: {error:?}"));
	}

	#[test]
	fn float_literals_are_fixed_point() {
		assert_eq!(float_literal(0.5), "0.5");
		assert_eq!(float_literal(1.0), "1.0");
		assert_eq!(float_literal(-2.25), "-2.25");
		assert_eq!(float_literal(f32::NAN), "0.0");
		assert_eq!(float_literal(1.0e-7), "0.0000001");
	}

	#[test]
	fn a_material_program_compiles_with_its_textures_and_values() {
		let graph = bemx::json::parse(
			r#"{ nodes: [
				{ name: "albedo", node: "image", texture: "albedo", type: "color3" },
				{ name: "tint", node: "parameter", parameter: "tint", type: "color3" },
				{ name: "tinted", node: "multiply", in1: "albedo", in2: "tint" },
				{ name: "surface", node: "surface", base_color: "tinted", roughness: 0.25 },
			] }"#,
		)
		.expect("The test graph should parse.");
		let parameters = [
			("albedo".to_string(), ParameterValue::Image("textures/albedo.png".to_string())),
			("tint".to_string(), ParameterValue::Components(vec![1.0, 0.5, 0.25])),
		];
		let program = material_program("World", &graph, &parameters).expect("The material program should be written.");
		assert_eq!(program.images, ["textures/albedo.png"]);

		let builtins = besl::Builtins::new();
		besl::compile_to_besl(&program.source, besl::Program::new(&builtins))
			.unwrap_or_else(|error| panic!("The material program should compile: {error:?}\n{}", program.source));
	}

	/// A material that stores its normals in object space, as a baked proxy surface does, still gets a thumbnail.
	#[test]
	fn a_material_program_reads_an_object_space_normal() {
		let graph = bemx::json::parse(
			r#"{ nodes: [
				{ name: "stored", node: "constant", value: [0.0, 2.0, 0.0] },
				{ name: "normal", node: "transformnormal", in: "stored", fromspace: "object", tospace: "world" },
				{ name: "surface", node: "surface", normal: "normal" },
			] }"#,
		)
		.expect("The test graph should parse.");
		let program = material_program("World", &graph, &[]).expect("The material program should be written.");

		let builtins = besl::Builtins::new();
		besl::compile_to_besl(&program.source, besl::Program::new(&builtins))
			.unwrap_or_else(|error| panic!("The material program should compile: {error:?}\n{}", program.source));
	}
}
