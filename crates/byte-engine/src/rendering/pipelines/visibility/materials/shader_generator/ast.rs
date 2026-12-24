//! The statements wrapped around a material body, and the parser-tree transforms applied to them.

use besl::parser::{Node, Nodes};

use super::sources::*;
use crate::rendering::pipelines::visibility::materials::features::remove_statements_reading;

/// Parses one reusable BESL helper function from an isolated source scope.
pub(super) fn parse_besl_function(source: &'static str) -> Node<'static> {
	// The source starts with the function's name, which the errors name.
	let name = source.trim_start().split(':').next().unwrap_or(source);
	let mut root = besl::parse(source).unwrap_or_else(|error| {
		panic!(
			"Failed to parse `{name}`. The most likely cause is invalid BESL syntax in the visibility shader module: {error:?}"
		)
	});
	match root.node_mut() {
		Nodes::Scope { children, .. } if children.len() == 1 => children.remove(0),
		_ => panic!(
			"Invalid `{name}` helper scope. The most likely cause is that its BESL source defines more than one top-level element."
		),
	}
}

/// Extracts the statements of one BESL helper function so they can be spliced into `main`.
pub(super) fn parse_besl_statements(source: &'static str) -> Vec<Node<'static>> {
	match parse_besl_function(source).node_mut() {
		Nodes::Function { statements, .. } => std::mem::take(statements),
		_ => panic!("Invalid helper `{source}`. The most likely cause is that its BESL source no longer defines a function."),
	}
}

/// The `MaterialReconstructionFeatures` struct records what a material reads and writes, so the prefix reconstructs
/// only the pixel attributes it needs and the suffix rotates only a normal it wrote.
#[derive(Clone, Copy, Default)]
pub(super) struct MaterialReconstructionFeatures {
	/// The material reads the vertex texture coordinates, directly or by sampling a texture.
	pub reads_uv: bool,
	/// The material reads the tangent or the bitangent.
	pub reads_tangent_frame: bool,
	/// The material writes a tangent-space normal, which the suffix turns out of the tangent frame.
	pub writes_normal: bool,
	/// The material samples an image at coordinates computed from the position, so it reads how the position changes
	/// across the pixel. Material evaluation always has that change; a ray tracing hit sizes it from the ray cone.
	pub reads_position_difference: bool,
	/// The material writes light that passes through its surface, which the suffix adds where the surface doesn't
	/// reflect.
	pub writes_transmission: bool,
	/// The material writes the share of light that crosses its surface, so the suffix lights it from its far side too.
	pub writes_translucency: bool,
}

impl MaterialReconstructionFeatures {
	/// Reports whether the prefix rebuilds the tangent frame.
	pub(super) fn needs_tangent_frame(self) -> bool {
		self.reads_tangent_frame || self.writes_normal
	}

	/// Reports whether the prefix interpolates the texture coordinates, which the tangent frame is built from too.
	pub(super) fn needs_uv(self) -> bool {
		self.reads_uv || self.needs_tangent_frame()
	}
}

impl MaterialReconstructionFeatures {
	/// Returns what any of `features` needs, so one reconstruction serves every material of an uber shader.
	pub(super) fn union(features: impl IntoIterator<Item = Self>) -> Self {
		features.into_iter().fold(Self::default(), |all, features| Self {
			reads_uv: all.reads_uv || features.reads_uv,
			reads_tangent_frame: all.reads_tangent_frame || features.reads_tangent_frame,
			writes_normal: all.writes_normal || features.writes_normal,
			reads_position_difference: all.reads_position_difference || features.reads_position_difference,
			writes_transmission: all.writes_transmission || features.writes_transmission,
			writes_translucency: all.writes_translucency || features.writes_translucency,
		})
	}
}

/// Statements that pick a per-material pipeline's pixel from its slot's list and reconstruct the pixel's surface
/// before the material body runs.
pub(super) fn material_evaluation_prefix_statements(features: MaterialReconstructionFeatures) -> Vec<Node<'static>> {
	let mut statements = parse_besl_statements(MATERIAL_EVALUATION_LIST_SOURCE);
	statements.extend(material_surface_statements(features, false));
	statements
}

/// Statements that start an opaque uber shader's thread: the workgroup window of indirect diffuse texels, then the
/// thread's own pixel of its tile and the arm key of its material, `material_arm`. The thread then returns at a pixel
/// the other opaque shader shades; `translucent_arm_bit` and `clears_background` are declared first.
pub(super) fn material_evaluation_tile_statements() -> Vec<Node<'static>> {
	let mut statements = material_evaluation_tile_window_statements();
	statements.extend(parse_besl_statements(MATERIAL_EVALUATION_TILE_SOURCE));
	statements.extend(parse_besl_statements(MATERIAL_EVALUATION_TILE_KIND_SOURCE));
	statements
}

/// Statements that load an opaque uber shader tile's workgroup window of indirect diffuse texels and wait for it.
pub(super) fn material_evaluation_tile_window_statements() -> Vec<Node<'static>> {
	parse_besl_statements(MATERIAL_EVALUATION_TILE_WINDOW_SOURCE)
}

/// Statements that rebuild the pixel's surface, the attributes `features` asks for, and the material outputs' defaults.
/// `forward` picks the forward shader's prefix, which reads the rasterizer's interpolated attributes, over the one that
/// reconstructs them from the visibility buffer after a pixel source.
pub(super) fn material_surface_statements(features: MaterialReconstructionFeatures, forward: bool) -> Vec<Node<'static>> {
	let (prefix, uv) = if forward {
		(MATERIAL_FORWARD_PREFIX_SOURCE, MATERIAL_FORWARD_UV_SOURCE)
	} else {
		(MATERIAL_EVALUATION_PREFIX_SOURCE, MATERIAL_EVALUATION_UV_SOURCE)
	};
	let mut statements = parse_besl_statements(prefix);
	// Opaque evaluation writes the pixel's motion while the triangle it rebuilt is still live; the forward shaders draw
	// the blended layer, which `Velocity` doesn't hold.
	if !forward {
		statements.extend(parse_besl_statements(MATERIAL_EVALUATION_POSITION_DERIVATIVE_SOURCE));
		statements.extend(parse_besl_statements(MATERIAL_EVALUATION_MOTION_SOURCE));
	}
	if features.needs_uv() {
		statements.extend(parse_besl_statements(uv));
	}
	if features.needs_tangent_frame() {
		statements.extend(parse_besl_statements(MATERIAL_EVALUATION_TANGENT_SOURCE));
	}
	statements.extend(parse_besl_statements(MATERIAL_EVALUATION_DEFAULTS_SOURCE));
	statements
}

/// Shared prefix statements for deferred surface shaders: omits `position_derivative_x/y` (unless `has_decals` needs
/// them after the arm dispatch) and defers UV/derivative/TBN reconstruction into each arm that uses them.
pub(super) fn deferred_surface_prefix_statements(has_decals: bool) -> Vec<Node<'static>> {
	let mut statements = parse_besl_statements(MATERIAL_EVALUATION_PREFIX_SOURCE);
	if has_decals {
		statements.extend(parse_besl_statements(MATERIAL_EVALUATION_POSITION_DERIVATIVE_SOURCE));
	}
	statements.extend(parse_besl_statements(MATERIAL_EVALUATION_MOTION_SOURCE));
	statements.extend(parse_besl_statements(MATERIAL_EVALUATION_DEFAULTS_SOURCE));
	statements
}

/// Per-arm UV, position-derivative, and TBN statements sunk into a deferred surface arm when `features` needs them.
pub(super) fn deferred_arm_surface_statements(
	features: MaterialReconstructionFeatures,
	prefix_has_position_derivative: bool,
) -> Vec<Node<'static>> {
	let mut statements = Vec::new();
	if features.needs_uv() {
		statements.extend(parse_besl_statements(MATERIAL_EVALUATION_UV_SOURCE));
	}
	if !prefix_has_position_derivative && (features.needs_tangent_frame() || features.reads_position_difference) {
		statements.extend(parse_besl_statements(MATERIAL_EVALUATION_POSITION_DERIVATIVE_SOURCE));
	}
	if features.needs_tangent_frame() {
		statements.extend(parse_besl_statements(MATERIAL_EVALUATION_TANGENT_SOURCE));
	}
	statements
}

/// Statements that resolve a blended surface's first shadowed sun, `first_sun_visibility`, which the lighting suffix
/// reads. They go right after [`material_surface_statements`], before the material body, so the shadow filter runs
/// while little else is live.
pub(super) fn material_blended_sun_statements() -> Vec<Node<'static>> {
	parse_besl_statements(MATERIAL_EVALUATION_BLENDED_SUN_SOURCE)
}

/// Statements that rebuild the hit point of a closest-hit shader with the attributes `features` asks for, before a
/// material body runs.
pub(super) fn material_hit_prefix_statements(features: MaterialReconstructionFeatures) -> Vec<Node<'static>> {
	hit_prefix_statements(features, MATERIAL_HIT_FOOTPRINT_SOURCE, MATERIAL_HIT_DEFAULTS_SOURCE)
}

/// Statements that rebuild the hit point of a proxy surface bake's closest-hit shader for the union `features` of its
/// arms, before the arms' dispatch.
pub(super) fn proxy_transfer_prefix_statements(features: MaterialReconstructionFeatures) -> Vec<Node<'static>> {
	hit_prefix_statements(features, PROXY_TRANSFER_FOOTPRINT_SOURCE, PROXY_TRANSFER_DEFAULTS_SOURCE)
}

/// Statements that write a proxy surface bake's payload after the arms' dispatch, ending with the shader's `return`.
pub(super) fn proxy_transfer_suffix_statements() -> Vec<Node<'static>> {
	parse_besl_statements(PROXY_TRANSFER_SUFFIX_SOURCE)
}

/// Statements that turn the normal an arm of a proxy surface bake's closest-hit shader wrote out of the tangent frame,
/// or keep the hit's vertex normal for an arm that wrote none.
pub(super) fn proxy_transfer_normal_statements(features: MaterialReconstructionFeatures) -> Vec<Node<'static>> {
	parse_besl_statements(if features.writes_normal {
		PROXY_TRANSFER_TANGENT_NORMAL_SOURCE
	} else {
		PROXY_TRANSFER_GEOMETRY_NORMAL_SOURCE
	})
}

/// Builds a closest-hit prefix: the hit point, then the texture coordinates, position differences, and tangent frame
/// `features` asks for, sized by the footprint `footprint` declares, then the outputs `defaults` declares.
fn hit_prefix_statements(
	features: MaterialReconstructionFeatures,
	footprint: &'static str,
	defaults: &'static str,
) -> Vec<Node<'static>> {
	let mut statements = parse_besl_statements(MATERIAL_HIT_PREFIX_SOURCE);
	if features.needs_uv() || features.reads_position_difference {
		statements.extend(parse_besl_statements(footprint));
	}
	if features.needs_uv() {
		statements.extend(parse_besl_statements(MATERIAL_HIT_UV_SOURCE));
	}
	if features.reads_position_difference {
		statements.extend(parse_besl_statements(MATERIAL_HIT_POSITION_DIFFERENCE_SOURCE));
	}
	if features.needs_tangent_frame() {
		statements.extend(parse_besl_statements(MATERIAL_HIT_TANGENT_SOURCE));
	}
	statements.extend(parse_besl_statements(defaults));
	statements
}

/// Statements that write a closest-hit shader's payload after its material body runs, ending with its `return`.
pub(super) fn material_hit_suffix_statements() -> Vec<Node<'static>> {
	parse_besl_statements(MATERIAL_HIT_SUFFIX_SOURCE)
}

/// Statements that light the material outputs after the material body runs.
///
/// They hold the code of every feature; the program that takes them removes the left-out ones' with
/// [`VisibilityFeatures::remove_left_out_code`](super::super::features::VisibilityFeatures::remove_left_out_code).
///
/// `decals` is the decal block, which [`material_decal_statements`] builds from the decal materials' arms.
pub(super) fn material_evaluation_suffix_statements<'a>(
	features: MaterialReconstructionFeatures,
	decals: Vec<Node<'a>>,
) -> Vec<Node<'a>> {
	let mut statements: Vec<Node<'a>> = material_normal_statements(features);
	// Decals change the material's outputs before the surface resolve reads the albedo. A bake without decals strips it.
	statements.extend(decals);
	statements.extend(material_surface_resolve_statements());
	statements.extend(material_lighting_statements(false, false, true));
	if !features.writes_transmission {
		remove_statements_reading(&mut statements, "transmission");
	}
	// The far-side lighting reads `translucency` or a local computed from it, so a material that is not translucent
	// compiles none of it.
	if !features.writes_translucency {
		remove_statements_reading(&mut statements, "translucency");
	}
	statements
}

/// Returns the decal block of an opaque evaluation shader with `dispatch`, the `when` over the decal materials' arms,
/// in the place of the block's marker statement.
pub(super) fn material_decal_statements<'a>(dispatch: Node<'a>) -> Vec<Node<'a>> {
	/// Puts `dispatch` in the place of the statement that assigns the marker, wherever the loops nest it.
	fn place<'a>(statements: &mut Vec<Node<'a>>, dispatch: &mut Option<Node<'a>>) {
		for statement in statements.iter_mut() {
			let marks = match statement.node_mut() {
				Nodes::ForLoop { statements, .. } => {
					place(statements, dispatch);
					false
				}
				Nodes::When { arms, .. } => {
					arms.iter_mut().for_each(|arm| place(&mut arm.statements, dispatch));
					false
				}
				Nodes::Expression(besl::parser::Expressions::Operator { left, .. }) => matches!(
					left.node(),
					Nodes::Expression(besl::parser::Expressions::Member { name }) if *name == DECAL_ARMS_MARKER
				),
				_ => false,
			};
			if marks && let Some(dispatch) = dispatch.take() {
				*statement = dispatch;
			}
		}
	}

	let mut statements: Vec<Node<'a>> = parse_besl_statements(MATERIAL_EVALUATION_DECALS_SOURCE);
	let mut dispatch = Some(dispatch);
	place(&mut statements, &mut dispatch);
	assert!(dispatch.is_none(), "The decal block names where its arms go.");
	statements
}

/// Statements that turn the normal a material body wrote out of the tangent frame, or keep the geometric normal for
/// a material that wrote none.
pub(super) fn material_normal_statements(features: MaterialReconstructionFeatures) -> Vec<Node<'static>> {
	let normal_source = if features.writes_normal {
		MATERIAL_EVALUATION_TANGENT_NORMAL_SOURCE
	} else {
		MATERIAL_EVALUATION_GEOMETRY_NORMAL_SOURCE
	};
	parse_besl_statements(normal_source)
}

/// Statements that resolve what lighting reads of the surface beyond the material's outputs, see
/// [`MATERIAL_EVALUATION_SURFACE_RESOLVE_SOURCE`]. They run after [`material_normal_statements`], right before
/// [`material_lighting_statements`] in a monolithic shader and before the G-buffer writes in a deferred surface shader.
pub(super) fn material_surface_resolve_statements() -> Vec<Node<'static>> {
	parse_besl_statements(MATERIAL_EVALUATION_SURFACE_RESOLVE_SOURCE)
}

/// Declares the deferred surface shaders' outputs, the G-buffer attachments, at their locations in the render pass.
/// The rendering reference's deferred G-buffer specifies each one, and the deferred render pass attaches the images
/// in the same order. `surface_indirect` sits at attachment 7 (after `Lit` at 5 and `local_diffuse` at 6) and is
/// omitted when `include_indirect` is `false`.
pub(super) fn deferred_gbuffer_outputs(include_indirect: bool) -> Vec<Node<'static>> {
	let mut outputs: Vec<Node<'static>> = [
		("surface_albedo", "vec4f", 0u8),
		("surface_normal", "u32", 1u8),
		("surface_emission", "vec4f", 2u8),
		("surface_geometry", "u32", 3u8),
		("surface_scattering", "vec4f", 4u8),
	]
	.into_iter()
	.map(|(name, format, location)| Node::output(name, format, location))
	.collect();
	if include_indirect {
		outputs.push(Node::output(
			"surface_indirect",
			"u32",
			super::super::super::render_pass::DEFERRED_INDIRECT_ATTACHMENT as u8,
		));
	}
	outputs
}

/// Declares the `lit_output` fragment color attachment at `location`.
pub(super) fn lit_fragment_output(location: u8) -> Node<'static> {
	Node::output("lit_output", "vec4f", location)
}

/// Statements that light the material outputs and write the shown debug views, with the code of every feature, which the
/// program that takes them strips of the left-out ones. An uber shader's scope reads the indirect diffuse taps from its tile window.
/// When `fragment_output` is `true`, the lit color is written to the `lit_output` fragment attachment instead of the
/// `lit_map` storage image. When `transparent_reflections` is `true`, the specular reflection is left out of the lit
/// color and handed to the transparent phase's half-resolution trace instead. When `include_local_lights` is `false`,
/// the clustered local-light loop is omitted because deferred mode evaluates local lights in a separate additive draw.
pub(super) fn material_lighting_statements(
	fragment_output: bool,
	transparent_reflections: bool,
	include_local_lights: bool,
) -> Vec<Node<'static>> {
	let mut statements = parse_besl_statements(MATERIAL_EVALUATION_SUFFIX_DIRECT_SOURCE);
	if include_local_lights {
		statements.extend(parse_besl_statements(MATERIAL_EVALUATION_LOCAL_LIGHTS_SOURCE));
	} else if !transparent_reflections {
		statements.extend(parse_besl_statements(MATERIAL_LIGHTING_LOCAL_COMBINE_SOURCE));
	}
	statements.extend(parse_besl_statements(MATERIAL_EVALUATION_SUFFIX_FINAL_SOURCE));
	statements.extend(parse_besl_statements(if transparent_reflections {
		MATERIAL_REFLECTION_TRANSPARENT_SOURCE
	} else {
		MATERIAL_REFLECTION_INLINE_SOURCE
	}));
	statements.extend(parse_besl_statements(if fragment_output {
		MATERIAL_LIT_FRAGMENT_OUTPUT_SOURCE
	} else {
		MATERIAL_LIT_STORAGE_OUTPUT_SOURCE
	}));
	statements.extend(parse_besl_statements(MATERIAL_DEBUG_VIEW_SOURCE));
	statements
}

/// Declares the debug view table, the push-constant member of each view, and the BESL that writes the shown views,
/// all from one list, so the shader's order cannot drift from the declared names.
macro_rules! material_debug_views {
	($(($name:literal, $color:literal)),+ $(,)?) => {
		/// The debug views material evaluation declares, in the order the shader numbers them: each view's name, as
		/// `render.debug.view.<manager>.<name>` selects it, and the display-ready color it writes, as a BESL `vec4f`
		/// expression over the material's variables.
		pub(crate) const MATERIAL_DEBUG_VIEWS: [(&str, &str); [$($name),+].len()] = [$(($name, $color)),+];

		/// The push-constant `bool` member of each of [`MATERIAL_DEBUG_VIEWS`], in order: `debug_view_` and the view's
		/// name.
		pub(crate) const MATERIAL_DEBUG_VIEW_MEMBERS: [&str; MATERIAL_DEBUG_VIEWS.len()] =
			[$(concat!("debug_view_", $name)),+];

		/// The statements that write each shown debug view of [`MATERIAL_DEBUG_VIEWS`]. Shown views write consecutive
		/// pool slots in view order, so each shown view writes the next slot. Every statement reads a `debug_view_`
		/// member, so a bake without debug views drops them all.
		const MATERIAL_DEBUG_VIEW_SOURCE: &str = concat!(
			"material_evaluation_debug_views: fn () -> void {\n\tlet debug_view_next_slot: u32 = push_constant.debug_view_first_slot;\n",
			$(
				"\t// ", $name, "\n\twhen push_constant.debug_view_", $name,
				" {\n\t\ttrue => {\n\t\t\twrite(material_evaluation.debug_view_targets[debug_view_next_slot], pixel_coordinates, ",
				$color,
				");\n\t\t\tdebug_view_next_slot = debug_view_next_slot + 1;\n\t\t}\n\t\tfalse => {}\n\t}\n",
			)+
			"}\n",
		);
	};
}

material_debug_views!(
	(
		"normals",
		"vec4f(f32(normal.x) * 0.5 + 0.5, f32(normal.y) * 0.5 + 0.5, f32(normal.z) * 0.5 + 0.5, 1.0)"
	),
	("albedo", "vec4f(f32(albedo.x), f32(albedo.y), f32(albedo.z), 1.0)"),
	("roughness", "vec4f(f32(roughness), f32(roughness), f32(roughness), 1.0)"),
	("metalness", "vec4f(f32(metalness), f32(metalness), f32(metalness), 1.0)"),
	("occlusion", "vec4f(f32(occlusion), f32(occlusion), f32(occlusion), 1.0)"),
	// The irradiance reaching the surface from every light and the environment, pre-exposed like the lit map and
	// compressed with `x / (1 + x)` so daylight stays readable. The suffix sums it at this view's index.
	(
		"irradiance",
		"vec4f(exposed_irradiance.x / (1.0 + exposed_irradiance.x), exposed_irradiance.y / (1.0 + exposed_irradiance.y), exposed_irradiance.z / (1.0 + exposed_irradiance.z), 1.0)"
	),
);

/// The names of [`MATERIAL_DEBUG_VIEWS`], as the pipeline manager declares them.
pub(crate) const MATERIAL_DEBUG_VIEW_NAMES: [&str; MATERIAL_DEBUG_VIEWS.len()] = {
	let mut names = [""; MATERIAL_DEBUG_VIEWS.len()];
	let mut index = 0;
	while index < names.len() {
		names[index] = MATERIAL_DEBUG_VIEWS[index].0;
		index += 1;
	}
	names
};
