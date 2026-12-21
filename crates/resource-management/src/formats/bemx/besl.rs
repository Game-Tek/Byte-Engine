//! Lowers BEMX graph nodes into `f32` BESL statements via a renderer-supplied [`Stage`] and [`Lowering`].
//! Each computed node lands in its own local so shared values compute once and only reachable nodes are emitted.
//! ```
//! use besl::parser::Node;
//! use resource_management::formats::bemx::{self, besl::{Coordinates, Input, LowerError, Lowering, Stage}};
//!
//! /// A stage whose shaded point exposes its inputs as plain variables.
//! struct Variables;
//!
//! impl<'a> Stage<'a> for Variables {
//! 	fn input(&mut self, input: Input) -> Option<Node<'a>> {
//! 		Some(Node::member_expression(match input {
//! 			Input::Position => "position",
//! 			Input::Normal => "normal",
//! 			Input::Tangent => "tangent",
//! 			Input::Bitangent => "bitangent",
//! 			Input::View => "view",
//! 			Input::TexCoord => "uv",
//! 			Input::Time => "time",
//! 			Input::ScreenPosition => "screen_position",
//! 		}))
//! 	}
//!
//! 	fn sample(&mut self, texture: &'a str, coordinates: Coordinates<'a>) -> Result<Node<'a>, LowerError> {
//! 		Ok(Node::call("sample", vec![Node::member_expression(texture), coordinates.value]))
//! 	}
//!
//! 	fn parameter(&mut self, name: &'a str, _: bemx::Type) -> Result<Node<'a>, LowerError> {
//! 		Ok(Node::member_expression(name))
//! 	}
//! }
//!
//! let graph = bemx::json::parse(r#"{ nodes: [{ name: "surface", node: "surface", roughness: 0.25 }] }"#)?;
//! let mut lowering = Lowering::new(&graph, Variables);
//! let roughness = lowering.value(graph.surface().roughness.unwrap())?;
//! let (mut statements, _) = lowering.finish();
//!
//! statements.push(Node::member_assignment("roughness", roughness.syntax));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::fmt::{Display, Formatter};

use besl::parser::{Expressions, Node, Nodes};

use super::BEMX_DOCS_PATH;
use super::graph::{BinaryOperator, Channel, Comparison, Graph, Node as GraphNode, NodeId, Type, UnaryOperator, Value};
use crate::online_docs_url;

/// The input each axis of a [`GraphNode::NormalMap`] or [`GraphNode::Parallax`] frame defaults to, in the order the
/// frame lists them.
const NORMAL_MAP_FRAME: [Input; 3] = [Input::Tangent, Input::Bitangent, Input::Normal];

/// The smallest alpha [`GraphNode::Unpremultiply`] divides by, so a fully transparent texel does not divide by zero.
const MINIMUM_ALPHA: f32 = 1.0e-6;

/// The `Input` enum names the values a [`Stage`] supplies about the shaded point and the frame it is shaded in.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Input {
	/// The world-space position, a `vec3f`.
	Position,
	/// The unit world-space geometric normal, a `vec3f`.
	Normal,
	/// The unit world-space tangent, along increasing texture coordinate `u`, a `vec3f`.
	Tangent,
	/// The unit world-space bitangent, toward decreasing texture coordinate `v`, a `vec3f`.
	Bitangent,
	/// The unit world-space direction from the shaded point toward the viewer, a `vec3f`.
	View,
	/// Texture coordinate set zero, a `vec2f`.
	TexCoord,
	/// The frame clock's elapsed time in seconds, an `f32`.
	Time,
	/// Normalized `[0, 1]` screen position (`vec2f`, top-left origin).
	ScreenPosition,
}

/// The `Backdrop` enum names what [`Stage::backdrop`] reads of the opaque scene behind a blended surface.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Backdrop {
	/// The scene's light in the units of emission, a `vec3f`.
	Color,
	/// The world-space position of the nearest opaque surface, a `vec3f`.
	Position,
}

/// Renderer-specific value provider for [`Lowering`] (also tracks graph usage such as texture sampling).
pub trait Stage<'a> {
	/// Returns a BESL expression for `input`, or `None` to fail with [`LowerError::UnavailableInput`].
	fn input(&mut self, input: Input) -> Option<Node<'a>>;

	/// Per-pixel screen-space delta of `input` along `axis` for explicit LOD on computed UVs; return `None` when hardware derivatives handle it.
	fn difference(&mut self, input: Input, axis: ScreenAxis) -> Option<Node<'a>> {
		let _ = (input, axis);

		None
	}

	/// Reads opaque scene `backdrop` at `vec2f` screen position `at`, or `None` to fail with [`LowerError::UnavailableBackdrop`].
	fn backdrop(&mut self, backdrop: Backdrop, at: Node<'a>) -> Option<Node<'a>> {
		let _ = (backdrop, at);

		None
	}

	/// Reads the application's vector field `name` (`vec4f`) at the `vec3f` world position `at`. The default refuses with
	/// [`LowerError::UnavailableField`], for stages whose domain has no world to place a field in.
	fn field(&mut self, name: &'a str, at: Node<'a>) -> Result<Node<'a>, LowerError> {
		let _ = at;

		Err(LowerError::UnavailableField { name: name.to_string() })
	}

	/// Returns a `vec3f` BESL expression of the unit world-space normal that `normal`, a `vec3f`, is in the object space
	/// of the instance being shaded, or `None` to fail with [`LowerError::UnavailableObjectSpace`].
	///
	/// The default refuses, for stages that shade no instance or that run before the instance is placed.
	fn object_normal(&mut self, normal: Node<'a>) -> Option<Node<'a>> {
		let _ = normal;

		None
	}

	/// Reads domain-specific [`GraphNode::GeometricProperty`] `name` (held constant across a pixel), or `None` for [`LowerError::UnavailableProperty`].
	fn property(&mut self, name: &'a str, r#type: Type) -> Option<Node<'a>> {
		let _ = (name, r#type);

		None
	}

	/// Samples `texture` (`vec4f`) at `coordinates`, or returns [`LowerError::UnknownTexture`].
	fn sample(&mut self, texture: &'a str, coordinates: Coordinates<'a>) -> Result<Node<'a>, LowerError>;

	/// Returns a `vec2f` BESL expression of the coordinate where `march` meets its height field, which the
	/// [BEMX reference](/docs/reference/assets/bemx#parallax) specifies.
	///
	/// [`Lowering`] binds the result, so a node marches once however many images sample at it. The default refuses,
	/// for stages whose domain samples no material textures.
	fn march(&mut self, march: March<'a>) -> Result<Node<'a>, LowerError> {
		Err(LowerError::UnavailableImage {
			name: march.texture.to_string(),
		})
	}

	/// Reads parameter `name` (non-trivial expressions are bound once to a local), or returns [`LowerError::UnknownParameter`].
	fn parameter(&mut self, name: &'a str, r#type: Type) -> Result<Node<'a>, LowerError>;
}

/// The `ScreenAxis` enum names the screen direction [`Stage::difference`] steps toward the neighbouring pixel in.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScreenAxis {
	X,
	Y,
}

/// Sampling coordinate plus optional finite differences for explicit texture LOD in [`Stage::sample`].
pub struct Coordinates<'a> {
	/// The `vec2f` coordinate at the shaded pixel.
	pub value: Node<'a>,
	/// Screen-space x/y coordinate deltas, or `None` when the stage supplies no [`Stage::difference`].
	pub differences: Option<[Node<'a>; 2]>,
}

/// The `March` struct hands [`Stage::march`] the view ray of a [`GraphNode::Parallax`] node and the height field it
/// meets.
pub struct March<'a> {
	/// The texture parameter whose first channel holds the height.
	pub texture: &'a str,
	/// Where the ray enters the surface. Its differences pick the level of detail of every height read.
	pub coordinates: Coordinates<'a>,
	/// The `vec3f` direction toward the viewer along the frame's tangent, bitangent, and normal. The bitangent points
	/// toward decreasing texture coordinate `v`.
	pub view: Node<'a>,
	/// The `f32` depth of height zero, in texture-coordinate units.
	pub scale: Node<'a>,
	/// The steps of a ray that meets the surface head-on.
	pub min_steps: u32,
	/// The steps of a ray that grazes the surface.
	pub max_steps: u32,
}

/// Lowered BESL expression (name, literal, or stage expression, so cheap to re-read) paired with its BEMX type.
#[derive(Clone, Debug)]
pub struct Expression<'a> {
	pub syntax: Node<'a>,
	pub r#type: Type,
}

impl<'a> Expression<'a> {
	pub fn new(syntax: Node<'a>, r#type: Type) -> Self {
		Expression { syntax, r#type }
	}

	/// Returns how many float components this value holds.
	pub fn width(&self) -> usize {
		self.r#type.width()
	}

	/// Returns one component of this value. A float is its own only component.
	pub fn component(&self, index: usize) -> Node<'a> {
		component(&self.syntax, index.min(self.width() - 1), self.width())
	}
}

/// Stateful BEMX-to-BESL lowerer: query via [`Lowering::value`]/[`Lowering::tangent_normal`], then extract statements with [`Lowering::finish`].
pub struct Lowering<'a, S> {
	graph: &'a Graph,
	stage: S,
	statements: Vec<Node<'a>>,
	/// The lowered value of each node, once it has been asked for.
	values: Vec<Option<Expression<'a>>>,
	/// The tangent-space normal of each normal-map node, once it has been asked for.
	tangent_normals: Vec<(NodeId, Expression<'a>)>,
	/// Memoized raw `vec4f` texture samples keyed by `(texture, coordinate)` (`None` = mesh UV).
	samples: Vec<((&'a str, Option<NodeId>), Expression<'a>)>,
	/// Lazily populated mask of nodes that vary with `position`/`texcoord`/`screenposition` (for UV differencing).
	varying: Vec<bool>,
	/// Memoized neighbor-pixel node values along X and Y (lazily allocated for computed-UV differencing).
	shifted: [Vec<Option<Expression<'a>>>; 2],
	/// Active finite-difference axis while re-lowering a computed UV at a neighbor pixel.
	shift: Option<ScreenAxis>,
	/// The read of each parameter, shared by every parameter node that reads it.
	parameters: Vec<(&'a str, Expression<'a>)>,
	/// Which nodes the current request reaches, kept between requests so each one reuses the allocation.
	needed: Vec<bool>,
	locals: u32,
}

impl<'a, S: Stage<'a>> Lowering<'a, S> {
	pub fn new(graph: &'a Graph, stage: S) -> Self {
		Lowering {
			graph,
			stage,
			statements: Vec::with_capacity(graph.nodes().len()),
			values: vec![None; graph.nodes().len()],
			tangent_normals: Vec::new(),
			samples: Vec::new(),
			varying: Vec::new(),
			shifted: [Vec::new(), Vec::new()],
			shift: None,
			parameters: Vec::new(),
			needed: vec![false; graph.nodes().len()],
			locals: 0,
		}
	}

	/// Lowers `node` and its dependencies; fails with [`LowerError::NotAValue`] for the surface node.
	pub fn value(&mut self, node: NodeId) -> Result<Expression<'a>, LowerError> {
		if self.graph.r#type(node).is_none() {
			return Err(LowerError::NotAValue { node });
		}

		self.lower_reaching([node])?;

		Ok(self.values[node.index()].clone().expect("The node was lowered above."))
	}

	/// Returns the unnormalized tangent-space normal for a default-frame `NormalMap` node (avoiding a world-space round trip), else `None`.
	pub fn tangent_normal(&mut self, node: NodeId) -> Result<Option<Expression<'a>>, LowerError> {
		let GraphNode::NormalMap { value, scale, frame } = *self.graph.node(node) else {
			return Ok(None);
		};

		// Custom tangent frames can't be returned in geometry tangent space; default geometry axes still count as default.
		let graph = self.graph;
		let own_frame = frame.iter().zip(NORMAL_MAP_FRAME).any(|(axis, input)| {
			axis.is_some_and(|axis| {
				!matches!(
					(graph.node(axis), input),
					(GraphNode::Tangent, Input::Tangent)
						| (GraphNode::Bitangent, Input::Bitangent)
						| (GraphNode::Normal, Input::Normal)
				)
			})
		});

		if own_frame {
			return Ok(None);
		}

		self.lower_reaching([value, scale])?;

		self.tangent(node, value, scale).map(Some)
	}

	/// Returns the stage, so a generator can read what it recorded or ask it for a value.
	pub fn stage(&mut self) -> &mut S {
		&mut self.stage
	}

	/// Binds non-trivial multi-component expressions to a local so components can be read repeatedly without re-evaluation.
	pub fn addressable(&mut self, value: Expression<'a>) -> Expression<'a> {
		// A one-component value is never read through a component, so repeating it costs nothing either.
		if reads_free(&value.syntax) || value.width() == 1 {
			return value;
		}

		self.bind(value.r#type, value.syntax)
	}

	/// Drains emitted statements into `statements` so callers can place each value right before its use to shorten local lifetimes.
	pub fn drain_statements_into(&mut self, statements: &mut Vec<Node<'a>>) {
		statements.append(&mut self.statements);
	}

	/// Returns the statements not taken yet, in the order they run, and the stage.
	pub fn finish(self) -> (Vec<Node<'a>>, S) {
		(self.statements, self.stage)
	}

	/// Iteratively lowers unlowered nodes reachable from `roots` in topological graph order (no recursion).
	fn lower_reaching(&mut self, roots: impl IntoIterator<Item = NodeId>) -> Result<(), LowerError> {
		// Take `needed` out so recursive lowering (computed UV differencing) gets its own scratch buffer.
		let mut needed = std::mem::take(&mut self.needed);
		needed.resize(self.graph.nodes().len(), false);
		let mut last = 0;

		for root in roots {
			needed[root.index()] = true;
			last = last.max(root.index());
		}

		// Inputs always come earlier, so walking backward marks every node a root reaches.
		for index in (0..=last).rev() {
			if needed[index] && self.values[index].is_none() {
				self.graph.nodes()[index].visit_inputs(|input| needed[input.index()] = true);
			}
		}

		let mut result = Ok(());

		for index in 0..=last {
			if needed[index] && self.values[index].is_none() {
				match self.lower(NodeId::from_index(index)) {
					Ok(value) => self.values[index] = Some(value),
					Err(error) => {
						result = Err(error);
						break;
					}
				}
			}
		}

		// Clear the marks for the next request; nothing past `last` was marked.
		needed[..=last].fill(false);
		self.needed = needed;

		result
	}

	/// Returns the stage's read of `input` for node `node`, failing when the stage doesn't carry it.
	fn stage_input(&mut self, node: NodeId, input: Input) -> Result<Node<'a>, LowerError> {
		self.stage.input(input).ok_or(LowerError::UnavailableInput { node, input })
	}

	/// Returns the already lowered value of an input.
	fn input(&self, node: NodeId) -> Expression<'a> {
		self.values[node.index()]
			.clone()
			.expect("Inputs are lowered before the nodes that read them.")
	}

	/// Lowers one node whose inputs are all lowered.
	// One kind per arm keeps the whole node set readable in a single place.
	#[allow(clippy::too_many_lines)]
	fn lower(&mut self, id: NodeId) -> Result<Expression<'a>, LowerError> {
		let graph = self.graph;
		let result = graph
			.r#type(id)
			.expect("Only value nodes are lowered: `value` rejects the surface, and no node reads it.");

		Ok(match graph.node(id) {
			GraphNode::Constant(value) => Expression::new(constant(value), result),
			GraphNode::Parameter { name, r#type } => self.parameter(name, *r#type)?,
			GraphNode::Position => self.moving_input(id, Input::Position, result)?,
			GraphNode::Normal => Expression::new(self.stage_input(id, Input::Normal)?, result),
			GraphNode::Tangent => Expression::new(self.stage_input(id, Input::Tangent)?, result),
			GraphNode::Bitangent => Expression::new(self.stage_input(id, Input::Bitangent)?, result),
			GraphNode::ViewDirection => {
				// BEMX/MaterialX view direction points toward the surface; stages supply surface-to-viewer.
				let view = self.stage_input(id, Input::View)?;

				self.bind(result, Node::operator("-", splat_literal(0.0, 3), view))
			}
			GraphNode::TexCoord { index } => {
				if *index != 0 {
					return Err(LowerError::UnsupportedTexCoord { node: id, index: *index });
				}

				self.moving_input(id, Input::TexCoord, result)?
			}
			GraphNode::Time => Expression::new(self.stage_input(id, Input::Time)?, result),
			GraphNode::ScreenPosition => self.moving_input(id, Input::ScreenPosition, result)?,
			GraphNode::GeometricProperty { name, r#type } => {
				let property = self
					.stage
					.property(name, *r#type)
					.ok_or_else(|| LowerError::UnavailableProperty {
						node: id,
						name: name.clone(),
					})?;

				Expression::new(property, result)
			}
			GraphNode::SceneColor { texcoord } => self.backdrop(id, Backdrop::Color, *texcoord, result)?,
			GraphNode::ScenePosition { texcoord } => self.backdrop(id, Backdrop::Position, *texcoord, result)?,
			GraphNode::Field { name, position } => {
				let at = match position {
					Some(position) => self.input(*position).syntax,
					None => self.stage_input(id, Input::Position)?,
				};
				let read = self.stage.field(name, at)?;

				// Bound once, so a graph that reads several channels of the field samples it once.
				self.bind(result, read)
			}
			GraphNode::Image { texture, texcoord, .. } => {
				// The mesh's own coordinates sample the way the stage always does, with the differences it carries.
				let coordinate = texcoord.filter(|texcoord| !matches!(graph.node(*texcoord), GraphNode::TexCoord { index: 0 }));
				let sample = self.sample(id, texture, coordinate)?;

				self.convert(sample, result)
			}
			GraphNode::Unary { operator, value } => {
				let value = self.input(*value);

				match operator {
					UnaryOperator::Normalize => self.normalize(value)?,
					UnaryOperator::Logarithm => self.logarithm(value),
					operator => {
						let value = self.convert(value, result);
						self.bind(result, component_function(*operator, value.syntax))
					}
				}
			}
			GraphNode::Binary { operator, left, right } => {
				let (left, right) = (self.input(*left), self.input(*right));

				match operator {
					// BESL applies these across components and broadcasts a float operand, so they stay whole.
					BinaryOperator::Add | BinaryOperator::Subtract | BinaryOperator::Multiply | BinaryOperator::Divide => {
						let token = match operator {
							BinaryOperator::Add => "+",
							BinaryOperator::Subtract => "-",
							BinaryOperator::Multiply => "*",
							_ => "/",
						};

						self.bind(result, Node::operator(token, left.syntax, right.syntax))
					}
					// Floored remainder preserves divisor sign; bind operands first since both are read twice.
					BinaryOperator::Modulo => {
						let left = self.convert(left, result);
						let left = self.addressable(left);
						let right = self.convert(right, result);
						let right = self.addressable(right);
						let whole = Node::call("floor", vec![Node::operator("/", left.syntax.clone(), right.syntax.clone())]);

						self.bind(
							result,
							Node::operator("-", left.syntax, Node::operator("*", right.syntax, whole)),
						)
					}
					operator => {
						let intrinsic = match operator {
							BinaryOperator::Power => "pow",
							BinaryOperator::Minimum => "min",
							BinaryOperator::Maximum => "max",
							_ => "atan2",
						};

						self.call(intrinsic, result, vec![left, right])
					}
				}
			}
			GraphNode::Clamp { value, low, high } => {
				let operands = vec![self.input(*value), self.input(*low), self.input(*high)];

				self.call("clamp", result, operands)
			}
			GraphNode::Smoothstep { value, low, high } => {
				// A smooth step takes its edges first and the value last.
				let operands = vec![self.input(*low), self.input(*high), self.input(*value)];

				self.call("smoothstep", result, operands)
			}
			GraphNode::Mix {
				background,
				foreground,
				factor,
			} => {
				let (background, foreground, factor) = (self.input(*background), self.input(*foreground), self.input(*factor));

				self.bind(result, blend(background.syntax, foreground.syntax, factor.syntax))
			}
			GraphNode::Remap {
				value,
				input_low,
				input_high,
				output_low,
				output_high,
			} => {
				let value = self.input(*value);
				let (input_low, input_high) = (self.input(*input_low), self.input(*input_high));
				let (output_low, output_high) = (self.input(*output_low), self.input(*output_high));

				let position = Node::operator(
					"/",
					Node::operator("-", value.syntax, input_low.syntax.clone()),
					Node::operator("-", input_high.syntax, input_low.syntax),
				);
				let span = Node::operator("-", output_high.syntax, output_low.syntax.clone());

				self.bind(
					result,
					Node::operator("+", output_low.syntax, Node::operator("*", position, span)),
				)
			}
			GraphNode::DotProduct { left, right } => {
				let (left, right) = (self.input(*left), self.input(*right));

				let product = if left.width() == 1 {
					Node::operator("*", left.syntax, right.syntax)
				} else {
					Node::call("dot", vec![left.syntax, right.syntax])
				};

				self.bind(result, product)
			}
			GraphNode::CrossProduct { left, right } => {
				let (left, right) = (self.input(*left), self.input(*right));

				self.bind(result, Node::call("cross", vec![left.syntax, right.syntax]))
			}
			GraphNode::Magnitude { value } => {
				let value = self.input(*value);

				self.magnitude(value)
			}
			GraphNode::TransformNormal { value } => {
				let normal = self.input(*value).syntax;
				let world = self
					.stage
					.object_normal(normal)
					.ok_or(LowerError::UnavailableObjectSpace { node: id })?;

				self.bind(result, world)
			}
			GraphNode::Extract { value, index } => {
				let value = self.addressable(self.input(*value));

				self.bind(result, value.component(usize::from(*index)))
			}
			GraphNode::Swizzle { value, channels } => {
				let value = self.addressable(self.input(*value));
				let components = channels
					.iter()
					.map(|channel| match channel.component() {
						Some(index) => value.component(index),
						None => literal(f32::from(*channel == Channel::One)),
					})
					.collect();

				self.bind(result, construct(components))
			}
			GraphNode::Combine { values } => {
				let mut components = Vec::with_capacity(result.width());

				for value in values {
					let part = self.addressable(self.input(*value));

					components.extend((0..part.width()).map(|lane| part.component(lane)));
				}

				self.bind(result, construct(components))
			}
			GraphNode::Convert { value, .. } => {
				let value = self.input(*value);

				self.convert(value, result)
			}
			GraphNode::Luminance { value, weights } => {
				let value = self.input(*value);

				self.luminance(value, *weights)
			}
			GraphNode::Invert { value, amount } => {
				let (value, amount) = (self.input(*value), self.input(*amount));

				self.bind(result, Node::operator("-", amount.syntax, value.syntax))
			}
			GraphNode::Premultiply { value } => {
				let value = self.input(*value);

				self.premultiply(value, true)
			}
			GraphNode::Unpremultiply { value } => {
				let value = self.input(*value);

				self.premultiply(value, false)
			}
			GraphNode::Compare {
				comparison,
				left,
				right,
				then,
				otherwise,
			} => {
				let gate = self.comparison(*comparison, self.input(*left), self.input(*right));
				let (then, otherwise) = (self.input(*then), self.input(*otherwise));

				self.bind(result, blend(otherwise.syntax, then.syntax, gate.syntax))
			}
			GraphNode::Switch { which, values } => {
				let which = self.addressable(self.input(*which));
				let mut terms = Vec::with_capacity(values.len());

				// Every value is weighted by whether the selector picks it, so no branch is needed.
				for (index, value) in values.iter().enumerate() {
					let value = self.input(*value);
					// A value is picked when the selector reaches its position but not the next one.
					let reaches = |edge: f32| Node::call("step", vec![literal(edge), which.syntax.clone()]);
					let gate = self.bind(
						Type::Float,
						Node::operator("-", reaches(index as f32 - 0.5), reaches(index as f32 + 0.5)),
					);

					terms.push(Node::operator("*", value.syntax, gate.syntax));
				}

				let total = terms
					.into_iter()
					.reduce(|total, term| Node::operator("+", total, term))
					.expect("A switch always has a value. The builder checks it.");

				self.bind(result, total)
			}
			GraphNode::NormalMap { value, scale, frame } => {
				let tangent = self.tangent(id, *value, *scale)?;
				let mut world = None;
				// Axes the graph leaves out are the geometry's own.
				for (index, (axis, default)) in frame.iter().copied().zip(NORMAL_MAP_FRAME).enumerate() {
					let axis = match axis {
						Some(axis) => self.input(axis).syntax,
						None => self.stage_input(id, default)?,
					};
					let term = Node::operator("*", axis, tangent.component(index));
					world = Some(match world {
						Some(total) => Node::operator("+", total, term),
						None => term,
					});
				}
				let world = world.expect("A frame has three axes.");

				self.bind(result, Node::call("normalize", vec![world]))
			}
			GraphNode::Parallax {
				texture,
				texcoord,
				scale,
				min_steps,
				max_steps,
				frame,
			} => {
				// At the neighbouring pixel, the result moves by as much as the coordinate the ray enters at. Marching
				// there too would triple the cost, and the jumps between two hits would blur the images at every edge.
				if let Some(axis) = self.shift {
					let moved = self.parallax_shift(id, *texcoord, axis)?;

					return Ok(self.bind(result, moved));
				}

				let coordinates = self.coordinates(id, *texcoord)?;
				let view = self.stage_input(id, Input::View)?;
				let mut lanes = Vec::with_capacity(3);
				for (axis, default) in frame.iter().copied().zip(NORMAL_MAP_FRAME) {
					let axis = match axis {
						Some(axis) => self.input(axis).syntax,
						None => self.stage_input(id, default)?,
					};
					lanes.push(Node::call("dot", vec![view.clone(), axis]));
				}
				let view = self.bind(Type::Vector3, construct(lanes)).syntax;
				let march = March {
					texture,
					coordinates,
					view,
					scale: self.input(*scale).syntax,
					min_steps: *min_steps,
					max_steps: *max_steps,
				};
				let hit = self.stage.march(march)?;

				self.bind(result, hit)
			}
			GraphNode::Surface(_) => unreachable!("The surface produces no value, so it is never lowered."),
		})
	}

	/// Declares a local holding `syntax` and returns an expression that reads it back.
	fn bind(&mut self, r#type: Type, syntax: Node<'a>) -> Expression<'a> {
		let name = format!("bemx_{}", self.locals);

		self.locals += 1;
		self.statements
			.push(Node::let_assignment(name.clone(), type_name(r#type), syntax));

		Expression::new(Node::member_expression(name), r#type)
	}

	/// Memoizes a parameter read, binding non-trivial stage expressions to a local on first use.
	fn parameter(&mut self, name: &'a str, r#type: Type) -> Result<Expression<'a>, LowerError> {
		if let Some((_, read)) = self.parameters.iter().find(|(read, _)| *read == name) {
			return Ok(read.clone());
		}

		let syntax = self.stage.parameter(name, r#type)?;
		let read = if reads_free(&syntax) {
			Expression::new(syntax, r#type)
		} else {
			self.bind(r#type, syntax)
		};

		self.parameters.push((name, read.clone()));

		Ok(read)
	}

	/// Memoizes a raw `vec4f` texture sample at `coordinate` (`None` = mesh UV).
	fn sample(&mut self, node: NodeId, texture: &'a str, coordinate: Option<NodeId>) -> Result<Expression<'a>, LowerError> {
		let key = (texture, coordinate);

		if let Some((_, sample)) = self.samples.iter().find(|(sampled, _)| *sampled == key) {
			return Ok(sample.clone());
		}

		let coordinates = self.coordinates(node, coordinate)?;
		let syntax = self.stage.sample(texture, coordinates)?;
		let sample = self.bind(Type::Vector4, syntax);

		self.samples.push((key, sample.clone()));

		Ok(sample)
	}

	/// Returns the value of `coordinate`, or the mesh's own coordinates when it is `None`, and how it changes across
	/// the pixel.
	fn coordinates(&mut self, node: NodeId, coordinate: Option<NodeId>) -> Result<Coordinates<'a>, LowerError> {
		Ok(match coordinate {
			Some(coordinate) => Coordinates {
				value: self.input(coordinate).syntax,
				differences: self.differences(coordinate)?,
			},
			// The mesh's own coordinates change across the pixel by what the stage measures for them.
			None => Coordinates {
				value: self.stage_input(node, Input::TexCoord)?,
				differences: self
					.stage
					.difference(Input::TexCoord, ScreenAxis::X)
					.zip(self.stage.difference(Input::TexCoord, ScreenAxis::Y))
					.map(|(x, y)| [x, y]),
			},
		})
	}

	/// Returns the value of the parallax node `node` at the neighbouring pixel along `axis`: its hit at the shaded
	/// pixel, plus the change of the coordinate its ray enters at.
	fn parallax_shift(&mut self, node: NodeId, texcoord: Option<NodeId>, axis: ScreenAxis) -> Result<Node<'a>, LowerError> {
		// While inputs are moved, `values` and `shifted` are swapped, so the values at the pixel are in `shifted`.
		let at_pixel = |node: NodeId| {
			self.shifted[axis as usize][node.index()]
				.clone()
				.expect("A coordinate is lowered at the pixel before it is moved.")
				.syntax
		};
		let hit = at_pixel(node);
		let difference = match texcoord {
			Some(texcoord) => Node::operator("-", self.input(texcoord).syntax, at_pixel(texcoord)),
			None => self
				.stage
				.difference(Input::TexCoord, axis)
				.ok_or(LowerError::UnavailableInput {
					node,
					input: Input::TexCoord,
				})?,
		};

		Ok(Node::operator("+", hit, difference))
	}

	/// Computes x/y finite differences of `coordinate` by re-lowering varying ancestors with [`Stage::difference`], or `None` if unsupported.
	fn differences(&mut self, coordinate: NodeId) -> Result<Option<[Node<'a>; 2]>, LowerError> {
		self.mark_varying();

		if !self.varying[coordinate.index()] {
			// Nothing moves a coordinate such as one a parameter sets, so it stays put across the pixel.
			return Ok(Some([splat_literal(0.0, 2), splat_literal(0.0, 2)]));
		}

		let center = self.input(coordinate).syntax;
		let mut difference = |axis| match self.shifted(coordinate, axis) {
			Ok(shifted) => Ok(Some(
				self.bind(Type::Vector2, Node::operator("-", shifted.syntax, center.clone()))
					.syntax,
			)),
			// Coordinate already lowered at center, so `UnavailableInput` here means the stage lacks differences.
			Err(LowerError::UnavailableInput { .. }) => Ok(None),
			Err(error) => Err(error),
		};

		let Some(x) = difference(ScreenAxis::X)? else {
			return Ok(None);
		};
		let Some(y) = difference(ScreenAxis::Y)? else {
			return Ok(None);
		};

		Ok(Some([x, y]))
	}

	/// Lazily marks nodes varying with position/UV/screen-pos; stops at images/normals/backdrops to avoid redundant neighbor samples.
	fn mark_varying(&mut self) {
		if !self.varying.is_empty() {
			return;
		}

		let mut varying = Vec::with_capacity(self.graph.nodes().len());

		for node in self.graph.nodes() {
			let moves = match node {
				GraphNode::Position | GraphNode::TexCoord { .. } | GraphNode::ScreenPosition => true,
				GraphNode::Image { .. }
				| GraphNode::Field { .. }
				| GraphNode::NormalMap { .. }
				| GraphNode::SceneColor { .. }
				| GraphNode::ScenePosition { .. } => false,
				// Only the coordinate the ray enters at moves the result; see `Lowering::parallax_shift`.
				GraphNode::Parallax { texcoord, .. } => texcoord.is_none_or(|texcoord| varying[texcoord.index()]),
				node => {
					let mut moves = false;
					node.visit_inputs(|input| moves |= varying[input.index()]);
					moves
				}
			};

			varying.push(moves);
		}

		self.varying = varying;
	}

	/// Re-lowers only varying ancestors of `coordinate` at the neighbor pixel along `axis`, reusing non-varying center values.
	fn shifted(&mut self, coordinate: NodeId, axis: ScreenAxis) -> Result<Expression<'a>, LowerError> {
		let lane = axis as usize;

		if self.shifted[lane].is_empty() {
			self.shifted[lane] = vec![None; self.graph.nodes().len()];
		}

		for index in 0..=coordinate.index() {
			if !self.varying[index] && self.shifted[lane][index].is_none() {
				self.shifted[lane][index] = self.values[index].clone();
			}
		}

		std::mem::swap(&mut self.values, &mut self.shifted[lane]);
		self.shift = Some(axis);
		let lowered = self.lower_reaching([coordinate]);
		self.shift = None;
		std::mem::swap(&mut self.values, &mut self.shifted[lane]);
		lowered?;

		Ok(self.shifted[lane][coordinate.index()]
			.clone()
			.expect("The coordinate was lowered above."))
	}

	/// Reads `backdrop` at `texcoord` or the shaded pixel's screen position.
	fn backdrop(
		&mut self,
		node: NodeId,
		backdrop: Backdrop,
		texcoord: Option<NodeId>,
		result: Type,
	) -> Result<Expression<'a>, LowerError> {
		let at = match texcoord {
			Some(texcoord) => self.input(texcoord).syntax,
			None => self.stage_input(node, Input::ScreenPosition)?,
		};
		let read = self
			.stage
			.backdrop(backdrop, at)
			.ok_or(LowerError::UnavailableBackdrop { node })?;

		Ok(self.bind(result, read))
	}

	/// Reads `input`, offset by [`Stage::difference`] when currently lowering a shifted neighbor coordinate.
	fn moving_input(&mut self, node: NodeId, input: Input, result: Type) -> Result<Expression<'a>, LowerError> {
		let at = self.stage_input(node, input)?;

		let Some(axis) = self.shift else {
			return Ok(Expression::new(at, result));
		};

		let difference = self
			.stage
			.difference(input, axis)
			.ok_or(LowerError::UnavailableInput { node, input })?;

		Ok(self.bind(result, Node::operator("+", at, difference)))
	}

	/// Returns the tangent-space normal a normal-map node decodes, decoding it on first use.
	fn tangent(&mut self, node: NodeId, value: NodeId, scale: NodeId) -> Result<Expression<'a>, LowerError> {
		if let Some((_, tangent)) = self.tangent_normals.iter().find(|(decoded, _)| *decoded == node) {
			return Ok(tangent.clone());
		}

		let encoded = self.addressable(self.input(value));
		let scale = self.input(scale);

		// Decode XY from [0, 1] and reconstruct Z so 2-channel and 3-channel normal maps decode identically.
		let decode =
			|index: usize| Node::operator("-", Node::operator("*", encoded.component(index), literal(2.0)), literal(1.0));
		let plane = self.bind(Type::Vector2, construct(vec![decode(0), decode(1)]));
		let height = Node::call(
			"sqrt",
			vec![Node::call(
				"max",
				vec![
					literal(0.0),
					Node::operator(
						"-",
						literal(1.0),
						Node::call("dot", vec![plane.syntax.clone(), plane.syntax.clone()]),
					),
				],
			)],
		);

		// Scaling the tangent-plane components alone tilts the normal without changing which way it faces.
		let tangent = self.bind(
			Type::Vector3,
			construct(vec![
				Node::operator("*", plane.component(0), scale.syntax.clone()),
				Node::operator("*", plane.component(1), scale.syntax),
				height,
			]),
		);

		self.tangent_normals.push((node, tangent.clone()));

		Ok(tangent)
	}

	/// Calls a BESL component-wise intrinsic after converting all operands to `result` width.
	fn call(&mut self, intrinsic: &'static str, result: Type, operands: Vec<Expression<'a>>) -> Expression<'a> {
		let operands = operands
			.into_iter()
			.map(|operand| self.convert(operand, result).syntax)
			.collect();

		self.bind(result, Node::call(intrinsic, operands))
	}

	/// Writes a natural logarithm, as a base-2 logarithm scaled by ln 2.
	fn logarithm(&mut self, value: Expression<'a>) -> Expression<'a> {
		let logarithm = Node::call("log2", vec![value.syntax]);

		self.bind(value.r#type, Node::operator("*", logarithm, literal(std::f32::consts::LN_2)))
	}

	/// Writes a value's length.
	fn magnitude(&mut self, value: Expression<'a>) -> Expression<'a> {
		let length = match value.width() {
			1 => Node::call("abs", vec![value.syntax]),
			_ => Node::call("length", vec![value.syntax]),
		};

		self.bind(Type::Float, length)
	}

	/// Writes a value scaled to unit length.
	fn normalize(&mut self, value: Expression<'a>) -> Result<Expression<'a>, LowerError> {
		// BESL registers `normalize` for vectors only, so a float divides by its own magnitude instead.
		if value.width() >= 2 {
			return Ok(self.bind(value.r#type, Node::call("normalize", vec![value.syntax])));
		}

		let value = self.addressable(value);
		let length = self.magnitude(value.clone());

		Ok(self.bind(value.r#type, Node::operator("/", value.syntax, length.syntax)))
	}

	/// Writes the zero-or-one gate of a comparison.
	fn comparison(&mut self, comparison: Comparison, left: Expression<'a>, right: Expression<'a>) -> Expression<'a> {
		let (left, right) = (left.syntax, right.syntax);
		// A step is one when its second argument reaches its first, which spells every comparison here.
		let not_below = |edge: &Node<'a>, value: &Node<'a>| Node::call("step", vec![edge.clone(), value.clone()]);

		let gate = match comparison {
			Comparison::GreaterOrEqual => not_below(&right, &left),
			Comparison::Equal => Node::operator("*", not_below(&right, &left), not_below(&left, &right)),
			Comparison::Greater => Node::operator("-", literal(1.0), not_below(&left, &right)),
		};

		self.bind(Type::Float, gate)
	}

	/// Writes a colour's luminance across every one of its colour channels, keeping its alpha.
	fn luminance(&mut self, value: Expression<'a>, weights: [f32; 3]) -> Expression<'a> {
		let value = self.addressable(value);
		let total = (0..3)
			.map(|index| Node::operator("*", value.component(index), literal(weights[index])))
			.reduce(|total, term| Node::operator("+", total, term))
			.expect("A colour has three channels.");
		let total = self.bind(Type::Float, total);

		let mut components = vec![total.syntax.clone(), total.syntax.clone(), total.syntax];

		if value.width() == 4 {
			components.push(value.component(3));
		}

		self.bind(value.r#type, construct(components))
	}

	/// Writes a colour with its alpha multiplied into, or divided out of, its colour channels.
	fn premultiply(&mut self, value: Expression<'a>, multiply: bool) -> Expression<'a> {
		let value = self.addressable(value);
		let alpha = value.component(3);

		let mut components: Vec<Node<'a>> = (0..3)
			.map(|index| {
				let channel = value.component(index);

				if multiply {
					Node::operator("*", channel, alpha.clone())
				} else {
					// A transparent texel carries no colour, so keep the divisor away from zero.
					Node::operator("/", channel, Node::call("max", vec![alpha.clone(), literal(MINIMUM_ALPHA)]))
				}
			})
			.collect();

		components.push(alpha);

		self.bind(Type::Vector4, construct(components))
	}

	/// Resizes `value` to `result` width: splats scalars, pads narrower vectors with `1.0` (MaterialX alpha), truncates wider ones.
	fn convert(&mut self, value: Expression<'a>, result: Type) -> Expression<'a> {
		let (source, target) = (value.width(), result.width());

		if source == target {
			return Expression::new(value.syntax, result);
		}

		let value = self.addressable(value);
		let components = (0..target)
			.map(|index| match index {
				_ if source == 1 => value.syntax.clone(),
				index if index < source => value.component(index),
				_ => literal(1.0),
			})
			.collect();

		self.bind(result, construct(components))
	}
}

/// Writes one of the functions that apply to each component of a value.
fn component_function<'a>(operator: UnaryOperator, value: Node<'a>) -> Node<'a> {
	let intrinsic = match operator {
		UnaryOperator::Absolute => "abs",
		UnaryOperator::Floor => "floor",
		UnaryOperator::Ceil => "ceil",
		UnaryOperator::Round => "round",
		UnaryOperator::Sign => "sign",
		UnaryOperator::SquareRoot => "sqrt",
		UnaryOperator::Exponential => "exp",
		UnaryOperator::Sine => "sin",
		UnaryOperator::Cosine => "cos",
		UnaryOperator::Tangent => "tan",
		UnaryOperator::ArcSine => "asin",
		// BESL has no inverse cosine, and the two inverse functions are complements.
		UnaryOperator::ArcCosine => {
			return Node::operator("-", literal(std::f32::consts::FRAC_PI_2), Node::call("asin", vec![value]));
		}
		UnaryOperator::Logarithm | UnaryOperator::Normalize => {
			unreachable!("Logarithms and normalization have their own writers in `lower`.")
		}
	};

	Node::call(intrinsic, vec![value])
}

/// Writes a linear blend between two values.
fn blend<'a>(from: Node<'a>, to: Node<'a>, factor: Node<'a>) -> Node<'a> {
	Node::operator("+", from.clone(), Node::operator("*", Node::operator("-", to, from), factor))
}

/// Writes a constant as a BESL expression.
pub fn constant<'a>(value: &Value) -> Node<'a> {
	match value {
		// The common case needs no component list.
		Value::Float(value) => literal(*value),
		value => construct(value.components().iter().copied().map(literal).collect()),
	}
}

/// Returns the BESL `f32` type that holds a value of `type`, as lowered values and generator declarations spell it.
pub fn type_name(r#type: Type) -> &'static str {
	match r#type {
		Type::Float => "f32",
		Type::Vector2 => "vec2f",
		Type::Vector3 => "vec3f",
		Type::Vector4 => "vec4f",
	}
}

const COMPONENT_NAMES: [&str; 4] = ["x", "y", "z", "w"];

/// Returns whether reading `syntax` again costs nothing: it is a name or a literal.
fn reads_free(syntax: &Node<'_>) -> bool {
	matches!(
		syntax.node(),
		Nodes::Expression(Expressions::Member { .. } | Expressions::Literal { .. })
	)
}

/// Extracts one lane from `value` (returns `value` directly for scalars since BESL has no `f32.x`).
pub fn component<'a>(value: &Node<'a>, index: usize, width: usize) -> Node<'a> {
	if width <= 1 {
		return value.clone();
	}

	Node::accessor(value.clone(), Node::member_expression(COMPONENT_NAMES[index]))
}

/// Assembles float components back into a value of their combined width.
pub fn construct<'a>(mut components: Vec<Node<'a>>) -> Node<'a> {
	if components.len() == 1 {
		return components.remove(0);
	}

	let r#type = Type::from_width(components.len()).expect("Lowered values hold one to four components.");

	Node::call(type_name(r#type), components)
}

/// Formats `|value|` as a decimal BESL literal without exponents (sign is handled by [`literal`]).
fn digits(value: f32) -> String {
	// A material has no meaningful infinite or undefined value, so fold both into a finite one.
	let value = if value.is_finite() { value.abs() } else { 0.0 };

	let mut text = format!("{value}");

	if text.contains(['e', 'E']) {
		// Nine decimals cover the whole f32 subnormal range without reaching for an exponent.
		text = format!("{value:.9}");
	}

	if !text.contains('.') {
		text.push_str(".0");
	}

	text
}

/// Writes a float as a BESL expression, subtracting from zero when it is negative.
pub fn literal<'a>(value: f32) -> Node<'a> {
	let digits = Node::literal_expression(digits(value));

	if value.is_sign_negative() && value != 0.0 {
		return Node::operator("-", Node::literal_expression("0.0"), digits);
	}

	digits
}

/// Writes a constant of the given width, repeating one number across every lane.
fn splat_literal<'a>(value: f32, width: usize) -> Node<'a> {
	construct((0..width).map(|_| literal(value)).collect())
}

/// Stage-capability error during BEMX lowering (graphs are already well-typed).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LowerError {
	/// The surface node was asked for a value, which it does not produce.
	NotAValue { node: NodeId },
	/// A texture coordinate set other than zero was read.
	UnsupportedTexCoord { node: NodeId, index: u32 },
	/// A parameter node names a parameter the material does not declare with that type.
	UnknownParameter { name: String, r#type: Type },
	/// An image node names a texture the material does not declare.
	UnknownTexture { name: String },
	/// Node reads a stage input unavailable in this pass.
	UnavailableInput { node: NodeId, input: Input },
	/// A node reads the scene behind the surface in a stage whose surfaces have none drawn behind them.
	UnavailableBackdrop { node: NodeId },
	/// A `geompropvalue` node names a property the stage's domain doesn't carry.
	UnavailableProperty { node: NodeId, name: String },
	/// A `transformnormal` node reads the object space of an instance in a stage that shades none.
	UnavailableObjectSpace { node: NodeId },
	/// Image node samples a texture in a domain that forbids material images (e.g., impostors).
	UnavailableImage { name: String },
	/// A field node reads a vector field in a stage that has no world position to read it at.
	UnavailableField { name: String },
	/// A graph reads more distinct vector fields than a material of the stage's renderer can name.
	TooManyFields { name: String, limit: usize },
}

impl Display for LowerError {
	fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
		let docs = online_docs_url(BEMX_DOCS_PATH);

		match self {
			LowerError::NotAValue { node } => write!(
				f,
				"BEMX node #{} produces no value. The most likely cause is a generator asking for the surface node's value instead of its inputs'.",
				node.index()
			),
			LowerError::UnsupportedTexCoord { node, index } => write!(
				f,
				"BEMX node #{} reads texture coordinate set {index}. The most likely cause is a material written for meshes with several coordinate sets; the material stage carries set zero only. See {docs}.",
				node.index()
			),
			LowerError::UnknownParameter { name, r#type } => write!(
				f,
				"Material parameter '{name}' of type {} is not declared. The most likely cause is a BEMX parameter node whose name or type differs from the material's variables. See {docs}.",
				r#type.name()
			),
			LowerError::UnknownTexture { name } => write!(
				f,
				"Material texture '{name}' is not declared. The most likely cause is a BEMX image node whose texture is missing from the material's Texture2D variables. See {docs}."
			),
			LowerError::UnavailableInput { node, input } => write!(
				f,
				"BEMX node #{} reads the {input:?} input, which this shader stage doesn't carry. The most likely cause is a masked material whose `opacity` reads geometry other than texture coordinates, which the masked passes don't carry, or an `Impostor` material that reads the mesh's geometry, which it replaces. Compute the value from what the stage's domain lists. See {docs}.",
				node.index()
			),
			LowerError::UnavailableBackdrop { node } => write!(
				f,
				"BEMX node #{} reads the scene behind the surface, which this shader stage draws before that scene exists. The most likely cause is a `scenecolor` or `sceneposition` node that a value of this stage, such as a masked `opacity`, depends on. Compute that value without those nodes. See {docs}.",
				node.index()
			),
			LowerError::UnavailableProperty { node, name } => write!(
				f,
				"BEMX node #{} reads the geometric property '{name}', which this material's domain doesn't carry. The most likely cause is a misspelt property or a graph written for another domain. Use a property the domain lists. See {docs}.",
				node.index()
			),
			LowerError::UnavailableObjectSpace { node } => write!(
				f,
				"BEMX node #{} turns a normal out of object space, which this material's domain or this surface input doesn't have. The most likely cause is a `transformnormal` node in a UI or decal material, or one that `displacement` reads. Read the normal in world space instead. See {docs}.",
				node.index()
			),
			LowerError::UnavailableImage { name } => write!(
				f,
				"A BEMX image node samples '{name}', but this material's domain samples no images. The most likely cause is an `Impostor` material whose graph reads an image; its surface comes from the impostor's baked views. Read the domain's geometric properties instead. See {docs}."
			),
			LowerError::UnavailableField { name } => write!(
				f,
				"A BEMX field node reads the vector field '{name}', but this material's domain has no world to place a field in. The most likely cause is a `UI` or `Impostor` material whose graph reads a field. Remove the node, or drive the value through a dynamic parameter. See {docs}."
			),
			LowerError::TooManyFields { name, limit } => write!(
				f,
				"A BEMX field node reads the vector field '{name}', but the graph already reads {limit} other fields. The most likely cause is a material that combines many fields. Read at most {limit} distinct fields in one graph, or combine them into one field in the application. See {docs}."
			),
		}
	}
}

impl std::error::Error for LowerError {}

#[cfg(test)]
mod tests;
