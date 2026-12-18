//! Composing a USD stage and finding the meshes it places.
//!
//! This layer only reads the composed scene: it names each placed mesh by the layer and spec path that author its
//! points, and converts its world transform to the engine's axes. Turning those placements into a level, and baking
//! the geometry they name, happen in the handler.

use std::collections::HashMap;

use math::{AABB, Point};
use openusd::{gf, sdf, usd, vt};
use openusd_schemas::geom::{self, PointInstancerSchema};

use super::{
	axes::{EnginePlacement, LayerAxes},
	resolver::SourceResolver,
};
use crate::{asset::handler::SourceReader, resources::ModelSpace};

/// The `StageMesh` struct is one geometry a stage places, however often it does.
#[derive(Debug)]
pub(super) struct StageMesh {
	/// The resource ID of the geometry, `<layer>#mesh<path>`.
	pub(super) id: String,
	/// The box around its points, in the engine's axes, when the bake asked for it and the mesh has points.
	pub(super) bounds: Option<AABB<ModelSpace>>,
}

/// The `PlacedMesh` struct is one mesh a stage places: which geometry it draws and where.
#[derive(Debug, PartialEq)]
pub(super) struct PlacedMesh {
	/// The index of the geometry in [`StagePlacements::meshes`].
	pub(super) mesh: usize,
	pub(super) placement: EnginePlacement,
}

/// The `StagePlacements` struct is everything composing one stage produced: the distinct meshes, where it places
/// them, in traversal order, and the warnings to report.
#[derive(Debug, Default)]
pub(super) struct StagePlacements {
	pub(super) meshes: Vec<StageMesh>,
	pub(super) placed: Vec<PlacedMesh>,
	pub(super) warnings: Vec<String>,
}

/// The time the bake reads attributes at: a value's earliest time sample, or its default when it has none.
const READ_TIME: usd::TimeCode = usd::TimeCode::EARLIEST;

/// How many prims a stage composes before the bake closes it and opens it again for the rest.
///
/// A stage keeps every prim and layer it ever composed, which for a whole map is more than a computer's memory. What the
/// walk still needs of them is only the paths left to visit, so it can go on in a new stage. Tests use a small number, so
/// they all cross from one stage to the next.
const COMPOSED_PRIMS: usize = if cfg!(test) { 4 } else { 1 << 17 };

/// Which prims of a prototype a copy of it shows. Prototypes are often abstract or not defined, which keeps them from
/// being drawn where they're authored, so neither matters here.
const PROTOTYPE_PRIMS: usd::PrimPredicate = usd::PrimPredicate::new(
	usd::PrimStatus::ACTIVE.union(usd::PrimStatus::LOADED),
	usd::PrimStatus::empty(),
);

/// Composes the stage whose root layer is the resource `root`, reading layers through `reader`, and returns the
/// meshes it places, as the [placed meshes](/docs/reference/assets/usd#placed-meshes) rules define.
///
/// With `bounds`, it also reads the points of each distinct mesh to measure it, which a stage that isn't cut into
/// cells has no use for.
///
/// Fails with a message that names the cause when the root layer doesn't open or a layer the stage reaches doesn't
/// compose.
pub(super) fn place_meshes(reader: SourceReader, root: &str, bounds: bool) -> Result<StagePlacements, String> {
	let open = || {
		usd::Stage::builder()
			.resolver(SourceResolver::new(reader.clone()))
			.schema_registry(openusd_schemas::schema_registry())
			.open(root)
			.map_err(|error| format!("its root layer doesn't open: {error}"))
	};
	let composed = |stage: &usd::Stage| match stage.composition_errors().first() {
		Some(error) => Err(format!("a layer it reaches doesn't compose: {error}")),
		None => Ok(()),
	};
	let mut stage = open()?;
	let axes = layer_axes(&stage.root_layer());
	let root_prim = stage
		.prim(sdf::Path::abs_root())
		.map_err(|error| format!("the stage has no root prim: {error}"))?;
	let mut walk = Walk {
		measure: bounds,
		transforms: geom::XformCache::new(READ_TIME),
		meshes: Vec::new(),
		mesh_axes: Vec::new(),
		mesh_indices: HashMap::new(),
		layer_axes: HashMap::new(),
		scattering: Vec::new(),
		warnings: Vec::new(),
	};
	let mut placed = Vec::new();
	let mut pending = Vec::new();
	walk.push_children(&root_prim, Purpose::Default, None, &mut pending)?;
	drop(root_prim);
	// The meshes of one prim, converted as soon as it's visited, so a stage's matrices are never all in memory.
	let mut parts = Vec::new();
	while let Some((prim, inherited)) = pending.pop() {
		walk.visit(&prim, inherited, None, &mut parts, &mut pending)?;
		let (mut sheared, mut collapsed) = (0usize, 0usize);
		for part in parts.drain(..) {
			let Some(placement) = axes.placement(&walk.mesh_axes[part.mesh], part.transform) else {
				collapsed += 1;
				continue;
			};
			sheared += usize::from(placement.sheared);
			placed.push(PlacedMesh {
				mesh: part.mesh,
				placement,
			});
		}
		if sheared > 0 {
			walk.warnings.push(format!(
				"Prim '{}' places {sheared} sheared meshes, which a placement can't hold. The most likely cause is an uneven scale above a rotation in its transforms. The placements keep their closest rotation and scale; scale evenly, or bake the shear into the points.",
				prim.path()
			));
		}
		if collapsed > 0 {
			walk.warnings.push(format!(
				"Prim '{}' leaves out {collapsed} meshes whose transform has a zero scale. The most likely cause is a collapsed axis in its transforms or in the `scales` of an instancer. Give every axis a scale other than zero.",
				prim.path()
			));
		}

		if stage.indexed_count() >= COMPOSED_PRIMS && !pending.is_empty() {
			composed(&stage)?;
			log::debug!(
				"USD stage '{root}' placed {} meshes so far. Its next part starts with {} prims to visit.",
				placed.len(),
				pending.len()
			);
			// Every prim holds its stage, so only the paths of the pending ones outlive it.
			let paths: Vec<_> = pending
				.drain(..)
				.map(|(prim, purpose)| (prim.path().clone(), purpose))
				.collect();
			walk.transforms = geom::XformCache::new(READ_TIME);
			drop((prim, stage));
			stage = open()?;
			for (path, purpose) in paths {
				let prim = stage
					.prim(path)
					.map_err(|error| format!("a prim of the stage can't be found again: {error}"))?;
				pending.push((prim, purpose));
			}
		}
	}

	composed(&stage)?;
	Ok(StagePlacements {
		meshes: walk.meshes,
		placed,
		warnings: walk.warnings,
	})
}

/// The `Part` struct is one mesh found under a prim, before it's converted to the engine's axes.
#[derive(Clone, Copy)]
struct Part {
	/// The index of the geometry in [`Walk::meshes`].
	mesh: usize,
	/// Its transform relative to the space it was searched in: the stage, or the parent of a prototype.
	transform: gf::Mat4d,
}

/// The `Walk` struct is what searching a stage for meshes keeps from one prim to the next: the distinct geometries found
/// so far, and what was read once to be used for many prims.
struct Walk {
	/// Whether to read the bounds of each geometry.
	measure: bool,
	transforms: geom::XformCache,
	meshes: Vec<StageMesh>,
	/// The change of basis of the layer that authors each of `meshes`.
	mesh_axes: Vec<LayerAxes>,
	/// Where each geometry is in `meshes`, by its ID.
	mesh_indices: HashMap<String, usize>,
	/// The change of basis of each layer that authors points, by its identifier.
	layer_axes: HashMap<String, LayerAxes>,
	/// The instancers whose prototypes are being searched, outermost first.
	scattering: Vec<sdf::Path>,
	warnings: Vec<String>,
}

impl Walk {
	/// Adds the meshes `prim` places to `parts`, and the prims to visit below it to `pending`.
	///
	/// `inherited` is the purpose of its parent. `space` is the parent of the prototype being searched, which transforms
	/// are relative to, or `None` outside of one.
	fn visit(
		&mut self,
		prim: &usd::Prim,
		inherited: Purpose,
		space: Option<&usd::Prim>,
		parts: &mut Vec<Part>,
		pending: &mut Vec<(usd::Prim, Purpose)>,
	) -> Result<(), String> {
		if token(prim, "visibility")?.as_deref() == Some("invisible") {
			return Ok(());
		}
		let purpose = match authored_token(prim, "purpose")?.as_deref() {
			Some("default") => Purpose::Default,
			Some("render") => Purpose::Render,
			Some(_) => return Ok(()),
			None => inherited,
		};
		let kind = prim.type_name().map_err(|error| uncomposed(prim, error))?;
		match kind.as_ref().map(|name| name.as_str()) {
			Some("Mesh") => {
				if let Some(mesh) = self.mesh(prim)? {
					let transform = self.transform(prim, space)?;
					parts.push(Part { mesh, transform });
				}
			}
			// The prims below an instancer only show through its copies.
			Some("PointInstancer") => return self.scatter(prim, purpose, space, parts),
			_ => {}
		}
		self.push_children(prim, purpose, space, pending)
	}

	/// Adds the children of `prim` to `pending`, in reverse, so that they pop in namespace order.
	fn push_children(
		&self,
		prim: &usd::Prim,
		purpose: Purpose,
		space: Option<&usd::Prim>,
		pending: &mut Vec<(usd::Prim, Purpose)>,
	) -> Result<(), String> {
		let shown = if space.is_some() {
			PROTOTYPE_PRIMS
		} else {
			usd::PrimPredicate::DEFAULT
		};
		// Instance proxies place their own meshes, as if the prims weren't instanceable.
		let children = prim
			.filtered_children(shown.with_instance_proxies(true))
			.map_err(|error| uncomposed(prim, error))?;
		pending.extend(children.into_iter().rev().map(|child| (child, purpose)));
		Ok(())
	}

	/// Returns the transform of `prim` relative to `space`, or to the stage.
	fn transform(&mut self, prim: &usd::Prim, space: Option<&usd::Prim>) -> Result<gf::Mat4d, String> {
		match space {
			Some(space) => self
				.transforms
				.relative_transform(prim, space)
				.map(|(transform, _)| transform),
			None => self.transforms.local_to_world_transform(prim),
		}
		.map_err(|error| format!("the transform of '{}' doesn't compose: {error}", prim.path()))
	}

	/// Returns the index of the geometry of the mesh `prim`, or `None` when no layer authors its points.
	fn mesh(&mut self, prim: &usd::Prim) -> Result<Option<usize>, String> {
		let Some((layer, id)) = geometry_site(prim)? else {
			return Ok(None);
		};
		if let Some(&known) = self.mesh_indices.get(&id) {
			return Ok(Some(known));
		}
		let axes = *self
			.layer_axes
			.entry(layer.identifier().to_string())
			.or_insert_with(|| layer_axes(&layer));
		let bounds = if self.measure { points_bounds(prim, &axes)? } else { None };
		let index = self.meshes.len();
		self.meshes.push(StageMesh { id: id.clone(), bounds });
		self.mesh_axes.push(axes);
		self.mesh_indices.insert(id, index);
		Ok(Some(index))
	}

	/// Adds the meshes of every copy the point instancer `prim` scatters to `parts`, as the
	/// [scattered copies](/docs/reference/assets/usd#scattered-copies) rules define.
	fn scatter(
		&mut self,
		prim: &usd::Prim,
		purpose: Purpose,
		space: Option<&usd::Prim>,
		parts: &mut Vec<Part>,
	) -> Result<(), String> {
		if self.scattering.contains(prim.path()) {
			self.warnings.push(format!(
				"Instancer '{}' places nothing inside its own copies. The most likely cause is a prototype that holds the instancer. Target a prim that doesn't.",
				prim.path()
			));
			return Ok(());
		}
		let Some(copies) =
			Copies::read(prim).map_err(|error| format!("the copies of '{}' don't resolve: {error}", prim.path()))?
		else {
			self.warnings.push(format!(
				"Instancer '{}' places nothing. The most likely cause is that its `protoIndices` has no value, or that its `positions` or `ids` hold another number of elements. Author one element of each for every copy.",
				prim.path()
			));
			return Ok(());
		};
		let instancer = self.transform(prim, space)?;

		// The meshes of each prototype, searched once for all of its copies.
		let mut found: Vec<Option<Vec<Part>>> = vec![None; copies.prototypes.len()];
		self.scattering.push(prim.path().clone());
		let mut missing = 0usize;
		for (index, transform) in copies.placed {
			// A negative index becomes one past every prototype.
			let index = index as usize;
			let Some(Some(root)) = copies.prototypes.get(index) else {
				missing += 1;
				continue;
			};
			let meshes = match &mut found[index] {
				Some(meshes) => meshes,
				unsearched => unsearched.insert(self.prototype(root, purpose)?),
			};
			let copy = transform * instancer;
			parts.extend(meshes.iter().map(|part| Part {
				mesh: part.mesh,
				transform: part.transform * copy,
			}));
		}
		self.scattering.pop();
		if missing > 0 {
			self.warnings.push(format!(
				"Instancer '{}' leaves out {missing} copies. The most likely cause is a `protoIndices` element that names no target of `prototypes`, or a target that isn't a prim. Target a prim for every index.",
				prim.path()
			));
		}
		Ok(())
	}

	/// Returns the meshes of the prototype `root`, relative to its parent, for an instancer of `purpose`.
	fn prototype(&mut self, root: &usd::Prim, purpose: Purpose) -> Result<Vec<Part>, String> {
		let mut parts = Vec::new();
		let Some(space) = root.parent() else {
			return Ok(parts);
		};
		if !root.is_active().map_err(|error| uncomposed(root, error))? {
			return Ok(parts);
		}
		let mut pending = vec![(root.clone(), purpose)];
		while let Some((prim, inherited)) = pending.pop() {
			self.visit(&prim, inherited, Some(&space), &mut parts, &mut pending)?;
		}
		Ok(parts)
	}
}

/// The `Copies` struct is what a point instancer scatters: its prototypes, and where a copy of which one goes.
struct Copies {
	/// The prim each target of `prototypes` names, or `None` for one that names none.
	prototypes: Vec<Option<usd::Prim>>,
	/// Each copy's index among the prototypes and its transform relative to the instancer.
	placed: Vec<(i32, gf::Mat4d)>,
}

impl Copies {
	/// Reads the copies the instancer `prim` shows, or `None` when its attributes don't describe any.
	fn read(prim: &usd::Prim) -> Result<Option<Self>, openusd_schemas::SchemaError> {
		let Some(instancer) = geom::PointInstancer::get(prim.stage(), prim.path().clone())? else {
			return Ok(None);
		};
		let (Some(indices), Some(positions)) = (instancer.proto_indices_at(READ_TIME)?, instancer.positions_at(READ_TIME)?)
		else {
			return Ok(None);
		};
		let mask = instancer.mask_at(READ_TIME, None)?;
		if positions.len() != indices.len() || !(mask.is_empty() || mask.len() == indices.len()) {
			return Ok(None);
		}
		let scales = instancer.scales_at(READ_TIME)?.unwrap_or_default();
		let precise = instancer.orientationsf_at(READ_TIME)?.filter(|values| !values.is_empty());
		let orientations = match precise {
			Some(values) => quaternions(values),
			None => quaternions(instancer.orientations_at(READ_TIME)?.unwrap_or_default()),
		};
		// The instancer's own method also moves copies by their velocities from their first sample to the time asked
		// for, which is infinitely far from the earliest time.
		let transforms = geom::InstanceArrays {
			proto_indices: &indices,
			positions: &positions,
			scales: &scales,
			orientations: &orientations,
			mask: &mask,
			..Default::default()
		}
		.transforms_at(prim.stage(), READ_TIME, &[])?;
		let shown = indices
			.into_iter()
			.enumerate()
			.filter(|(copy, _)| mask.get(*copy).copied().unwrap_or(true))
			.map(|(_, index)| index);
		let prototypes = instancer
			.prototypes_rel()
			.targets()?
			.into_iter()
			.map(|target| {
				let prim = prim.stage().prim(target)?;
				Ok(prim.is_valid()?.then_some(prim))
			})
			.collect::<Result<_, openusd::Error>>()?;
		Ok(Some(Self {
			prototypes,
			placed: shown.zip(transforms).collect(),
		}))
	}
}

/// Returns `values`, quaternions of any precision, in double precision.
fn quaternions<Q: Into<[f64; 4]>>(values: Vec<Q>) -> Vec<gf::Quatd> {
	values.into_iter().map(|value| value.into().into()).collect()
}

/// Returns the message for `prim`, which doesn't compose because of `error`.
fn uncomposed(prim: &usd::Prim, error: openusd::Error) -> String {
	format!("the prim '{}' doesn't compose: {error}", prim.path())
}

/// The `Purpose` enum is the purpose of a placed prim. Prims of other purposes, and their descendants, place nothing.
#[derive(Clone, Copy)]
enum Purpose {
	Default,
	Render,
}

/// Returns the layer that authors the strongest `points` value of the mesh `prim`, with the resource ID of its
/// geometry, `<layer>#mesh<path>`, or `None` when no layer authors one.
fn geometry_site(prim: &usd::Prim) -> Result<Option<(sdf::LayerHandle, String)>, String> {
	let info = prim
		.attribute("points")
		.resolve_info_at(READ_TIME)
		.map_err(|error| format!("the points of '{}' don't resolve: {error}", prim.path()))?;
	Ok(info.spec_site().map(|site| {
		let id = format!("{}#mesh{}", site.layer.identifier(), site.path.prim_path());
		(site.layer.clone(), id)
	}))
}

/// Returns the box around the points of the mesh `prim`, converted by `axes`, or `None` for a mesh without any.
fn points_bounds(prim: &usd::Prim, axes: &LayerAxes) -> Result<Option<AABB<ModelSpace>>, String> {
	let points: Option<vt::Value> = prim
		.attribute("points")
		.get_at(READ_TIME)
		.map_err(|error| format!("the points of '{}' don't resolve: {error}", prim.path()))?;
	let bounds = |points: &mut dyn Iterator<Item = [f64; 3]>| {
		points
			.map(|point| {
				let [x, y, z] = axes.point(point);
				AABB::new(Point::new(x, y, z), Point::new(x, y, z))
			})
			.reduce(|bounds, point| bounds.union(&point))
	};
	Ok(match points {
		Some(vt::Value::Vec3fVec(points)) => bounds(&mut points.iter().map(|point| [point.x, point.y, point.z].map(f64::from))),
		Some(vt::Value::Vec3dVec(points)) => bounds(&mut points.iter().map(|point| [point.x, point.y, point.z])),
		_ => None,
	})
}

/// Returns the change of basis of `layer`, from its metadata.
fn layer_axes(layer: &sdf::LayerHandle) -> LayerAxes {
	let root = layer.pseudo_root().ok().flatten();
	LayerAxes::from_metadata(|name| root.as_ref().and_then(|root| root.field(name).ok().flatten()))
}

/// Returns the token value of the attribute `name` of `prim`, its schema's fallback included.
fn token(prim: &usd::Prim, name: &str) -> Result<Option<String>, String> {
	let value: Option<vt::Value> = prim
		.attribute(name)
		.get_at(READ_TIME)
		.map_err(|error| format!("the `{name}` of '{}' doesn't resolve: {error}", prim.path()))?;
	Ok(match value {
		Some(vt::Value::Token(token)) => Some(token.as_str().to_string()),
		_ => None,
	})
}

/// Returns the token value of the attribute `name` of `prim` when a layer authors one, and `None` when only the
/// schema's fallback holds it.
fn authored_token(prim: &usd::Prim, name: &str) -> Result<Option<String>, String> {
	let attribute = prim.attribute(name);
	let authored = attribute
		.has_authored_value()
		.map_err(|error| format!("the `{name}` of '{}' doesn't resolve: {error}", prim.path()))?;
	if !authored {
		return Ok(None);
	}
	token(prim, name)
}
