//! Cutting a level into cells, as the [cells reference](/docs/reference/assets/levels#cells) specifies.
//!
//! The work is in three layers. [`sort_into_cells`] only decides which cell holds each placement, from the
//! placements' boxes. [`cut`] stores each cell's placements as a level and returns the entities of the level that was
//! cut, so every handler that bakes a level, whatever it reads, shares it. [`bake_cell_resource`] answers requests for
//! one cell: a proxy is a bake of its own, made from the cell's stored level rather than from the source, since
//! reading a whole stage again for each of its proxies would take far longer than the proxies do.

use std::collections::{BTreeMap, HashMap};

use math::AABB;
use utils::r#async::StreamExt as _;

use super::super::{
	ResourceId, commit_mesh,
	handler::{BakeContext, LoadErrors, STORE_GROUP_RESOURCES},
};
use super::level::{
	EntitySource, LaidOut, Object, RESOURCE_REFERENCE, Value, lay_out, segment_proxy, static_placement, stored_components,
};
use crate::{
	ProcessedAsset,
	asset::{
		BEADType, mesh_precision,
		proxy::{ProxySampling, ProxySource, bake_surface},
	},
	processing::processors::mesh::{BakedPrimitive, MeshPrecision, MeshSettings, Placement, ProxyGeometry, level_within},
	resource::reader::read_target::ReadTargetsMut,
	resources::{
		ModelSpace,
		geometry::{
			level::Level,
			mesh::{Mesh, MeshModel},
		},
		shading::material::VariantModel,
	},
};

/// The fragment prefixes of a cell's level and of its proxy, each followed by `<step>/<column>/<row>`.
const CELLS_FRAGMENT_PREFIX: &str = "cells/";
const PROXIES_FRAGMENT_PREFIX: &str = "proxies/";

const DOCS_PATH: &str = "reference/assets/levels#cells";

/// The share of a proxy's error that picks the detail level of each mesh.
const DETAIL_LEVEL_SHARE: f32 = 0.5;
/// The share of a proxy's error that each step which reduces the merged geometry may take, simplifying and joining.
const REDUCTION_SHARE: f32 = 0.25;
/// How much a proxy's error grows each time the proxy doesn't fit its budget. A larger step takes fewer tries, but
/// leaves more of the budget unused.
const ERROR_STEP: f32 = std::f32::consts::SQRT_2;

/// The most steps a level is cut in, each with cells twice as long as the last.
const MAX_STEPS: u32 = 16;
/// How many cells and placements too long for one a level may be left with after its last step. A grid's cells never
/// merge across its axes, so as many as four can remain however long they get.
const LAST_STEP_REMAINDER: usize = 4;

/// How far above a texel a baked surface's rays start, in proxy errors. A proxy lies within its error of what it's
/// made from, but along its own normal the distance can be longer.
const SURFACE_REACH: f32 = 2.0;
/// The fewest and the most texels along each side of a baked surface's textures that `cells.proxy.resolution` allows.
const SURFACE_SIDES: std::ops::RangeInclusive<u32> = 64..=4096;

/// How many meshes a bake that reads many of them asks for at once.
const MESH_CONCURRENCY: usize = 8;

/// The `CellSettings` struct holds the `cells` object of a level's sidecar, with its defaults filled in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct CellSettings {
	/// Meters along each side of a cell.
	size: f32,
	/// The distance of every segment, in meters.
	distance: f32,
	/// How far a proxy's surface may lie from the surfaces it stands for, in meters.
	error: f32,
	/// The triangles a proxy may hold at full detail.
	triangles: u32,
	/// What a proxy draws with.
	surface: ProxySurfaceSource,
	/// The most texels along each side of a baked surface's textures.
	resolution: u32,
	/// How finely proxies are stored, from the `precision` object beside `cells`.
	precision: MeshPrecision,
}

/// The `ProxySurfaceSource` enum is the `cells.proxy.surface` setting: where a proxy's materials come from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum ProxySurfaceSource {
	/// One material and textures of the proxy's own, drawn from the surfaces it stands for.
	#[default]
	Baked,
	/// The materials of the proxy's placements.
	Source,
}

/// The `CellsManifest` struct is the `cells` object as written, before it's checked.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct CellsManifest {
	size: f32,
	distance: Option<f32>,
	#[serde(default)]
	proxy: ProxyManifest,
}

#[derive(Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
struct ProxyManifest {
	error: Option<f32>,
	triangles: Option<u32>,
	surface: ProxySurfaceSource,
	resolution: Option<u32>,
}

impl CellSettings {
	/// Returns the settings of the cells of `step`, whose every length doubles with each step.
	fn at_step(self, step: u32) -> Self {
		let scale = (step as f32).exp2();
		Self {
			size: self.size * scale,
			distance: self.distance * scale,
			error: self.error * scale,
			triangles: self.triangles,
			surface: self.surface,
			resolution: self.resolution,
			precision: self.precision,
		}
	}

	/// Reads the `cells` object of a level's sidecar, or `None` without one, with the precision its proxies take. The
	/// error completes a sentence about the settings.
	fn read(sidecar: Option<&BEADType>) -> Result<Option<Self>, String> {
		let precision = mesh_precision(sidecar)?;
		let Some(value) = sidecar.and_then(|sidecar| sidecar.get("cells")) else {
			return Ok(None);
		};
		let CellsManifest { size, distance, proxy } = <CellsManifest as serde::Deserialize>::deserialize(value)
			.map_err(|error| format!("`cells` is invalid: {error}"))?;
		let length = |value: f32, name: &str| {
			(value.is_finite() && value > 0.0)
				.then_some(value)
				.ok_or_else(|| format!("`cells.{name}` is {value}, but it must be a length above zero"))
		};
		let size = length(size, "size")?;
		let distance = length(distance.unwrap_or(size * 4.0), "distance")?;
		let error = length(proxy.error.unwrap_or(distance / 1000.0), "proxy.error")?;
		let triangles = proxy.triangles.unwrap_or(50_000);
		if !(1_000..=1_000_000).contains(&triangles) {
			return Err(format!(
				"`cells.proxy.triangles` is {triangles}, but it must be from 1,000 through 1,000,000"
			));
		}
		let resolution = proxy.resolution.unwrap_or(512);
		if !(resolution.is_power_of_two() && SURFACE_SIDES.contains(&resolution)) {
			return Err(format!(
				"`cells.proxy.resolution` is {resolution}, but it must be a power of two from 64 through 4,096"
			));
		}
		Ok(Some(Self {
			size,
			distance,
			error,
			triangles,
			surface: proxy.surface,
			resolution,
			precision,
		}))
	}
}

/// Returns how the level `level` asks to be cut, or `None` for a level that isn't.
///
/// The settings become an input of this bake, so changing them bakes it again.
pub(super) async fn cell_settings(
	context: &BakeContext<'_>,
	level: ResourceId<'_>,
) -> Result<Option<CellSettings>, LoadErrors> {
	let sidecar = context.load_sidecar(level).await?;
	CellSettings::read(sidecar.as_ref()).map_err(|cause| {
		context.error(format_args!(
			"Level '{}' can't be cut into cells. The most likely cause is its settings file: {cause}. Fix the field in '{}.bead'; see {}.",
			level.as_ref(),
			level.as_ref(),
			crate::online_docs_url(DOCS_PATH)
		));
		LoadErrors::FailedToProcess
	})
}

/// The `Cell` struct is one square of a step's grid with what it holds.
#[derive(Debug, PartialEq)]
struct Cell {
	column: i32,
	row: i32,
	/// The smallest box around the boxes of everything it holds.
	bounds: AABB<ModelSpace>,
	/// The position of each placement among the level's entities, ascending.
	placements: Vec<usize>,
	/// The position of each cell it's the parent of among the cells of the step before, ascending.
	children: Vec<usize>,
}

/// The `Step` struct gathers the cells of one step by row and column.
#[derive(Default)]
struct Step(BTreeMap<(i32, i32), Cell>);

impl Step {
	/// Returns the cell at `column` and `row`, grown to hold something with `bounds`.
	fn grow(&mut self, column: i32, row: i32, bounds: &AABB<ModelSpace>) -> &mut Cell {
		let cell = self.0.entry((row, column)).or_insert_with(|| Cell {
			column,
			row,
			bounds: *bounds,
			placements: Vec::new(),
			children: Vec::new(),
		});
		cell.bounds = cell.bounds.union(bounds);
		cell
	}
}

/// Sorts the entities of a level into steps of cells by their `boxes`, where `None` marks an entity that isn't a
/// placement with known bounds. The cells of the first step are `size` long.
///
/// Returns the positions of the entities the level keeps, then the cells of each step by row and column. The level
/// holds the cells of the last step, and every other cell belongs to its parent in the next one.
fn sort_into_cells(boxes: &[Option<AABB<ModelSpace>>], size: f32) -> (Vec<usize>, Vec<Vec<Cell>>) {
	let mut long: Vec<_> = boxes
		.iter()
		.enumerate()
		.filter_map(|(index, placed)| Some((index, (*placed)?)))
		.collect();
	let mut steps = Vec::<Vec<Cell>>::new();
	for step in 0..MAX_STEPS {
		let size = size * (step as f32).exp2();
		let mut cells = Step::default();
		// A shift rounds down, so it finds the parent on both sides of the axes.
		for (index, child) in steps.last().into_iter().flatten().enumerate() {
			cells
				.grow(child.column >> 1, child.row >> 1, &child.bounds)
				.children
				.push(index);
		}
		// A placement longer than a cell waits for longer cells, since no one cell here can tell when it's near.
		long.retain(|(index, bounds)| {
			let extent = bounds.max() - bounds.min();
			let fits = extent.x() <= size && extent.z() <= size;
			if fits {
				let center = bounds.center();
				let square = |coordinate: f32| (f64::from(coordinate) / f64::from(size)).floor() as i32;
				cells
					.grow(square(center.x()), square(center.z()), bounds)
					.placements
					.push(*index);
			}
			!fits
		});
		steps.push(cells.0.into_values().collect());
		if steps[step as usize].len() + long.len() <= LAST_STEP_REMAINDER {
			break;
		}
	}
	let mut long = long.into_iter().map(|(index, _)| index).peekable();
	let kept = (0..boxes.len())
		.filter(|index| long.next_if_eq(index).is_some() || boxes[*index].is_none())
		.collect();
	(kept, steps)
}

/// Cuts the level `level` as `settings` ask: stores a level for each cell and returns the entities `level` itself
/// holds, which are the ones it keeps and a segment for each cell of the last step.
///
/// `boxes` has the box of each placement and `None` for every other entity, and `entity` returns the entity at a
/// position, which it's asked for once. So an importer makes the entities of a cell when the cell is stored, instead
/// of holding those of the whole level.
pub(super) async fn cut(
	context: &BakeContext<'_>,
	level: ResourceId<'_>,
	settings: CellSettings,
	boxes: &[Option<AABB<ModelSpace>>],
	mut entity: impl FnMut(usize) -> EntitySource,
) -> Result<Vec<EntitySource>, LoadErrors> {
	let (kept, steps) = sort_into_cells(boxes, settings.size);
	log::info!(
		"Level '{}' keeps {} entities and is cut into {:?} cells, from the smallest to the largest.",
		level.as_ref(),
		kept.len(),
		steps.iter().map(Vec::len).collect::<Vec<_>>()
	);
	// The segments of the step before, which the cells of this one hold.
	let mut segments = Vec::<Option<EntitySource>>::new();
	// Cells are stored in groups, each with one write of the store's index, since a large level has thousands.
	let mut group = Vec::new();
	for (step, cells) in steps.iter().enumerate() {
		let step = step as u32;
		for cell in cells {
			let id = cell_id(level.as_ref(), CELLS_FRAGMENT_PREFIX, step, cell.column, cell.row);
			let placements = cell.placements.iter().map(|&index| entity(index));
			let children = cell
				.children
				.iter()
				.map(|&index| segments[index].take().expect("a cell has one parent"));
			let entities: Vec<_> = placements.chain(children).collect();
			let LaidOut { level, payload, .. } = lay_out(&entities, None).map_err(|cause| {
				context.error(format_args!("Cell '{id}' couldn't be laid out as a level. {cause}"));
				LoadErrors::FailedToProcess
			})?;
			group.push((ProcessedAsset::new(ResourceId::new(&id), level), payload));
			if group.len() == STORE_GROUP_RESOURCES {
				context.store_group(std::mem::take(&mut group)).await?;
			}
		}
		let settings = settings.at_step(step);
		segments = cells
			.iter()
			.map(|cell| Some(segment(level.as_ref(), settings, step, cell)))
			.collect();
	}
	context.store_group(group).await?;
	Ok(kept.into_iter().map(entity).chain(segments.into_iter().flatten()).collect())
}

/// Returns the entity that draws the proxy of `cell`, one of `step`, from afar and spawns its level up close.
fn segment(level: &str, settings: CellSettings, step: u32, cell: &Cell) -> EntitySource {
	let corner = |corner: [f32; 3]| Value::Sequence(corner.map(|value| Value::Float(f64::from(value))).into());
	let reference = |prefix| {
		let id = cell_id(level, prefix, step, cell.column, cell.row);
		(RESOURCE_REFERENCE.to_string(), Value::String(id))
	};
	let segment = Object::new(vec![
		(
			"proxy".into(),
			Value::Object(Object::new(vec![reference(PROXIES_FRAGMENT_PREFIX)])),
		),
		(
			"level".into(),
			Value::Object(Object::new(vec![
				reference(CELLS_FRAGMENT_PREFIX),
				("on_request".into(), Value::Bool(true)),
			])),
		),
		(
			"bounds".into(),
			Value::Sequence(vec![
				corner(cell.bounds.min().to_array()),
				corner(cell.bounds.max().to_array()),
			]),
		),
		("distance".into(), Value::Float(f64::from(settings.distance))),
	]);
	EntitySource::with_components(Object::new(vec![("segment".into(), Value::Object(segment))]))
}

/// Returns the ID of the resource `prefix` names of the cell of `step` at `column` and `row` of the level `level`.
fn cell_id(level: &str, prefix: &str, step: u32, column: i32, row: i32) -> String {
	format!("{level}#{prefix}{step}/{column}/{row}")
}

/// Returns the box of each of `entities` that is a placement a cell can hold, after baking the meshes they place.
pub(super) async fn placed_boxes(context: &BakeContext<'_>, entities: &[EntitySource]) -> Vec<Option<AABB<ModelSpace>>> {
	let placements: Vec<_> = entities
		.iter()
		.map(|entity| static_placement(entity).filter(|_| !entity.has_parent()))
		.collect();
	let mut meshes: Vec<String> = placements.iter().flatten().map(|(mesh, _)| mesh.to_string()).collect();
	meshes.sort_unstable();
	meshes.dedup();
	let bounds = static_mesh_bounds(context, &meshes).await;
	placements
		.into_iter()
		.map(|placed| {
			let (mesh, placement) = placed?;
			let mesh = meshes
				.binary_search_by(|id| id.as_str().cmp(mesh))
				.expect("every placed mesh is listed");
			Some(placement.bounds(&bounds[mesh]?))
		})
		.collect()
}

/// Bakes each of `meshes` and returns its bounds, or `None` for one that doesn't bake, has no primitives, or moves:
/// one that's skinned or animated by a node.
async fn static_mesh_bounds(context: &BakeContext<'_>, meshes: &[String]) -> Vec<Option<AABB<ModelSpace>>> {
	let bounds = meshes.iter().map(|id| async move {
		let mesh = context.bake_dependency::<MeshModel>(id).await.ok()?;
		let mesh = context.model(&mesh).await.ok()?;
		let moves = |primitive: &crate::resources::geometry::mesh::Primitive| {
			primitive.skin.is_some() || primitive.transform_node.is_some()
		};
		if mesh.primitives.iter().any(moves) {
			return None;
		}
		mesh.primitives
			.iter()
			.map(|primitive| primitive.bounding_box)
			.reduce(|bounds, next| bounds.union(&next))
	});
	utils::r#async::stream::iter(bounds)
		.buffered(MESH_CONCURRENCY)
		.collect()
		.await
}

/// Returns the ID of the proxy whose bake stores the resource `id`, when `id` names a texture, the material, or a
/// shader of a proxy's baked surface.
pub(super) fn surface_producer(id: ResourceId<'_>) -> Option<String> {
	let fragment = id.get_fragment()?;
	let cell = fragment.as_ref().strip_prefix(PROXIES_FRAGMENT_PREFIX)?;
	// A proxy's own ID ends with its row; what its surface stores carries a name after it.
	let end = cell.match_indices('/').nth(2)?.0;
	let [step, column, row] = parse_cell(&cell[..end])?;
	Some(cell_id(
		id.get_base().as_ref(),
		PROXIES_FRAGMENT_PREFIX,
		step as u32,
		column,
		row,
	))
}

/// Returns whether `fragment` names a resource of a cell, which [`bake_cell_resource`] bakes.
pub(super) fn is_cell_fragment(fragment: &str) -> bool {
	fragment.starts_with(CELLS_FRAGMENT_PREFIX) || fragment.starts_with(PROXIES_FRAGMENT_PREFIX)
}

/// Bakes the one resource of a cell that `id` names: the cell's level, which the bake of the whole level stores, or the
/// cell's proxy.
pub(super) async fn bake_cell_resource(context: BakeContext<'_>, id: ResourceId<'_>) -> Result<(), LoadErrors> {
	let base = id.get_base();
	let level = ResourceId::new(base.as_ref());
	let unknown = || {
		context.error(format_args!(
			"Cell resource '{}' doesn't exist. The most likely cause is a column or row without placements, or a level whose settings have no `cells`. Request the IDs that the segments of '{}' name; see {}.",
			id.as_ref(),
			level.as_ref(),
			crate::online_docs_url("reference/assets/levels#cell-resources")
		));
		LoadErrors::AssetCouldNotBeLoaded
	};
	let fragment = id.get_fragment().ok_or_else(unknown)?;
	let (prefix, [step, column, row]) = [CELLS_FRAGMENT_PREFIX, PROXIES_FRAGMENT_PREFIX]
		.into_iter()
		.find_map(|prefix| Some((prefix, parse_cell(fragment.as_ref().strip_prefix(prefix)?)?)))
		.ok_or_else(unknown)?;
	let cell = |step: i32, column, row| cell_id(level.as_ref(), CELLS_FRAGMENT_PREFIX, step as u32, column, row);
	if prefix == PROXIES_FRAGMENT_PREFIX {
		let settings = cell_settings(&context, level).await?.ok_or_else(unknown)?;
		return bake_proxy(context, id, &cell(step, column, row), settings.at_step(step as u32)).await;
	}
	// Baking the level stores every cell, so this bake only answers with what that one stored. Each cell is named by
	// the level of its parent, and one of the last step by the level itself, which tells a cell it stored from one an
	// earlier cut left behind.
	let baked = context.bake_dependency::<Level>(level.as_ref()).await?;
	let baked = context.model(&baked).await?;
	let names = |level: &Level, id: &str| level.on_request.iter().any(|link| link.id().as_str() == id);
	let (mut named, mut column, mut row) = (id.as_ref().to_string(), column, row);
	for step in step + 1..=MAX_STEPS as i32 {
		if names(&baked, &named) {
			return context.reusable_resource(id).await.map(drop).ok_or_else(unknown);
		}
		(column, row) = (column >> 1, row >> 1);
		let parent = cell(step, column, row);
		let holder = context.request::<Level>(&parent).await.map_err(|_| unknown())?;
		if !names(holder.resource(), &named) {
			break;
		}
		named = parent;
	}
	Err(unknown())
}

/// Reads the step, column, and row of `<step>/<column>/<row>`, or `None` for anything [`cell_id`] doesn't write, so
/// that each cell has one ID.
fn parse_cell(cell: &str) -> Option<[i32; 3]> {
	let mut numbers = cell
		.split('/')
		.map(|number| number.parse::<i32>().ok().filter(|read| read.to_string() == number));
	let read = [numbers.next()??, numbers.next()??, numbers.next()??];
	(numbers.next().is_none() && (0..MAX_STEPS as i32).contains(&read[0])).then_some(read)
}

/// The `PlacedMesh` struct is one mesh a cell places, with where it's placed.
struct PlacedMesh {
	id: String,
	placements: Vec<Placement>,
	/// How long the diagonal of each placement's box is.
	diagonals: Vec<f32>,
}

/// Bakes the proxy `id` of the placements in the level `cell`.
async fn bake_proxy(
	context: BakeContext<'_>,
	id: ResourceId<'_>,
	cell: &str,
	settings: CellSettings,
) -> Result<(), LoadErrors> {
	let fail = |cause: &str| {
		context.error(format_args!(
			"Proxy '{}' couldn't be baked. The most likely cause is {cause}; see {}.",
			id.as_ref(),
			crate::online_docs_url("reference/assets/levels#proxies")
		));
		LoadErrors::FailedToProcess
	};
	let mut meshes = placed_meshes(&context, cell).await?;
	let ids: Vec<String> = meshes.iter().map(|mesh| mesh.id.clone()).collect();
	let mesh_bounds = static_mesh_bounds(&context, &ids).await;

	let mut bounds: Option<AABB<ModelSpace>> = None;
	for (mesh, mesh_bounds) in meshes.iter_mut().zip(&mesh_bounds) {
		let Some(mesh_bounds) = mesh_bounds else {
			context.warn(format_args!(
				"Proxy '{}' leaves out mesh '{}'. The most likely cause is that the mesh doesn't bake. Fix the errors its own bake reports.",
				id.as_ref(),
				mesh.id
			));
			continue;
		};
		for placement in &mesh.placements {
			let placed = placement.bounds(mesh_bounds);
			mesh.diagonals.push(diagonal(&placed));
			bounds = Some(bounds.map_or(placed, |bounds| bounds.union(&placed)));
		}
	}
	let bounds =
		bounds.ok_or_else(|| fail("that none of the meshes its cell places bake. Fix the errors their bakes report"))?;
	meshes.retain(|mesh| !mesh.diagonals.is_empty());

	// Raise the error until the proxy fits its budget, and fall back to the smallest one when none does.
	let limit = diagonal(&bounds);
	let mut error = settings.error;
	let baked = settings.surface == ProxySurfaceSource::Baked;
	let mut best: Option<(f32, usize, ProxyGeometry, Vec<String>)> = None;
	loop {
		let (mut geometry, materials) = merge(&context, &meshes, error, baked)
			.await
			.map_err(|cause| fail(&cause))?;
		geometry.simplify(error * REDUCTION_SHARE);
		if geometry.triangle_count() > settings.triangles as usize {
			geometry.join(error * REDUCTION_SHARE);
		}
		let triangles = geometry.triangle_count();
		log::debug!("Proxy '{}' has {triangles} triangles at an error of {error} m.", id.as_ref());
		if best.as_ref().is_none_or(|(_, fewest, ..)| triangles < *fewest) {
			best = Some((error, triangles, geometry, materials));
		}
		if triangles <= settings.triangles as usize || error * ERROR_STEP > limit {
			break;
		}
		error *= ERROR_STEP;
	}
	let (error, triangles, mut geometry, materials) = best.expect("the first try leaves a result");
	if error != settings.error || triangles > settings.triangles as usize {
		context.warn(format_args!(
			"Proxy '{}' has {triangles} triangles and lies up to {error} m from what it stands for. The most likely cause is that its cell holds more detail than {} triangles show at `cells.proxy.error = {}`. Raise `cells.proxy.triangles`, or lower `cells.size`; see {}.",
			id.as_ref(),
			settings.triangles,
			settings.error,
			crate::online_docs_url(DOCS_PATH)
		));
	}
	let mesh_settings = MeshSettings {
		precision: settings.precision,
		..MeshSettings::default()
	};
	let materials = if baked {
		// Texels as wide as the error show as much as the proxy's shape does from where it swaps.
		let area = geometry.area();
		let side = ((area.sqrt() / error).ceil() as u32)
			.next_power_of_two()
			.clamp(*SURFACE_SIDES.start(), settings.resolution);
		if geometry.unwrap(side) {
			log::debug!(
				"Proxy '{}' has more charts than {side} × {side} texels keep apart.",
				id.as_ref()
			);
		}
		let covered = geometry.uv_area();
		let surface = geometry
			.surface()
			.filter(|_| covered > 0.0)
			.ok_or_else(|| fail("that its cell places no triangles with area. Remove the empty meshes from the cell"))?;
		let sampling = ProxySampling {
			side,
			width: (area / covered).sqrt() / side as f32,
			reach: error * SURFACE_REACH,
		};
		// Rays read every placement, the ones too small for the proxy's shape too, so their color still shows.
		let sources = meshes
			.into_iter()
			.map(|mesh| ProxySource {
				mesh: mesh.id,
				placements: mesh.placements,
			})
			.collect();
		vec![bake_surface(context, id, surface, sources, sampling).await?]
	} else {
		// A stored mesh names its variants by ID. Finishing the proxy reads their alpha modes, so each is read here,
		// which also makes it an input of the proxy.
		context
			.bake_dependencies::<VariantModel>(&materials, MESH_CONCURRENCY)
			.await?
	};
	let session = geometry.into_session(mesh_settings).map_err(|cause| {
		fail(&format!(
			"geometry the mesh processor rejects: {cause}. Lower `cells.proxy.triangles`"
		))
	})?;
	commit_mesh(context, id, session, &materials).await
}

/// Returns the meshes the level `cell` places, in the order it first places them, without their diagonals.
///
/// The proxy of each segment it holds counts as a mesh placed where it was made, which is how a proxy is made from those
/// of smaller cells instead of from everything they hold.
async fn placed_meshes(context: &BakeContext<'_>, cell: &str) -> Result<Vec<PlacedMesh>, LoadErrors> {
	context.bake_dependency::<Level>(cell).await?;
	let mut level = context.request::<Level>(cell).await?;
	let payload = level
		.load(ReadTargetsMut::backing_storage())
		.await
		.map_err(|_| LoadErrors::FailedToProcess)?;
	let payload = payload.buffer().ok_or(LoadErrors::FailedToProcess)?;
	let entities = stored_components(level.resource(), payload).ok_or(LoadErrors::FailedToProcess)?;

	let mut meshes = Vec::<PlacedMesh>::new();
	let mut indices = HashMap::<&str, usize>::new();
	let shown = |entity| static_placement(entity).or_else(|| Some((segment_proxy(entity)?, Placement::IDENTITY)));
	for (mesh, placement) in entities.iter().filter_map(shown) {
		let index = *indices.entry(mesh).or_insert_with(|| {
			meshes.push(PlacedMesh {
				id: mesh.to_string(),
				placements: Vec::new(),
				diagonals: Vec::new(),
			});
			meshes.len() - 1
		});
		meshes[index].placements.push(placement);
	}
	Ok(meshes)
}

/// Merges the placements of `meshes`, each at the coarsest detail level its share of `error` allows, and returns the
/// geometry with the ID of the material variant of each of its slots.
///
/// Meshes load one at a time, so only the merged geometry stays in memory.
///
/// With `one_surface`, the placements merge into one primitive whatever they draw with, for a proxy that bakes a
/// surface of its own.
async fn merge(
	context: &BakeContext<'_>,
	meshes: &[PlacedMesh],
	error: f32,
	one_surface: bool,
) -> Result<(ProxyGeometry, Vec<String>), String> {
	let longest = meshes.iter().flat_map(|mesh| &mesh.diagonals).copied().fold(0.0, f32::max);
	let mut geometry = if one_surface {
		ProxyGeometry::one_surface()
	} else {
		ProxyGeometry::default()
	};
	let mut materials = Vec::<String>::new();
	let mut levels = Vec::<Option<BakedPrimitive>>::new();
	for placed in meshes {
		// Reducing the geometry would fold a smaller placement into a point. A larger one can still be part of something
		// that shows, such as a plank of a bridge. The longest always stays, so a cell of small things still has a proxy.
		let shown = || {
			let placements = placed.placements.iter().zip(&placed.diagonals);
			placements
				.filter(|&(_, &diagonal)| diagonal > error * REDUCTION_SHARE || diagonal == longest)
				.map(|(placement, _)| placement)
		};
		if shown().next().is_none() {
			continue;
		}
		let unreadable = |_| format!("that mesh '{}' can't be read back. Bake it again", placed.id);
		let mut mesh = context.request::<Mesh>(&placed.id).await.map_err(unreadable)?;
		let payload = mesh
			.load(ReadTargetsMut::backing_storage())
			.await
			.map_err(|_| unreadable(LoadErrors::FailedToProcess))?;
		let payload = payload.buffer().ok_or_else(|| unreadable(LoadErrors::FailedToProcess))?;
		let mesh = mesh.resource();
		for primitive in &mesh.primitives {
			let material = mesh.material(primitive);
			// A cell draws with few distinct materials, so a search beats hashing every ID.
			let slot = materials
				.iter()
				.position(|known| known == material.id().as_ref())
				.unwrap_or_else(|| {
					materials.push(material.id().to_string());
					materials.len() - 1
				});
			levels.clear();
			levels.resize_with(primitive.lods.len(), || None);
			for placement in shown() {
				let Some(level) = level_within(primitive, error * DETAIL_LEVEL_SHARE / placement.largest_scale()) else {
					continue;
				};
				let source = match &mut levels[level as usize] {
					Some(source) => source,
					unread => unread.insert(BakedPrimitive::read(mesh, primitive, payload, level)?),
				};
				geometry.place(slot, source, placement);
			}
		}
	}
	Ok((geometry, materials))
}

/// Returns the length of the diagonal of `bounds`.
fn diagonal(bounds: &AABB<ModelSpace>) -> f32 {
	(bounds.max() - bounds.min())
		.to_array()
		.iter()
		.map(|extent| extent * extent)
		.sum::<f32>()
		.sqrt()
}

#[cfg(test)]
mod tests;
