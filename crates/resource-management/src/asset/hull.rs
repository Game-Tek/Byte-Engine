//! How a model names its hull sets, shared by every container format that bakes them.
//!
//! A handler finds its file's hull nodes with [`hull_node_set`], leaves them out of the mesh it bakes, and hands
//! them to [`bake_hull_set`] with two readers of positions. The naming rules, the choice between authored and
//! generated sets, and the errors live here so the formats can't drift apart.

use math::Point;

use super::{BEADType, ResourceId, handler};
pub(crate) use crate::resources::geometry::hull::HULL_FRAGMENT_PREFIX;
use crate::resources::{ModelSpace, geometry::hull::Hull};

/// The node name prefix that makes a node a piece of a hull set, as `hull.<set>` or `hull.<set>.<suffix>`.
const HULL_NODE_PREFIX: &str = "hull.";

/// The reference page that specifies hull sets.
pub(crate) const HULLS_DOCS_PATH: &str = "reference/assets/hulls";

/// Returns whether `name` can name a hull set: one or more letters, digits, `_`, or `-`.
pub(crate) fn is_hull_set_name(name: &str) -> bool {
	!name.is_empty()
		&& name
			.chars()
			.all(|character| character.is_alphanumeric() || character == '_' || character == '-')
}

/// Returns the set a node named `name` is a piece of, or `None` when the name doesn't make it a hull node.
///
/// The set is returned as written, so check it with [`is_hull_set_name`] before using it.
pub(crate) fn hull_node_set(name: &str) -> Option<&str> {
	let rest = name.strip_prefix(HULL_NODE_PREFIX)?;
	// Anything after the set only keeps node names apart.
	Some(rest.split_once('.').map_or(rest, |(set, _)| set))
}

/// The `GeneratedHull` enum names a way to derive a hull set from a model's mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GeneratedHull {
	/// One piece: the convex hull of every position of the mesh.
	Convex,
}

/// Reads the sets a model's `hulls` sidecar object asks the bake to generate, in the object's order. A `null` one is left
/// out, which drops an inherited set.
pub(crate) fn generated_hulls(spec: Option<&BEADType>) -> Result<Vec<(&str, GeneratedHull)>, String> {
	let Some(hulls) = spec.and_then(|spec| spec.get("hulls")) else {
		return Ok(Vec::new());
	};
	let Some(hulls) = hulls.as_object() else {
		return Err("`hulls` must be an object from set name to `convex`".to_string());
	};
	hulls
		.iter()
		.filter(|(_, method)| !method.is_null())
		.map(|(set, method)| {
			if !is_hull_set_name(set) {
				return Err(format!(
					"`hulls` names the set '{set}', but a set name is letters, digits, `_`, and `-`"
				));
			}
			match method.as_str() {
				Some("convex") => Ok((set.as_str(), GeneratedHull::Convex)),
				_ => Err(format!("`hulls.{set}` is {method}, but only `convex` is supported")),
			}
		})
		.collect()
}

/// The `HullSource` enum says where a requested hull set's pieces come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HullSource {
	/// The model's hull nodes of that set.
	Authored,
	/// The model's mesh, by this method.
	Generated(GeneratedHull),
}

/// Decides where the set `set` comes from, given the sets the model's nodes author and the ones its sidecar
/// generates.
///
/// The error is the statement and likely cause of a failed bake, without the suggestion or the model's name.
pub(crate) fn select_hull_source(
	set: &str,
	authored: &[&str],
	generated: &[(&str, GeneratedHull)],
) -> Result<HullSource, String> {
	let is_authored = authored.contains(&set);
	let method = generated.iter().find(|(name, _)| *name == set).map(|(_, method)| *method);
	match (is_authored, method) {
		(true, Some(_)) => Err(format!(
			"the set '{set}' is both authored and generated. The most likely cause is a `hulls.{set}` sidecar key left over after hull nodes named `hull.{set}` were added. Remove one of them."
		)),
		(true, None) => Ok(HullSource::Authored),
		(false, Some(method)) => Ok(HullSource::Generated(method)),
		(false, None) => {
			// Each set once, in the order the model gives them, so the message reads like the file.
			let mut known: Vec<&str> = Vec::new();
			for name in authored.iter().copied().chain(generated.iter().map(|(name, _)| *name)) {
				if !known.contains(&name) {
					known.push(name);
				}
			}
			let known = if known.is_empty() {
				"none".to_string()
			} else {
				known.join(", ")
			};
			Err(format!(
				"the model has no hull set '{set}' (its sets: {known}). The most likely cause is a misspelled set name, or hull nodes that aren't named `hull.{set}`. Name a set the model has, name its hull nodes `hull.{set}`, or add `hulls.{set} = convex` to its sidecar."
			))
		}
	}
}

/// Logs why the hull set `url` names can't bake and returns the error the bake fails with.
///
/// `problem` is the statement, likely cause, and suggestion; the link to the hull reference is added here.
pub(crate) fn hull_bake_error(
	context: &handler::BakeContext<'_>,
	url: ResourceId<'_>,
	problem: impl std::fmt::Display,
) -> handler::LoadErrors {
	context.error(format_args!(
		"Failed to bake the hull '{}': {problem} See {}.",
		url.as_ref(),
		crate::online_docs_url(HULLS_DOCS_PATH)
	));
	handler::LoadErrors::FailedToProcess
}

/// The `HullNode` struct describes one hull node of a container to [`bake_hull_set`], without its geometry.
pub(crate) struct HullNode<'a> {
	/// The node's whole name, for messages.
	pub(crate) name: &'a str,
	/// The set the name selects, as [`hull_node_set`] returns it.
	pub(crate) set: &'a str,
	/// Whether the node's geometry is skinned, which a hull can't be.
	pub(crate) skinned: bool,
}

/// Bakes the hull set `set` of a container and stores it under `url`.
///
/// `nodes` lists the container's hull nodes in file order. `node_positions` appends the positions of the hull node
/// at an index of `nodes`, in the model's space, and appends nothing for a node without geometry. `mesh_positions`
/// appends every position the model draws, for a set the sidecar `spec` generates. The format's handler supplies
/// both readers; which pieces exist and why a set can't bake is decided here, the same way for every format.
pub(crate) async fn bake_hull_set<E: std::fmt::Display>(
	context: handler::BakeContext<'_>,
	url: ResourceId<'_>,
	spec: Option<&BEADType>,
	set: &str,
	nodes: &[HullNode<'_>],
	mut node_positions: impl FnMut(usize, &mut Vec<Point<ModelSpace>>) -> Result<(), E>,
	mesh_positions: impl FnOnce(&mut Vec<Point<ModelSpace>>) -> Result<(), E>,
) -> Result<(), handler::LoadErrors> {
	for node in nodes {
		if !is_hull_set_name(node.set) {
			return Err(hull_bake_error(
				&context,
				url,
				format_args!(
					"the node '{}' names the set '{}', which isn't a set name. The most likely cause is a node meant to draw whose name happens to start with `hull.`. Rename the node, or name its set with letters, digits, `_`, and `-` only.",
					node.name, node.set
				),
			));
		}
	}
	let generated = generated_hulls(spec).map_err(|error| {
		hull_bake_error(
			&context,
			url,
			format_args!("{error}. The most likely cause is a mistyped `hulls` object in the model's sidecar. Write each set as `hulls.<set> = convex`."),
		)
	})?;
	let authored: Vec<&str> = nodes.iter().map(|node| node.set).collect();
	let source = select_hull_source(set, &authored, &generated).map_err(|error| hull_bake_error(&context, url, error))?;
	let unreadable = |error: E| {
		hull_bake_error(
			&context,
			url,
			format_args!(
				"its geometry can't be read: {error}. The most likely cause is a damaged or truncated model file. Export the model again."
			),
		)
	};

	let mut hull = Hull::default();
	let mut positions = Vec::new();
	match source {
		HullSource::Authored => {
			for (index, node) in nodes.iter().enumerate().filter(|(_, node)| node.set == set) {
				if node.skinned {
					return Err(hull_bake_error(
						&context,
						url,
						format_args!(
							"the hull node '{}' is skinned. The most likely cause is a hull parented to an armature with a deform modifier. Remove the skin from the node; a hull doesn't deform.",
							node.name
						),
					));
				}
				positions.clear();
				node_positions(index, &mut positions).map_err(unreadable)?;
				// A node without geometry only groups other nodes.
				if positions.is_empty() {
					continue;
				}
				hull.push_piece(&positions).map_err(|error| {
					hull_bake_error(
						&context,
						url,
						format_args!("the hull node '{}' can't be a piece: {error}.", node.name),
					)
				})?;
			}
		}
		HullSource::Generated(GeneratedHull::Convex) => {
			mesh_positions(&mut positions).map_err(unreadable)?;
			if positions.is_empty() {
				return Err(hull_bake_error(
					&context,
					url,
					format_args!(
						"`hulls.{set} = convex` has no mesh to read. The most likely cause is a model that holds only hull nodes or animation. Author the set as hull nodes named `hull.{set}` instead."
					),
				));
			}
			hull.push_piece(&positions)
				.map_err(|error| hull_bake_error(&context, url, format_args!("the model's mesh can't be a piece: {error}.")))?;
		}
	}
	context.store(crate::ProcessedAsset::new(url, hull), &[]).await.map(drop)
}

#[cfg(test)]
mod tests {
	use serde_json::json;

	use super::*;

	#[test]
	fn node_names_select_their_set() {
		assert_eq!(hull_node_set("hull.collision"), Some("collision"));
		assert_eq!(hull_node_set("hull.collision.001"), Some("collision"));
		assert_eq!(hull_node_set("hull.a.b.c"), Some("a"));
		assert_eq!(hull_node_set("Hull.collision"), None);
		assert_eq!(hull_node_set("hull"), None);
		assert_eq!(hull_node_set("ship_hull.collision"), None);
		// Returned as written, for the caller to reject.
		assert_eq!(hull_node_set("hull."), Some(""));
		assert!(!is_hull_set_name(""));
		assert!(!is_hull_set_name("two words"));
		assert!(is_hull_set_name("cover_2-b"));
	}

	#[test]
	fn sidecar_lists_generated_sets() {
		let spec = json!({ "hulls": { "cover": "convex" } });

		assert_eq!(generated_hulls(Some(&spec)), Ok(vec![("cover", GeneratedHull::Convex)]));
		assert_eq!(generated_hulls(None), Ok(Vec::new()));
		assert_eq!(generated_hulls(Some(&json!({ "hulls": { "cover": null } }))), Ok(Vec::new()));
		assert!(generated_hulls(Some(&json!({ "hulls": { "cover": "concave" } }))).is_err());
		assert!(generated_hulls(Some(&json!({ "hulls": { "a b": "convex" } }))).is_err());
		assert!(generated_hulls(Some(&json!({ "hulls": "convex" }))).is_err());
	}

	#[test]
	fn a_set_has_exactly_one_source() {
		let generated = [("cover", GeneratedHull::Convex), ("collision", GeneratedHull::Convex)];

		assert_eq!(select_hull_source("sound", &["sound"], &generated), Ok(HullSource::Authored));
		assert_eq!(
			select_hull_source("cover", &["sound"], &generated),
			Ok(HullSource::Generated(GeneratedHull::Convex))
		);
		assert!(select_hull_source("collision", &["collision"], &generated).is_err());
		let missing = select_hull_source("nav", &["sound", "sound"], &generated).unwrap_err();
		assert!(missing.contains("sound, cover, collision"), "{missing}");
	}
}
