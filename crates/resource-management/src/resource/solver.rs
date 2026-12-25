use crate::{
	Link, Model, Reference, Resource, ResourceId, SerializableResource,
	asset::Provenance,
	r#async::BoxedFuture,
	resource::{
		resource_handler::MultiResourceReader,
		storage_backend::{Query, QueryError, QueryPage, ReadStorageBackend},
	},
};

/// Maximum nesting depth allowed when recursively resolving [`Link`] dependencies.
pub(crate) const MAX_SOLVE_DEPTH: usize = 64;

/// The `SolveScope` struct tracks the active chain of resource IDs being solved so cyclic [`Link`] graphs and
/// excessive dependency chains fail cleanly instead of recursing forever.
#[doc(hidden)]
pub struct SolveScope<'a> {
	root: &'a dyn ReadStorageBackend,
	id: &'a str,
	depth: usize,
	parent: Option<&'a SolveScope<'a>>,
}

impl<'a> SolveScope<'a> {
	fn contains(&self, id: &str) -> bool {
		if self.id == id {
			return true;
		}
		self.parent.is_some_and(|parent| parent.contains(id))
	}
}

/// The `ScopedReadStorageBackend` struct forwards storage reads to the underlying backend while exposing the active
/// [`SolveScope`] to nested [`Link::solve`] calls.
struct ScopedReadStorageBackend<'a> {
	scope: SolveScope<'a>,
}

impl ReadStorageBackend for ScopedReadStorageBackend<'_> {
	fn list(&self) -> BoxedFuture<'_, Result<Vec<SerializableResource>, String>> {
		self.scope.root.list()
	}

	fn read<'a>(&'a self, id: ResourceId<'a>) -> BoxedFuture<'a, Option<(SerializableResource, MultiResourceReader)>> {
		self.scope.root.read(id)
	}

	fn read_metadata<'a>(&'a self, id: ResourceId<'a>) -> BoxedFuture<'a, Option<SerializableResource>> {
		self.scope.root.read_metadata(id)
	}

	fn query(
		&self,
		query: Query,
	) -> BoxedFuture<'_, Result<QueryPage<(SerializableResource, MultiResourceReader)>, QueryError>> {
		self.scope.root.query(query)
	}

	fn query_metadata(&self, query: Query) -> BoxedFuture<'_, Result<QueryPage<SerializableResource>, QueryError>> {
		self.scope.root.query_metadata(query)
	}

	fn read_provenance(&self, id: ResourceId<'_>) -> Result<Option<Provenance>, String> {
		self.scope.root.read_provenance(id)
	}

	#[cfg(debug_assertions)]
	fn read_trace<'a>(&'a self, id: ResourceId<'a>) -> BoxedFuture<'a, Result<Vec<crate::ResourceTraceItem>, String>> {
		self.scope.root.read_trace(id)
	}

	#[cfg(test)]
	fn as_memory(&self) -> Option<&crate::resource::MemoryStorageBackend> {
		self.scope.root.as_memory()
	}

	fn solve_scope(&self) -> Option<&SolveScope<'_>> {
		Some(&self.scope)
	}
}

/// Solves a root resource record with cycle and depth tracking seeded by `stored.id()`.
pub(crate) async fn solve_root<M: StoredModel>(
	stored: SerializableResource,
	reader: MultiResourceReader,
	storage_backend: &dyn ReadStorageBackend,
) -> Result<Reference<M::Resource>, SolveError> {
	let id = stored.id().to_owned();
	let (root, parent, depth) = match storage_backend.solve_scope() {
		Some(scope) => {
			if scope.contains(&id) {
				return Err(SolveError::CyclicDependency { id });
			}
			if scope.depth >= MAX_SOLVE_DEPTH {
				return Err(SolveError::DepthLimitExceeded {
					id,
					limit: MAX_SOLVE_DEPTH,
				});
			}
			(scope.root, Some(scope), scope.depth + 1)
		}
		None => (storage_backend, None, 0),
	};
	let scoped = ScopedReadStorageBackend {
		scope: SolveScope {
			root,
			id: &id,
			depth,
			parent,
		},
	};
	M::solve_stored(stored, reader, &scoped).await
}

/// The `Solver` trait provides the dependency-aware conversion from stored models to typed runtime resources.
///
/// [`ResourceManager`](crate::ResourceManager) starts resolution for the requested
/// resource. Nested models await [`Solver::solve`] to resolve their dependencies.
pub trait Solver<'de, T> {
	fn solve(self, storage_backend: &'de dyn ReadStorageBackend) -> BoxedFuture<'de, Result<T, SolveError>>
	where
		Self: 'de;
}

/// The `StoredModel` trait builds a runtime reference from a resource record that storage already returned.
///
/// Implement it for each stored model instead of [`Solver`]: a [`Link`] solves through it after reading its
/// record, and [`ResourceManager::request`](crate::ResourceManager::request) passes in the record it already read, so
/// a requested resource is read from storage once.
pub trait StoredModel: Model + Sized {
	/// The runtime resource this model resolves to.
	type Resource: Resource<Model = Self>;

	/// Deserializes `stored`, solves its dependencies, and keeps `reader` for the resource's binary data.
	fn solve_stored<'de>(
		stored: SerializableResource,
		reader: MultiResourceReader,
		storage_backend: &'de dyn ReadStorageBackend,
	) -> BoxedFuture<'de, Result<Reference<Self::Resource>, SolveError>>;
}

impl<'de, M: StoredModel> Solver<'de, Reference<M::Resource>> for Link<M> {
	fn solve(
		self,
		storage_backend: &'de dyn ReadStorageBackend,
	) -> BoxedFuture<'de, Result<Reference<M::Resource>, SolveError>>
	where
		Self: 'de,
	{
		crate::r#async::future(async move {
			let id = self.id();
			let (root, parent, depth) = match storage_backend.solve_scope() {
				Some(scope) => {
					if scope.contains(id.as_ref()) {
						return Err(SolveError::CyclicDependency { id: id.to_string() });
					}
					if scope.depth >= MAX_SOLVE_DEPTH {
						return Err(SolveError::DepthLimitExceeded {
							id: id.to_string(),
							limit: MAX_SOLVE_DEPTH,
						});
					}
					(scope.root, Some(scope), scope.depth + 1)
				}
				None => (storage_backend, None, 1),
			};

			let (stored, reader) = root
				.read(id)
				.await
				.ok_or_else(|| SolveError::UnreadableDependency { id: id.to_string() })?;

			let scoped = ScopedReadStorageBackend {
				scope: SolveScope {
					root,
					id: id.as_ref(),
					depth,
					parent,
				},
			};

			M::solve_stored(stored, reader, &scoped).await
		})
	}
}

/// The `SolveError` enum reports why a stored model could not become a typed runtime resource.
///
/// [`ResourceManager::request`](crate::ResourceManager::request) wraps it in
/// [`RequestError`](crate::RequestError) together with the requested ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SolveError {
	/// The stored record or one of its dependencies could not be deserialized.
	DeserializationFailed(String),
	/// A dependency named by the stored record could not be read from storage.
	///
	/// Storage backends report absence and read failures the same way, so this covers a dependency that was never
	/// baked as well as one whose record or payload is damaged.
	UnreadableDependency { id: String },
	/// A stored resource depends on itself directly or indirectly through a [`Link`] cycle.
	CyclicDependency { id: String },
	/// A chain of [`Link`] dependencies exceeded the maximum supported nesting depth.
	DepthLimitExceeded { id: String, limit: usize },
}

impl std::fmt::Display for SolveError {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			SolveError::DeserializationFailed(error) => write!(
				f,
				"Could not deserialize the stored resource: {error}. The most likely cause is that the resource was baked by an incompatible resource-management version."
			),
			SolveError::UnreadableDependency { id } => write!(
				f,
				"Dependency '{id}' could not be read from storage. The most likely cause is that the dependency was not baked, or its stored payload is missing or damaged."
			),
			SolveError::CyclicDependency { id } => write!(
				f,
				"Cyclic resource dependency detected at '{id}'. The most likely cause is a corrupt or self-referential resource store. Re-bake the resource and its dependencies."
			),
			SolveError::DepthLimitExceeded { id, limit } => write!(
				f,
				"Resource dependency resolution exceeded the maximum depth of {limit} at '{id}'. The most likely cause is an excessively deep or corrupt link chain. Flatten the dependency chain and re-bake."
			),
		}
	}
}

impl std::error::Error for SolveError {}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::{
		ProcessedAsset,
		resource::{MemoryStorageBackend, WriteStorageBackend as _},
	};

	#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
	struct ChainModel {
		next: Vec<Link<ChainModel>>,
	}

	struct ChainResource {
		depth: usize,
	}

	impl Resource for ChainResource {
		type Model = ChainModel;
	}

	impl Model for ChainModel {
		fn get_class() -> &'static str {
			"test_chain"
		}
	}

	impl StoredModel for ChainModel {
		type Resource = ChainResource;

		fn solve_stored<'de>(
			stored: SerializableResource,
			reader: MultiResourceReader,
			storage_backend: &'de dyn ReadStorageBackend,
		) -> BoxedFuture<'de, Result<Reference<ChainResource>, SolveError>> {
			crate::r#async::future(async move {
				let model: ChainModel = crate::from_slice(stored.resource())
					.map_err(|error| SolveError::DeserializationFailed(error.to_string()))?;
				let mut max_child_depth = 0;
				for link in model.next {
					let child = link.solve(storage_backend).await?;
					max_child_depth = max_child_depth.max(child.resource.depth + 1);
				}
				Ok(Reference::from_stored(
					stored,
					ChainResource { depth: max_child_depth },
					reader,
				))
			})
		}
	}

	async fn store_node(store: &MemoryStorageBackend, id: &str, next: &[&str]) {
		let model = ChainModel {
			next: next.iter().map(|target| Link::new(target.to_string())).collect(),
		};
		let asset = ProcessedAsset::new(ResourceId::new(id), model);
		store.store(asset, &[]).await.unwrap();
	}

	#[crate::r#async::test]
	async fn cyclic_links_fail_without_infinite_recursion() {
		let store = MemoryStorageBackend::new();
		store_node(&store, "self", &["self"]).await;
		store_node(&store, "a", &["b"]).await;
		store_node(&store, "b", &["a"]).await;

		let self_err = Link::<ChainModel>::new("self".to_string()).solve(&store).await.err();
		assert_eq!(self_err, Some(SolveError::CyclicDependency { id: "self".to_string() }));

		let mutual_err = Link::<ChainModel>::new("a".to_string()).solve(&store).await.err();
		assert_eq!(mutual_err, Some(SolveError::CyclicDependency { id: "a".to_string() }));
	}

	#[crate::r#async::test]
	async fn excessive_link_depth_fails_while_diamonds_succeed() {
		let store = MemoryStorageBackend::new();
		// Diamond DAG: root -> left, right -> leaf (not a cycle).
		store_node(&store, "leaf", &[]).await;
		store_node(&store, "left", &["leaf"]).await;
		store_node(&store, "right", &["leaf"]).await;
		store_node(&store, "root", &["left", "right"]).await;

		let diamond = Link::<ChainModel>::new("root".to_string()).solve(&store).await.unwrap();
		assert_eq!(diamond.resource.depth, 2);

		// Deep acyclic chain exceeding MAX_SOLVE_DEPTH.
		for index in 0..=(MAX_SOLVE_DEPTH + 2) {
			let id = format!("node_{index}");
			if index == MAX_SOLVE_DEPTH + 2 {
				store_node(&store, &id, &[]).await;
			} else {
				let next = format!("node_{}", index + 1);
				store_node(&store, &id, &[&next]).await;
			}
		}

		let deep_err = Link::<ChainModel>::new("node_0".to_string()).solve(&store).await.err();
		assert!(matches!(
			deep_err,
			Some(SolveError::DepthLimitExceeded { limit, .. }) if limit == MAX_SOLVE_DEPTH
		));
	}
}
