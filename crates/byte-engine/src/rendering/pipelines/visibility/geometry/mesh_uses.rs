//! Which meshes nothing uses anymore, so their geometry can be released.
//!
//! [`MeshUses`] only counts and decides; the visibility manager releases the meshes it returns. The rules are specified
//! under [mesh residency](/docs/reference/rendering/visibility#mesh-residency).

use std::collections::VecDeque;

use utils::hash::HashMap;

use crate::rendering::scene::renderable::mesh::MeshKey;

/// Frames a mesh stays resident after the last frame something used it.
pub(crate) const MESH_RELEASE_FRAMES: u64 = 120;

/// The `MeshUse` struct follows one mesh that something uses or used.
#[derive(Default)]
struct MeshUse {
	users: u32,
	/// The frame the mesh lost its last user in. It only means something while `users` is zero.
	unused_since: u64,
}

/// The `MeshUses` struct decides when a mesh's geometry can go, so a world that streams in and out holds only the meshes
/// it draws.
///
/// Count each user with [`Self::add`] and [`Self::remove`], then once a frame take the meshes to release from
/// [`Self::expired`]. A mesh that was never used is never returned, so preloaded meshes stay.
#[derive(Default)]
pub(crate) struct MeshUses {
	meshes: HashMap<MeshKey, MeshUse>,
	/// Every time a mesh lost its last user, oldest first. An entry is stale once the mesh is used again, or once its
	/// frame isn't the mesh's `unused_since` anymore.
	unused: VecDeque<(u64, MeshKey)>,
	/// The last frame [`Self::expired`] was asked about.
	frame: u64,
}

impl MeshUses {
	/// Counts one more user of `mesh`.
	pub(crate) fn add(&mut self, mesh: MeshKey) {
		self.meshes.entry(mesh).or_default().users += 1;
	}

	/// Counts one user of `mesh` less. Call it once for each [`Self::add`].
	pub(crate) fn remove(&mut self, mesh: MeshKey) {
		let used = self.meshes.get_mut(&mesh).expect("A removed user must have been added.");
		used.users = used.users.checked_sub(1).expect("A mesh can't lose more users than it had.");
		if used.users == 0 {
			self.wait(mesh);
		}
	}

	/// Returns a mesh that nothing used for [`MESH_RELEASE_FRAMES`] frames before `frame` and forgets it, or `None` when
	/// no more are left. Release it, or give it back with [`Self::wait`] when it can't be released yet.
	pub(crate) fn expired(&mut self, frame: u64) -> Option<MeshKey> {
		self.frame = frame;
		while let Some((since, mesh)) = self.unused.pop_front_if(|(since, _)| *since + MESH_RELEASE_FRAMES < frame) {
			if self
				.meshes
				.get(&mesh)
				.is_some_and(|used| used.users == 0 && used.unused_since == since)
			{
				self.meshes.remove(&mesh);
				return Some(mesh);
			}
		}
		None
	}

	/// Starts the wait of the unused mesh `mesh` from the current frame.
	pub(crate) fn wait(&mut self, mesh: MeshKey) {
		self.meshes.entry(mesh).or_default().unused_since = self.frame;
		self.unused.push_back((self.frame, mesh));
	}
}

#[cfg(test)]
mod tests {
	use super::{MESH_RELEASE_FRAMES, MeshUses};
	use crate::rendering::scene::renderable::mesh::MeshKey;

	const CRATE: MeshKey = MeshKey::Resource(1);
	const ROCK: MeshKey = MeshKey::Resource(2);

	/// Returns every mesh to release in `frame`.
	fn expired(uses: &mut MeshUses, frame: u64) -> Vec<MeshKey> {
		std::iter::from_fn(|| uses.expired(frame)).collect()
	}

	#[test]
	fn a_mesh_expires_once_after_its_last_user_left_for_the_release_frames() {
		let mut uses = MeshUses::default();
		uses.add(CRATE);
		uses.add(CRATE);
		uses.add(ROCK);
		assert!(expired(&mut uses, 10).is_empty());
		uses.remove(CRATE);
		assert!(expired(&mut uses, 11).is_empty());
		uses.remove(CRATE);

		assert!(expired(&mut uses, 11 + MESH_RELEASE_FRAMES).is_empty());
		assert_eq!(expired(&mut uses, 12 + MESH_RELEASE_FRAMES), [CRATE]);
		assert!(expired(&mut uses, 1_000).is_empty());
	}

	#[test]
	fn a_mesh_used_again_waits_anew() {
		let mut uses = MeshUses::default();
		uses.add(CRATE);
		uses.remove(CRATE);
		assert!(expired(&mut uses, 100).is_empty());
		uses.add(CRATE);
		assert!(expired(&mut uses, 1_000).is_empty());
		uses.remove(CRATE);
		assert!(expired(&mut uses, 1_000 + MESH_RELEASE_FRAMES).is_empty());
		assert_eq!(expired(&mut uses, 1_001 + MESH_RELEASE_FRAMES), [CRATE]);
	}

	#[test]
	fn a_mesh_that_cannot_be_released_yet_comes_back_after_another_wait() {
		let mut uses = MeshUses::default();
		uses.add(CRATE);
		uses.remove(CRATE);
		let first = MESH_RELEASE_FRAMES + 1;
		assert_eq!(expired(&mut uses, first), [CRATE]);
		uses.wait(CRATE);
		assert!(expired(&mut uses, first + MESH_RELEASE_FRAMES).is_empty());
		assert_eq!(expired(&mut uses, first + MESH_RELEASE_FRAMES + 1), [CRATE]);
	}
}
