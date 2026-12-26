//! The changes made to an asset's settings in its window, which wait there until the user bakes or undoes them.
//!
//! Nothing is written before that, so changing several settings costs one bake.

use resource_management::asset::settings::SettingChange;

/// The `Changes` struct is what an asset's window holds back from the asset's settings file, and how far the last of it
/// got on its way there.
#[derive(Default)]
pub(crate) struct Changes {
	/// The changes made since the last ones were written, oldest first, those being written included.
	waiting: Vec<SettingChange>,
	/// How many of the first ones the bake is known to take.
	checked: usize,
	/// How many of the first ones are being written.
	writing: usize,
	/// Whether the asset bakes with the last ones written.
	pub(crate) baking: bool,
}

impl Changes {
	/// The changes that aren't in the file yet.
	pub(crate) fn waiting(&self) -> &[SettingChange] {
		&self.waiting
	}

	pub(crate) fn add(&mut self, change: SettingChange) {
		self.waiting.push(change);
	}

	/// Forgets the changes, which leaves what's in the file.
	pub(crate) fn clear(&mut self) {
		(self.checked, self.writing) = (0, 0);
		self.waiting.clear();
	}

	/// Whether the changes are being written or baked.
	pub(crate) fn applying(&self) -> bool {
		self.writing() || self.baking
	}

	/// Whether the changes are being written, so what's in the file isn't known.
	pub(crate) fn writing(&self) -> bool {
		self.writing > 0
	}

	/// Starts writing every change and returns them, or `None` when there are none or some are being written.
	pub(crate) fn write(&mut self) -> Option<Vec<SettingChange>> {
		if self.writing() || self.waiting.is_empty() {
			return None;
		}
		self.writing = self.waiting.len();
		Some(self.waiting.clone())
	}

	/// Lets go of the changes that were being written, which are in the file now and which the asset bakes with next.
	pub(crate) fn written(&mut self) {
		self.waiting.drain(..self.writing);
		self.checked = self.checked.saturating_sub(self.writing);
		self.writing = 0;
		self.baking = true;
	}

	/// Takes every change as one the bake takes.
	pub(crate) fn accept(&mut self) {
		self.checked = self.waiting.len();
	}

	/// Drops the changes that weren't accepted, since the bake can't take one of them.
	pub(crate) fn refuse(&mut self) {
		self.writing = 0;
		self.waiting.truncate(self.checked);
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn change(key: &str) -> SettingChange {
		(vec![key.to_owned()], Some(true.into()))
	}

	#[test]
	fn a_change_made_while_others_are_written_waits_for_the_next_bake() {
		let mut changes = Changes::default();
		changes.add(change("mips"));
		assert_eq!(changes.write(), Some(vec![change("mips")]));
		changes.add(change("compression"));
		assert_eq!(changes.write(), None, "one write at a time");
		changes.written();
		assert_eq!(changes.waiting(), [change("compression")]);
	}

	#[test]
	fn a_refused_change_leaves_the_ones_accepted_before_it() {
		let mut changes = Changes::default();
		changes.add(change("mips"));
		changes.accept();
		changes.add(change("wrong"));
		changes.refuse();
		assert_eq!(changes.waiting(), [change("mips")]);
	}
}
