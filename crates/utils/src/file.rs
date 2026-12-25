//! File operations that several crates need to do the same, safe way.

use std::path::{Path, PathBuf};

/// Replaces the file at `path` with `contents`, creating its directories when missing.
///
/// The contents go to a sibling file first, which then takes the file's place, so a reader never sees a partly written
/// file and an interrupted write keeps the previous one.
///
/// # Errors
///
/// Returns the error of the step that failed. The file then holds what it held before.
pub fn write_atomically(path: &Path, contents: &[u8]) -> std::io::Result<()> {
	if let Some(parent) = path.parent() {
		std::fs::create_dir_all(parent)?;
	}
	let mut staging = path.as_os_str().to_owned();
	staging.push(".writing");
	let staging = PathBuf::from(staging);
	std::fs::write(&staging, contents)?;
	std::fs::rename(&staging, path).inspect_err(|_| {
		let _ = std::fs::remove_file(&staging);
	})
}
