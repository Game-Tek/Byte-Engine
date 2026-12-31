//! Read ZIP members in place so review and cancellation leave no extracted files behind.

use std::io::{self, BufReader, Read};

use zip::ZipArchive;

use super::*;

type Reader = ZipArchive<BufReader<std::fs::File>>;

/// The `Source` struct owns one ZIP reader for a review or import. Loose files need no open reader.
#[derive(Default)]
pub(super) struct Source(Option<(PathBuf, Reader)>);

fn open(path: &Path) -> io::Result<Reader> {
	Ok(ZipArchive::new(BufReader::new(std::fs::File::open(path)?))?)
}

/// Keep member names relative and unambiguous on every supported filesystem.
pub(super) fn contents(path: PathBuf) -> io::Result<(Source, Vec<PathBuf>)> {
	let archive = open(&path)?;
	let mut names = HashSet::new();
	let mut files = Vec::new();
	for index in 0..archive.len() {
		let entry = archive.by_index_data(index)?;
		let name = entry.name()?;
		let name = name.trim_end_matches('/');
		if entry.is_symlink()
			|| name
				.split('/')
				.any(|part| matches!(part, "" | "." | "..") || part.contains(RESERVED) || part.contains('\0'))
			|| !names.insert(name.to_lowercase())
		{
			return Err(io::Error::new(
				io::ErrorKind::InvalidData,
				"Unsafe or duplicate ZIP path. The bundle contains a link or conflicting name. Repack it with unique relative paths.",
			));
		}
		if entry.is_file() && !name.split('/').any(|part| part.starts_with('.') || part == "__MACOSX") {
			files.push(path.join(name));
		}
	}
	Ok((Source(Some((path, archive))), files))
}

impl Source {
	/// Reopen once on confirmation so an edited archive gets a fresh directory.
	pub(super) async fn for_plan(plan: &ImportPlan) -> Result<Self, String> {
		let Some(path) = &plan.archive else {
			return Ok(Self::default());
		};
		offloaded(path, |path| {
			let reader = open(&path)?;
			Ok(Self(Some((path, reader))))
		})
		.await
	}

	/// Look up the size in the central directory without seeking or starting a decompressor.
	fn entry(root: &Path, reader: &Reader, path: &Path) -> Result<(usize, u64), String> {
		let name = path.strip_prefix(root).expect("archive paths start at the ZIP").to_string_lossy();
		#[cfg(windows)]
		let name = name.replace('\\', "/");
		let index = reader
			.index_for_name(&name)
			.ok_or_else(|| format!("Missing ZIP member '{name}'. The archive may have changed. Choose the archive again."))?;
		let size = reader
			.by_index_data(index)
			.expect("the index belongs to this directory")
			.size();
		if size > 1 << 30 {
			return Err(format!(
				"ZIP member '{name}' is too large. The file exceeds 1 GiB. Import it as a loose file."
			));
		}
		Ok((index, size))
	}

	pub(super) async fn size(&self, path: &Path) -> Result<u64, String> {
		match &self.0 {
			Some((root, reader)) => Ok(Self::entry(root, reader, path)?.1),
			None => offloaded(path, |path| std::fs::metadata(path).map(|m| m.len())).await,
		}
	}

	/// Lend the reader to the worker and recover it even on a corrupt member, so other assets remain available.
	pub(super) async fn read(&mut self, path: &Path) -> Result<Vec<u8>, String> {
		let Some((root, reader)) = &self.0 else {
			return offloaded(path, std::fs::read).await;
		};
		let (index, size) = Self::entry(root, reader, path)?;
		let (root, mut reader) = self.0.take().unwrap();
		let (reader, result) = offloaded(path, move |_| {
			let result = (|| -> io::Result<Vec<u8>> {
				let file = reader.by_index(index)?;
				let mut bytes = Vec::new();
				if file.take(size + 1).read_to_end(&mut bytes)? as u64 != size {
					return Err(io::Error::new(
						io::ErrorKind::InvalidData,
						"Invalid ZIP member size. The file differs from its declared size. Recreate the archive.",
					));
				}
				Ok(bytes)
			})();
			Ok((reader, result))
		})
		.await?;
		self.0 = Some((root, reader));
		result.map_err(|error| {
			format!(
				"Cannot read '{}' ({error}). The ZIP member may be damaged. Recreate the archive.",
				path.display()
			)
		})
	}
}
