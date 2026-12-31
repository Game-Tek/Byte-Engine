//! Read ZIP members in place so review and cancellation leave no extracted files behind.

use std::io::{self, BufReader, Read};

use zip::ZipArchive;

use super::*;

type Reader = BufReader<std::fs::File>;

fn open(path: &Path) -> io::Result<ZipArchive<Reader>> {
	Ok(ZipArchive::new(BufReader::new(std::fs::File::open(path)?))?)
}

/// Keep member names relative and unambiguous on every supported filesystem.
pub(super) fn contents(path: PathBuf) -> io::Result<Vec<PathBuf>> {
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
	Ok(files)
}

impl ImportPlan {
	/// Resolve a logical path inside the original archive, including when rechecking a reviewed plan.
	async fn member<T: Send + 'static>(
		&self,
		path: &Path,
		work: impl FnOnce(zip::read::ZipFile<'_, Reader>) -> io::Result<T> + Send + 'static,
	) -> Result<T, String> {
		let root = self.archive.clone().unwrap();
		offloaded(path, move |path| {
			let name = path.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/");
			let mut archive = open(&root)?;
			let file = archive.by_name(&name)?;
			if file.size() > 1 << 30 {
				return Err(io::Error::new(
					io::ErrorKind::InvalidData,
					"ZIP member too large. The file exceeds 1 GiB. Import it as a loose file.",
				));
			}
			work(file)
		})
		.await
	}

	pub(super) async fn size(&self, path: &Path) -> Result<u64, String> {
		if self.archive.is_none() {
			return offloaded(path, |path| std::fs::metadata(path).map(|m| m.len())).await;
		}
		self.member(path, |file| Ok(file.size())).await
	}

	/// Bound inflation even if the header understates the member size.
	pub(super) async fn read(&self, path: &Path) -> Result<Vec<u8>, String> {
		if self.archive.is_none() {
			return offloaded(path, std::fs::read).await;
		}
		self.member(path, |file| {
			let size = file.size();
			let mut bytes = Vec::new();
			if file.take(size + 1).read_to_end(&mut bytes)? as u64 != size {
				return Err(io::Error::new(
					io::ErrorKind::InvalidData,
					"Invalid ZIP member size. The file differs from its declared size. Recreate the archive.",
				));
			}
			Ok(bytes)
		})
		.await
	}
}
