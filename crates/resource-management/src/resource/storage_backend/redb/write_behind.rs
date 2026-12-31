//! Bounded background payload writer for [`super::ReDBStorageBackend`].
//!
//! Decouples CPU/GPU asset baking from slow storage writes by buffering completed payloads up to a byte budget and
//! draining them with a small fixed pool of writer threads (4 in `files` mode, 1 sequential writer in `packed` mode).
//! Readers synchronize per-resource via [`WriteBehind::wait_for`], and durable commits or mutations drain via
//! [`WriteBehind::drain`].

use std::{
	collections::HashMap,
	io::{Seek as _, SeekFrom, Write as _},
	path::PathBuf,
	sync::{
		Mutex,
		atomic::{AtomicUsize, Ordering},
	},
	thread::JoinHandle,
};

use event_listener::{Event, Listener as _};

/// Maximum payload bytes buffered in RAM awaiting disk writes before compute workers experience backpressure.
const WRITE_BEHIND_MAX_BYTES: usize = 768 * 1024 * 1024;

/// Concurrent file writers in `files` mode: enough to saturate SATA/NVMe NCQ without spawning dozens of kernel
/// writeback threads that thrash the filesystem journal on slow drives.
const FILES_WRITER_THREADS: usize = 4;

enum WriteJob {
	File {
		id: [u8; 16],
		staging_path: PathBuf,
		destination: PathBuf,
		data: Vec<u8>,
		byte_cost: usize,
	},
	Packed {
		id: [u8; 16],
		offset: u64,
		data: Vec<u8>,
		byte_cost: usize,
	},
}

struct WriteState {
	pending_bytes: usize,
	in_flight: HashMap<[u8; 16], usize>,
	unsynced_paths: Vec<PathBuf>,
	first_error: Option<String>,
}

struct WriteBehindShared {
	/// Fast-path atomic count of queued or active jobs so idle readers avoid locking `state`.
	pending_jobs: AtomicUsize,
	state: Mutex<WriteState>,
	/// Notified whenever a job finishes, freeing byte budget and clearing per-ID in-flight entries.
	completed: Event,
}

impl WriteBehindShared {
	fn finish_job(&self, id: [u8; 16], byte_cost: usize, synced_path: Option<PathBuf>, error: Option<String>) {
		{
			let mut state = self.state.lock().unwrap();
			state.pending_bytes = state.pending_bytes.saturating_sub(byte_cost);
			if let Some(count) = state.in_flight.get_mut(&id) {
				*count -= 1;
				if *count == 0 {
					state.in_flight.remove(&id);
				}
			}
			if let Some(path) = synced_path {
				state.unsynced_paths.push(path);
			}
			if let Some(err) = error
				&& state.first_error.is_none()
			{
				state.first_error = Some(err);
			}
		}
		self.pending_jobs.fetch_sub(1, Ordering::Release);
		self.completed.notify(usize::MAX);
	}
}

/// Owns the background payload writer threads for one writable [`super::ReDBStorageBackend`].
///
/// Dropping it closes the job channel and joins every writer thread so no write outlives the backend.
#[expect(
	clippy::disallowed_types,
	reason = "Background writer threads share completion state and byte budget with WriteBehind until Drop joins them."
)]
pub(super) struct WriteBehind {
	sender: Option<flume::Sender<WriteJob>>,
	shared: std::sync::Arc<WriteBehindShared>,
	workers: Vec<JoinHandle<()>>,
}

impl WriteBehind {
	/// Starts the bounded writer pool for `files` mode.
	pub(super) fn new_files() -> Result<Self, String> {
		let (sender, receiver) = flume::unbounded::<WriteJob>();
		#[expect(
			clippy::disallowed_types,
			reason = "Shared with scoped-to-Drop writer threads joined in Drop."
		)]
		let shared = std::sync::Arc::new(WriteBehindShared {
			pending_jobs: AtomicUsize::new(0),
			state: Mutex::new(WriteState {
				pending_bytes: 0,
				in_flight: HashMap::new(),
				unsynced_paths: Vec::new(),
				first_error: None,
			}),
			completed: Event::new(),
		});

		let mut workers = Vec::with_capacity(FILES_WRITER_THREADS);
		for index in 0..FILES_WRITER_THREADS {
			let rx = receiver.clone();
			let shared = shared.clone();
			let handle = std::thread::Builder::new()
				.name(format!("Resource Writer {index}"))
				.spawn(move || run_file_writer(rx, shared))
				.map_err(|error| {
					format!(
						"Failed to start resource writer thread {index}. The most likely cause is that the process ran out of threads. Error: {error}"
					)
				})?;
			workers.push(handle);
		}

		Ok(Self {
			sender: Some(sender),
			shared,
			workers,
		})
	}

	/// Starts the single sequential writer thread for `packed` mode, keeping one writable handle to `pack_path`.
	pub(super) fn new_packed(pack_path: PathBuf) -> Result<Self, String> {
		let file = std::fs::OpenOptions::new()
			.write(true)
			.open(&pack_path)
			.map_err(|error| {
				format!(
					"Failed to open packed resource file '{}' for writing. The most likely cause is that the file is missing or not writable. Error: {error}",
					pack_path.display()
				)
			})?;
		let (sender, receiver) = flume::unbounded::<WriteJob>();
		#[expect(
			clippy::disallowed_types,
			reason = "Shared with scoped-to-Drop writer thread joined in Drop."
		)]
		let shared = std::sync::Arc::new(WriteBehindShared {
			pending_jobs: AtomicUsize::new(0),
			state: Mutex::new(WriteState {
				pending_bytes: 0,
				in_flight: HashMap::new(),
				unsynced_paths: Vec::new(),
				first_error: None,
			}),
			completed: Event::new(),
		});

		let shared_clone = shared.clone();
		let handle = std::thread::Builder::new()
			.name("Resource Pack Writer".to_string())
			.spawn(move || run_packed_writer(file, receiver, shared_clone))
			.map_err(|error| {
				format!(
					"Failed to start packed resource writer thread. The most likely cause is that the process ran out of threads. Error: {error}"
				)
			})?;

		Ok(Self {
			sender: Some(sender),
			shared,
			workers: vec![handle],
		})
	}

	/// Reserves byte budget and registers `id` as in-flight before sending a job.
	async fn reserve(&self, id: [u8; 16], byte_cost: usize) -> Result<(), ()> {
		loop {
			let listener = self.shared.completed.listen();
			{
				let mut state = self.shared.state.lock().unwrap();
				if state.first_error.is_some() {
					return Err(());
				}
				if state.pending_bytes == 0 || state.pending_bytes.saturating_add(byte_cost) <= WRITE_BEHIND_MAX_BYTES {
					state.pending_bytes = state.pending_bytes.saturating_add(byte_cost);
					*state.in_flight.entry(id).or_insert(0) += 1;
					self.shared.pending_jobs.fetch_add(1, Ordering::AcqRel);
					return Ok(());
				}
			}
			listener.await;
		}
	}

	/// Enqueues one staged-then-renamed file payload write.
	pub(super) async fn enqueue_file(
		&self,
		id: [u8; 16],
		staging_path: PathBuf,
		destination: PathBuf,
		data: Vec<u8>,
	) -> Result<(), ()> {
		let byte_cost = data.len();
		self.reserve(id, byte_cost).await?;
		let Some(sender) = &self.sender else {
			self.shared
				.finish_job(id, byte_cost, None, Some("Resource writer stopped.".to_string()));
			return Err(());
		};
		if sender
			.send(WriteJob::File {
				id,
				staging_path,
				destination,
				data,
				byte_cost,
			})
			.is_err()
		{
			self.shared
				.finish_job(id, byte_cost, None, Some("Resource writer stopped.".to_string()));
			return Err(());
		}
		Ok(())
	}

	/// Enqueues one packed-file payload write at `offset`.
	pub(super) async fn enqueue_packed(&self, id: [u8; 16], offset: u64, data: Vec<u8>) -> Result<(), ()> {
		let byte_cost = data.len();
		self.reserve(id, byte_cost).await?;
		let Some(sender) = &self.sender else {
			self.shared
				.finish_job(id, byte_cost, None, Some("Resource writer stopped.".to_string()));
			return Err(());
		};
		if sender
			.send(WriteJob::Packed {
				id,
				offset,
				data,
				byte_cost,
			})
			.is_err()
		{
			self.shared
				.finish_job(id, byte_cost, None, Some("Resource writer stopped.".to_string()));
			return Err(());
		}
		Ok(())
	}

	/// Waits until every queued write for `id` has been published to disk.
	pub(super) async fn wait_for(&self, id: [u8; 16]) {
		if self.shared.pending_jobs.load(Ordering::Acquire) == 0 {
			return;
		}
		loop {
			let listener = self.shared.completed.listen();
			if !self.shared.state.lock().unwrap().in_flight.contains_key(&id) {
				return;
			}
			listener.await;
		}
	}

	/// Waits asynchronously until every queued write has finished, returning newly published file paths to sync.
	pub(super) async fn drain(&self) -> Result<Vec<PathBuf>, String> {
		loop {
			if self.shared.pending_jobs.load(Ordering::Acquire) == 0 {
				let mut state = self.shared.state.lock().unwrap();
				if self.shared.pending_jobs.load(Ordering::Acquire) == 0 {
					let paths = std::mem::take(&mut state.unsynced_paths);
					if let Some(error) = state.first_error.take() {
						return Err(error);
					}
					return Ok(paths);
				}
			}
			let listener = self.shared.completed.listen();
			if self.shared.pending_jobs.load(Ordering::Acquire) == 0 {
				continue;
			}
			listener.await;
		}
	}

	/// Blocks the calling thread until every queued write has finished (used by synchronous inspection like `usage`).
	pub(super) fn drain_blocking(&self) {
		loop {
			if self.shared.pending_jobs.load(Ordering::Acquire) == 0 {
				return;
			}
			let listener = self.shared.completed.listen();
			if self.shared.pending_jobs.load(Ordering::Acquire) == 0 {
				return;
			}
			listener.wait();
		}
	}
}

impl Drop for WriteBehind {
	fn drop(&mut self) {
		drop(self.sender.take());
		for worker in self.workers.drain(..) {
			let _ = worker.join();
		}
	}
}

#[expect(
	clippy::disallowed_types,
	reason = "Receives shared completion state owned by WriteBehind until Drop joins this thread."
)]
fn run_file_writer(receiver: flume::Receiver<WriteJob>, shared: std::sync::Arc<WriteBehindShared>) {
	for job in receiver.iter() {
		let WriteJob::File {
			id,
			staging_path,
			destination,
			data,
			byte_cost,
		} = job
		else {
			continue;
		};
		let result = write_and_publish_file(&staging_path, &destination, &data);
		// Drop payload buffer immediately before signaling completion so RAM returns before the next admission.
		drop(data);
		match result {
			Ok(published) => shared.finish_job(id, byte_cost, published.then_some(destination), None),
			Err(error) => shared.finish_job(id, byte_cost, None, Some(error)),
		}
	}
}

/// Writes `data` to `staging_path` and atomically renames it to `destination`, returning `true` if a new file was
/// published (and therefore needs syncing) or `false` if an identical file already existed.
fn write_and_publish_file(staging_path: &PathBuf, destination: &PathBuf, data: &[u8]) -> Result<bool, String> {
	let expected_size = data.len() as u64;
	match std::fs::metadata(destination) {
		Ok(metadata) if metadata.len() == expected_size => return Ok(false),
		Ok(_) => {
			return Err(format!(
				"Existing resource payload '{}' has an unexpected size. The most likely cause is a corrupt resource store. Delete the resources directory and bake again.",
				destination.display()
			));
		}
		Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
		Err(error) => {
			return Err(format!(
				"Failed to check resource payload '{}'. The most likely cause is that the resource directory is inaccessible. Error: {error}",
				destination.display()
			));
		}
	}

	let write_result = (|| -> std::io::Result<()> {
		let mut file = std::fs::OpenOptions::new().create_new(true).write(true).open(staging_path)?;
		file.write_all(data)?;
		Ok(())
	})();
	if let Err(error) = write_result {
		let _ = std::fs::remove_file(staging_path);
		return Err(format!(
			"Failed to write staged resource payload '{}'. The most likely cause is that the disk is full or the resource directory is not writable. Error: {error}",
			staging_path.display()
		));
	}

	match std::fs::rename(staging_path, destination) {
		Ok(()) => Ok(true),
		Err(_) if std::fs::metadata(destination).is_ok_and(|metadata| metadata.len() == expected_size) => {
			let _ = std::fs::remove_file(staging_path);
			Ok(false)
		}
		Err(error) => {
			let _ = std::fs::remove_file(staging_path);
			Err(format!(
				"Failed to publish resource payload '{}'. The most likely cause is that the resource directory is not writable. Error: {error}",
				destination.display()
			))
		}
	}
}

#[expect(
	clippy::disallowed_types,
	reason = "Receives shared completion state owned by WriteBehind until Drop joins this thread."
)]
fn run_packed_writer(mut file: std::fs::File, receiver: flume::Receiver<WriteJob>, shared: std::sync::Arc<WriteBehindShared>) {
	for job in receiver.iter() {
		let WriteJob::Packed {
			id,
			offset,
			data,
			byte_cost,
		} = job
		else {
			continue;
		};
		let result = (|| -> std::io::Result<()> {
			file.seek(SeekFrom::Start(offset))?;
			file.write_all(&data)?;
			Ok(())
		})();
		drop(data);
		match result {
			Ok(()) => shared.finish_job(id, byte_cost, None, None),
			Err(error) => shared.finish_job(
				id,
				byte_cost,
				None,
				Some(format!(
					"Failed to write packed resource payload at offset {offset}. The most likely cause is that the disk is full or unavailable. Error: {error}"
				)),
			),
		}
	}
}
