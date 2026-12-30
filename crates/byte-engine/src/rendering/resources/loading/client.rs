//! The requesting half of the loading couple, owned by the render thread.

use utils::hash::HashSet;

use super::lane::{LoadError, LoadPipeline, LoaderLane, Queues, Submission, spawn_lanes};
use super::loader::{Loader, RunningLoader};

/// The `Event` enum reports what a loader finished since the previous frame.
pub enum Event<P: LoadPipeline> {
	Ready { key: P::Key, resident: P::Resident },
	Failed { key: P::Key, error: LoadError },
}

/// The `LoaderClient` struct is the render thread's whole view of loading.
///
/// It sends requests and publishes results. It holds no GPU state, because everything a resource needs was
/// already done on a lane. Lanes schedule the dependencies they discover themselves, so their results arrive
/// here like any other.
pub struct LoaderClient<P: LoadPipeline> {
	requests: Queues<P>,
	results: kanal::AsyncReceiver<(P::Key, Result<P::Resident, LoadError>)>,
	/// Keys this client already sent. Failed requests become eligible for retry. Lanes coalesce the rest.
	sent: HashSet<P::Key>,
}

impl<P: LoadPipeline> LoaderClient<P> {
	pub(super) fn new(requests: Queues<P>, results: kanal::AsyncReceiver<(P::Key, Result<P::Resident, LoadError>)>) -> Self {
		Self {
			requests,
			results,
			sent: HashSet::default(),
		}
	}

	/// Requests one resource, ignoring keys this client already requested.
	///
	/// A key that previously failed is retried. The request queues are unbounded and never block the render thread;
	/// coalescing bounds them by the number of distinct keys the scene asks for. The request queues by its
	/// [`LoadPipeline::priority`].
	pub fn request(&mut self, request: P::Request) {
		let key = P::key(&request);
		// A repeated request stops at the lookup, so only the first one copies its key.
		if self.sent.contains(&key) {
			return;
		}
		self.sent.insert(key.clone());
		self.requests.submit(Submission {
			key,
			request,
			reload: false,
		});
	}

	/// Loads one resource again, even when it is already loading or resident.
	///
	/// Use this when the stored resource changed, for example after a development rebake. Its result arrives
	/// through [`Self::poll`] like any other, and the render thread replaces what it adopted before. Resources it
	/// depends on reload only when they are reloaded themselves.
	pub fn reload(&mut self, request: P::Request) {
		let key = P::key(&request);
		self.sent.insert(key.clone());
		self.requests.submit(Submission {
			key,
			request,
			reload: true,
		});
	}

	/// Forgets a resource the render thread released, so the next request for it loads it again.
	///
	/// That covers [`Self::request`] and a lane's [`LoaderLane::request`]. Call it only for a resource that finished
	/// loading, because it doesn't stop a load in flight.
	pub fn forget(&mut self, key: P::Key) {
		self.sent.remove(&key);
		// Lanes read this before they coalesce a request, so every request sent from now on sees it.
		let _ = self.requests.forgotten.as_sync().try_send(key);
	}

	/// Returns the next completion without allocating an intermediate collection.
	///
	/// Call this until it returns `None` once per frame, before the frame reads scene state.
	pub fn poll(&mut self) -> Option<Event<P>> {
		let Ok(Some((key, result))) = self.results.as_sync().try_recv() else {
			return None;
		};
		Some(self.finish_event(key, result))
	}

	/// Waits asynchronously for the next completion, returning `None` once every lane has exited.
	pub async fn recv(&mut self) -> Option<Event<P>> {
		let (key, result) = self.results.recv().await.ok()?;
		Some(self.finish_event(key, result))
	}

	fn finish_event(&mut self, key: P::Key, result: Result<P::Resident, LoadError>) -> Event<P> {
		match result {
			Ok(resident) => Event::Ready { key, resident },
			Err(error) => {
				self.sent.remove(&key);
				Event::Failed { key, error }
			}
		}
	}
}

impl<P: LoadPipeline> Drop for LoaderClient<P> {
	/// Closes the request queues so idle lanes stop, even though each lane can still send it dependencies.
	fn drop(&mut self) {
		self.requests.close();
	}
}

impl Loader {
	/// Creates the single client and lane pool for one rendering pipeline.
	///
	/// `lane_count` lanes load at once. The last `background_lane_count` of them are general lanes, which take
	/// [`Priority::Needed`](super::Priority::Needed) requests first and [`Priority::Background`](super::Priority::Background) requests when no needed one waits. The others are
	/// needed lanes, which take needed requests only. So a needed request never queues behind a background one and can
	/// use every lane that isn't already loading background work, while at most `background_lane_count` background loads
	/// run at once. With one lane, that lane is a general lane. A pipeline that ranks every request needed can pass 1,
	/// because every lane then takes every request. `queue_capacity` bounds the results that wait for [`LoaderClient::poll`]; while it is full, lanes
	/// wait to send theirs.
	///
	/// Keep the client on the render thread and move every lane to a task on the loading thread, where
	/// [`Loader::run`] runs too.
	///
	/// # Panics
	///
	/// Panics when `lane_count` is zero, or when `background_lane_count` leaves no general lane or, with more than one
	/// lane, no needed lane.
	pub fn spawn<P: LoadPipeline>(
		&self,
		pipeline: P,
		lane_count: usize,
		background_lane_count: usize,
		queue_capacity: usize,
	) -> (LoaderClient<P>, Vec<LoaderLane<P>>) {
		let (queues, inbox) = Queues::<P>::new();
		let (result_sender, result_receiver) = kanal::bounded_async(queue_capacity);
		let lanes = spawn_lanes(
			&self.batcher.staging,
			&self.uploads,
			&self.batcher.busy_lanes,
			pipeline,
			lane_count,
			background_lane_count,
			&queues,
			inbox,
			result_sender,
		);
		(LoaderClient::new(queues, result_receiver), lanes)
	}
}

impl RunningLoader {
	/// Spawns a fresh client and lane pool sharing this running loader's copy context, staging arena, and batcher.
	pub(crate) fn spawn<P: LoadPipeline>(
		&self,
		pipeline: P,
		lane_count: usize,
		background_lane_count: usize,
		queue_capacity: usize,
	) -> (LoaderClient<P>, Vec<LoaderLane<P>>) {
		let uploads = self
			.uploads
			.as_ref()
			.expect("RunningLoader::spawn cannot be called after shutdown");
		let (queues, inbox) = Queues::<P>::new();
		let (result_sender, result_receiver) = kanal::bounded_async(queue_capacity);
		let lanes = spawn_lanes(
			&self.staging,
			uploads,
			&self.busy_lanes,
			pipeline,
			lane_count,
			background_lane_count,
			&queues,
			inbox,
			result_sender,
		);
		(LoaderClient::new(queues, result_receiver), lanes)
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::rendering::resources::loading::{LoaderLane, lane::Inbox};

	/// The `TestPipeline` struct supplies plain values at the client-worker channel boundary.
	struct TestPipeline;

	impl LoadPipeline for TestPipeline {
		type Key = u32;
		type Request = u32;
		type Resident = u32;

		fn key(request: &u32) -> u32 {
			*request
		}

		async fn load(&self, request: u32, _lane: &mut LoaderLane<Self>) -> Result<u32, LoadError> {
			Ok(request)
		}
	}

	/// Reads the next submission as `(key, request, reload)` so tests can compare it directly.
	fn next(inbox: &Inbox<TestPipeline>) -> Option<(u32, u32, bool)> {
		inbox
			.needed
			.as_sync()
			.try_recv()
			.unwrap()
			.map(|submission| (submission.key, submission.request, submission.reload))
	}

	/// A key is sent once until it fails, and a reload is always sent.
	#[test]
	fn requests_are_sent_once_until_they_fail_and_reloads_always() {
		let (requests, inbox) = Queues::new();
		let (worker_results, results) = kanal::unbounded_async();
		let mut client = LoaderClient::<TestPipeline>::new(requests, results);

		client.request(1);
		client.request(1);
		assert_eq!(next(&inbox), Some((1, 1, false)));
		assert_eq!(next(&inbox), None);

		worker_results
			.as_sync()
			.send((1, Err(LoadError("test load failed".into()))))
			.unwrap();
		assert!(matches!(client.poll(), Some(Event::Failed { key: 1, .. })));
		client.request(1);
		assert_eq!(next(&inbox), Some((1, 1, false)));

		worker_results.as_sync().send((1, Ok(10))).unwrap();
		assert!(matches!(client.poll(), Some(Event::Ready { key: 1, resident: 10 })));
		client.request(1);
		assert_eq!(next(&inbox), None);
		assert!(client.poll().is_none());

		// A reload is sent even for a key the client already requested.
		client.reload(1);
		assert_eq!(next(&inbox), Some((1, 1, true)));
		client.request(1);
		assert_eq!(next(&inbox), None);
	}
}
