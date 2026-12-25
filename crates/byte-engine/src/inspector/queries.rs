//! Non-blocking spatial query brokers (screen scene picking and physics raycasting) for inspector transports.
//!
//! Clients submit bounded requests through [`QueryBroker`]. The graphics application drains queued requests on its
//! tick, creates world [`ScreenSceneQuery`](crate::rendering::ScreenSceneQuery) / [`RayQuery`](crate::simulation::physics::RayQuery)
//! entities, and completes each response when the renderer or physics answers. Dropping a response handle marks the
//! request abandoned so unanswered work can be skipped.

#![expect(
	clippy::disallowed_types,
	reason = "Shared across inspector transports and the graphics tick thread through DefaultInspector"
)]

use std::{
	sync::{
		Arc,
		atomic::{AtomicBool, Ordering},
		mpsc::{Receiver, RecvTimeoutError, SyncSender, TryRecvError, TrySendError, sync_channel},
	},
	time::Duration,
};

use math::Ray;
use serde::Serialize;
use utils::sync::Mutex;

use crate::core::handle::Handle;
use crate::simulation::physics::RayHit;

/// Maximum pending screen pick requests before new requests fail with [`QuerySubmitError::QueueFull`].
const PICK_QUEUE_CAPACITY: usize = 32;
/// Maximum pending physics raycast requests before new requests fail with [`QuerySubmitError::QueueFull`].
const RAYCAST_QUEUE_CAPACITY: usize = 32;

/// The `QuerySubmitError` enum reports why a spatial query was not queued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuerySubmitError {
	/// The bounded query queue is already full.
	QueueFull,
}

/// The `RayHitInfo` struct serializes one physics raycast hit for inspector clients and HTTP responses.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct RayHitInfo {
	/// Handle ID of the hit physics body.
	pub body: u32,
	/// Distance along the ray from its origin to the hit point, in meters.
	pub distance: f32,
	/// World-space hit point `[x, y, z]`.
	pub point: [f32; 3],
	/// World-space outward surface normal `[x, y, z]`.
	pub normal: [f32; 3],
}

impl From<RayHit> for RayHitInfo {
	fn from(hit: RayHit) -> Self {
		let p = hit.point();
		let n = hit.normal().into_vector();
		Self {
			body: hit.body().id(),
			distance: hit.distance(),
			point: [p.x(), p.y(), p.z()],
			normal: [n.x(), n.y(), n.z()],
		}
	}
}

/// The `PickResponse` struct receives the result of one queued screen scene pick and cancels it on drop.
pub struct PickResponse {
	receiver: Receiver<Option<Handle>>,
	abandoned: Arc<AtomicBool>,
}

impl PickResponse {
	/// Checks for the pick result without blocking.
	pub fn try_recv(&self) -> Result<Option<Handle>, TryRecvError> {
		self.receiver.try_recv()
	}

	/// Waits for the pick result up to `timeout`.
	pub fn recv_timeout(&self, timeout: Duration) -> Result<Option<Handle>, RecvTimeoutError> {
		self.receiver.recv_timeout(timeout)
	}
}

impl Drop for PickResponse {
	fn drop(&mut self) {
		self.abandoned.store(true, Ordering::Release);
	}
}

/// The `RaycastResponse` struct receives the result of one queued physics raycast and cancels it on drop.
pub struct RaycastResponse {
	receiver: Receiver<Option<RayHitInfo>>,
	abandoned: Arc<AtomicBool>,
}

impl RaycastResponse {
	/// Checks for the raycast result without blocking.
	pub fn try_recv(&self) -> Result<Option<RayHitInfo>, TryRecvError> {
		self.receiver.try_recv()
	}

	/// Waits for the raycast result up to `timeout`.
	pub fn recv_timeout(&self, timeout: Duration) -> Result<Option<RayHitInfo>, RecvTimeoutError> {
		self.receiver.recv_timeout(timeout)
	}
}

impl Drop for RaycastResponse {
	fn drop(&mut self) {
		self.abandoned.store(true, Ordering::Release);
	}
}

/// One queued screen pick waiting for the graphics thread to issue a world `ScreenSceneQuery`.
pub(crate) struct PickRequest {
	pub(crate) camera: Handle,
	pub(crate) pixel: [u32; 2],
	respond: SyncSender<Option<Handle>>,
	abandoned: Arc<AtomicBool>,
}

impl PickRequest {
	/// Returns whether the requester dropped its [`PickResponse`].
	pub(crate) fn is_abandoned(&self) -> bool {
		self.abandoned.load(Ordering::Acquire)
	}

	/// Delivers the picked entity handle (or `None`) without blocking.
	pub(crate) fn complete(self, entity: Option<Handle>) {
		if !self.is_abandoned() {
			let _ = self.respond.try_send(entity);
		}
	}
}

/// One queued physics raycast waiting for the graphics thread to issue a world `RayQuery`.
pub(crate) struct RaycastRequest {
	pub(crate) ray: Ray,
	pub(crate) max_distance: f32,
	respond: SyncSender<Option<RayHitInfo>>,
	abandoned: Arc<AtomicBool>,
}

impl RaycastRequest {
	/// Returns whether the requester dropped its [`RaycastResponse`].
	pub(crate) fn is_abandoned(&self) -> bool {
		self.abandoned.load(Ordering::Acquire)
	}

	/// Delivers the raycast hit (or `None`) without blocking.
	pub(crate) fn complete(self, hit: Option<RayHitInfo>) {
		if !self.is_abandoned() {
			let _ = self.respond.try_send(hit);
		}
	}
}

/// The `QueryBroker` struct coordinates bounded non-blocking screen-pick and raycast queues for [`super::DefaultInspector`].
pub(crate) struct QueryBroker {
	picks_tx: SyncSender<PickRequest>,
	picks_rx: Mutex<Receiver<PickRequest>>,
	raycasts_tx: SyncSender<RaycastRequest>,
	raycasts_rx: Mutex<Receiver<RaycastRequest>>,
}

impl QueryBroker {
	pub(crate) fn new() -> Self {
		let (picks_tx, picks_rx) = sync_channel(PICK_QUEUE_CAPACITY);
		let (raycasts_tx, raycasts_rx) = sync_channel(RAYCAST_QUEUE_CAPACITY);
		Self {
			picks_tx,
			picks_rx: Mutex::new(picks_rx),
			raycasts_tx,
			raycasts_rx: Mutex::new(raycasts_rx),
		}
	}

	/// Queues a screen pick at `pixel` for `camera` without blocking.
	pub(crate) fn request_pick(&self, camera: Handle, pixel: [u32; 2]) -> Result<PickResponse, QuerySubmitError> {
		let (respond, receiver) = sync_channel(1);
		let abandoned = Arc::new(AtomicBool::new(false));
		match self.picks_tx.try_send(PickRequest {
			camera,
			pixel,
			respond,
			abandoned: Arc::clone(&abandoned),
		}) {
			Ok(()) => Ok(PickResponse { receiver, abandoned }),
			Err(TrySendError::Full(_)) => Err(QuerySubmitError::QueueFull),
			Err(TrySendError::Disconnected(_)) => unreachable!("QueryBroker owns its pick receiver"),
		}
	}

	/// Queues a physics raycast along `ray` up to `max_distance` without blocking.
	pub(crate) fn request_raycast(&self, ray: Ray, max_distance: f32) -> Result<RaycastResponse, QuerySubmitError> {
		let (respond, receiver) = sync_channel(1);
		let abandoned = Arc::new(AtomicBool::new(false));
		match self.raycasts_tx.try_send(RaycastRequest {
			ray,
			max_distance,
			respond,
			abandoned: Arc::clone(&abandoned),
		}) {
			Ok(()) => Ok(RaycastResponse { receiver, abandoned }),
			Err(TrySendError::Full(_)) => Err(QuerySubmitError::QueueFull),
			Err(TrySendError::Disconnected(_)) => unreachable!("QueryBroker owns its raycast receiver"),
		}
	}

	/// Drains queued pick requests without blocking, dropping any already abandoned by their callers.
	pub(crate) fn drain_picks(&self) -> Vec<PickRequest> {
		self.picks_rx
			.lock()
			.try_iter()
			.filter(|request| !request.is_abandoned())
			.collect()
	}

	/// Drains queued raycast requests without blocking, dropping any already abandoned by their callers.
	pub(crate) fn drain_raycasts(&self) -> Vec<RaycastRequest> {
		self.raycasts_rx
			.lock()
			.try_iter()
			.filter(|request| !request.is_abandoned())
			.collect()
	}
}
