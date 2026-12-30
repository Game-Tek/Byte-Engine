#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]
use std::sync::Arc;

use objc2_metal::{MTLSamplerState as _, MTLTexture as _};

use super::super::*;
use crate::backends::metal::queue::{StoredQueue, SubmittedBatch};
use crate::{Formats, ResourceCollection, Uses};

/// The `Buffer` struct owns one copy of a GHI buffer: private storage when only the GPU accesses it, shared storage
/// that the CPU maps otherwise.
#[derive(Clone)]
pub(crate) struct Buffer {
	pub(crate) name: Option<String>,
	pub(crate) buffer: Retained<ProtocolObject<dyn mtl::MTLBuffer>>,
	pub(crate) size: usize,
	pub(crate) gpu_address: u64,
	/// Null for private storage.
	pub(crate) pointer: *mut u8,
	pub(crate) uses: Uses,
	pub(crate) host_access: crate::HostAccess,
	pub(crate) copies: crate::Copies,
}

/// The `ImageDescription` struct keeps the creation parameters that rebuilding an image, for example at a new
/// extent, reuses.
#[derive(Clone, Copy)]
pub(crate) struct ImageDescription {
	pub(crate) extent: Extent,
	pub(crate) format: Formats,
	pub(crate) uses: Uses,
	pub(crate) array_layers: u32,
	pub(crate) cube_compatible: bool,
	pub(crate) cube_array_compatible: bool,
	/// The mip count the builder asked for. The image holds [`Self::mip_levels`] of them, recounted at every extent.
	pub(crate) requested_mip_levels: u32,
}

impl ImageDescription {
	pub(crate) fn new(builder: &crate::resources::image::Builder) -> Self {
		Self {
			extent: builder.extent,
			format: builder.format,
			uses: builder.resource_uses,
			array_layers: builder.array_layers.map_or(1, std::num::NonZeroU32::get),
			cube_compatible: builder.cube_compatible,
			cube_array_compatible: builder.cube_array_compatible,
			requested_mip_levels: builder.mip_levels,
		}
	}

	/// Returns how many mips the image holds at its current extent; see [`crate::resources::image::mip_count`].
	pub(crate) fn mip_levels(&self) -> u32 {
		crate::resources::image::mip_count(self.extent, self.requested_mip_levels)
	}

	/// Returns the mip a descriptor that names `mip_level` views: that mip, or the last one when it is past the chain.
	pub(crate) fn viewed_mip(&self, mip_level: u32) -> u32 {
		mip_level.min(self.mip_levels() - 1)
	}
}

/// The `Image` struct owns one Metal texture, the description it was created from, and its CPU staging bytes.
///
/// [`Context::export_image`] moves one out of a context as a [`DetachedImage`], and [`Frame::intern_image`] hands it
/// to another context of the same device.
pub struct Image {
	pub(crate) name: Option<String>,
	pub(crate) texture: Retained<ProtocolObject<dyn mtl::MTLTexture>>,
	pub(crate) description: ImageDescription,
	/// Present only for image-group members after their group is placed.
	pub(crate) slot: Option<GroupSlot>,
}

/// The `GroupSlot` struct locates an image-group member inside a group heap.
///
/// Recording uses it to track the member by the bytes it occupies, so hazards between members that share memory
/// are ordered like hazards on one buffer.
#[derive(Clone)]
pub(crate) struct GroupSlot {
	/// Identifies the heap for hazard tracking. It is never reused, so a replaced heap's history cannot leak into
	/// its replacement.
	pub(crate) heap_serial: u64,
	pub(crate) offset: usize,
	pub(crate) size: usize,
}

// SAFETY: The image owns a retained Metal texture, which Metal documents as usable from any thread, and plain
// metadata. Moving it between threads adds no shared state.
unsafe impl Send for Image {}

/// The allocations one descriptor set element keeps resident, by object address: its buffer, texture or
/// acceleration structure, and the view when it binds one mip of a texture. Zero is no allocation.
pub(crate) type ElementPins = [usize; 2];

/// The `DescriptorSet` struct holds one frame sequence's copy of a descriptor set: the resources written to it and
/// the argument buffer every pipeline that declares its layout reads them from.
///
/// A write stores the resource, patches its entry in `words`, and pins what the entry names on every queue, see
/// [`queue::QueueResidency::pin`]. The set therefore keeps its own resources alive and resident, and a command that
/// binds it only has to keep the argument buffer: binding a set costs the same whatever its size.
pub(crate) struct DescriptorSet {
	pub(crate) layout: crate::resources::shader::DescriptorSetLayout,
	/// Advances with every write that changes the set, and whenever a resource it holds is replaced.
	pub(crate) version: u64,
	/// The resource of each array element, in layout order; see `DescriptorSetLayout::element_base`.
	pub(crate) descriptors: Vec<Option<Descriptor>>,
	/// The first argument ID of each layout resource; see [`argument_bases`].
	pub(crate) argument_bases: Box<[u32]>,
	/// The frame sequence this copy belongs to. Its swapchain entries name the surface that sequence renders into.
	pub(crate) sequence: u8,
	/// The argument buffer contents: one GPU address or resource ID per argument ID. Entries without a resource are
	/// zero.
	pub(crate) words: Vec<u64>,
	/// What each array element pins, in the order of `descriptors`.
	pins: Vec<ElementPins>,
	/// The single-mip texture views the set binds, by array element. Argument buffers do not retain them.
	texture_views: SmallVec<[(u32, Retained<ProtocolObject<dyn mtl::MTLTexture>>); 2]>,
	/// Swapchain-bound entries as `(word_index, element_index, swapchain, encoded_generation)`.
	///
	/// Refreshed lazily when a recording actually binds this set so drawable acquisition never touches idle sets or
	/// pins drawables onto compute queues.
	pub(crate) swapchain_elements: SmallVec<[(usize, u32, crate::resources::swapchain::SwapchainHandle, u64); 2]>,
	/// Reusable argument-buffer snapshots for this set. Keeping a small pre-resident ring avoids allocating a new
	/// `MTLBuffer` (and dirtying queue residency) when the set changes while an earlier command still reads the last
	/// snapshot.
	pub(crate) argument_buffers: SmallVec<[std::sync::Arc<ArgumentBufferSnapshot>; 3]>,
	/// Snapshot index and recording (`queue, serial`) that last retained it, so repeated binds in one recording skip
	/// retention.
	pub(crate) argument_buffer_reader: Option<(usize, graphics_hardware_interface::QueueHandle, u64)>,
	/// The set's resource uses, one entry for each way a pipeline uses the set.
	pub(crate) uses: Vec<SetUses>,
}

impl DescriptorSet {
	/// Creates the empty copy of a set for `layout` that the frame sequence `sequence` binds.
	pub(crate) fn new(layout: &crate::resources::shader::DescriptorSetLayout, sequence: u8) -> Self {
		let (argument_bases, argument_count) = argument_bases(layout);
		Self {
			layout: layout.clone(),
			version: 0,
			descriptors: vec![None; layout.element_count() as usize],
			argument_bases,
			sequence,
			words: vec![0; argument_count as usize],
			pins: vec![ElementPins::default(); layout.element_count() as usize],
			texture_views: SmallVec::new(),
			swapchain_elements: SmallVec::new(),
			argument_buffers: SmallVec::new(),
			argument_buffer_reader: None,
			uses: Vec::new(),
		}
	}

	/// Writes the argument-buffer entries of one array element from the resource the element holds, and makes that
	/// resource resident on `queues` in place of the one the entries named before.
	///
	/// Call it after the element's resource changes, or after the native object behind that resource is replaced.
	/// The caller advances [`Self::version`].
	pub(crate) fn encode_element(
		&mut self,
		resource_index: usize,
		array_element: u32,
		resources: ArgumentResources<'_>,
		queues: &mut [queue::StoredQueue],
	) {
		/// Names a Metal object as the allocation residency tracks.
		fn allocation<T: objc2::Message + 'static>(object: &T) -> &ProtocolObject<dyn mtl::MTLAllocation>
		where
			dyn mtl::MTLAllocation: objc2::runtime::ImplementedBy<T>,
		{
			ProtocolObject::from_ref(object)
		}

		let count = self.layout.resources()[resource_index].count();
		let element = self.layout.element_base(resource_index) + array_element;
		let word = (self.argument_bases[resource_index] + array_element) as usize;

		// A view belongs to the resource the element held before.
		self.texture_views.retain(|(viewed, _)| *viewed != element);
		self.swapchain_elements.retain(|(_, existing, _, _)| *existing != element);

		let mut pins = ElementPins::default();
		let mut pinned = 0;
		let mut pin = |allocation: &ProtocolObject<dyn mtl::MTLAllocation>| {
			for queue in queues.iter_mut() {
				queue.residency.pin(allocation);
			}
			pins[pinned] = std::ptr::from_ref(allocation).cast::<()>() as usize;
			pinned += 1;
		};
		// An input attachment reads the render pass's color attachment through `[[color(N)]]`, so its argument entry is
		// a placeholder that names no resource, and a memoryless attachment has no resource ID to encode anyway.
		let input_attachment =
			self.layout.resources()[resource_index].kind() == crate::resources::shader::ResourceKind::InputAttachment;
		match self.descriptors[element as usize].filter(|_| !input_attachment) {
			None => self.words[word] = 0,
			Some(Descriptor::Buffer { buffer, .. }) => {
				let buffer = resources.buffers.resource(buffer);
				self.words[word] = buffer.gpu_address;
				pin(allocation(&*buffer.buffer));
			}
			Some(Descriptor::Image {
				image,
				mip_level,
				array_layer,
				..
			}) => {
				let image = resources.images.resource(image);
				pin(allocation(&*image.texture));
				// A chosen mip or layer is a view of that subresource: a 2D view, or for a resource the shader declares as a
				// 2D array, such as a `StorageImageArray` bound to one mip of a cube, a 2D-array view of every layer.
				let array_view =
					self.layout.resources()[resource_index].texture_view() == crate::TextureViewTypes::Texture2DArray;
				self.words[word] = match (mip_level, array_layer) {
					(None, None) => resource_id(image.texture.gpuResourceID()),
					(mip_level, array_layer) => {
						let every_layer = array_view && array_layer.is_none();
						let layer = array_layer.unwrap_or(0);
						let layers = if every_layer {
							0..image.description.array_layers
						} else {
							layer..layer + 1
						};
						let view = command_buffer::texture_view(
							&image.texture,
							image.description.format,
							image.description.viewed_mip(mip_level.unwrap_or(0)),
							layers,
							every_layer,
						);
						let id = resource_id(view.gpuResourceID());
						pin(allocation(&*view));
						self.texture_views.push((element, view));
						id
					}
				};
			}
			Some(Descriptor::CombinedImageSampler { image, sampler, .. }) => {
				let image = resources.images.resource(image);
				pin(allocation(&*image.texture));
				self.words[word] = resource_id(image.texture.gpuResourceID());
				// A combined image sampler's samplers follow its textures.
				self.words[word + count as usize] = resource_id(resources.samplers[sampler.index() as usize].gpuResourceID());
			}
			Some(Descriptor::Sampler { sampler }) => {
				self.words[word] = resource_id(resources.samplers[sampler.index() as usize].gpuResourceID());
			}
			Some(Descriptor::TopLevelAccelerationStructure { handle, copy }) => {
				let structure = resources.acceleration_structures.top_level_copy(handle, copy);
				self.words[word] = resource_id(structure.gpuResourceID());
				pin(allocation(&**structure));
			}
			// Each frame sequence renders into the drawable it acquired, or into its own proxy image. Do not pin the
			// swapchain texture across every queue here: the recording that actually binds this set updates the word
			// lazily when `drawable_generation` advances and retains the texture on its own graphics queue only.
			Some(Descriptor::Swapchain { handle }) => {
				let swapchain = &resources.swapchains[handle.index() as usize];
				let sequence = self.sequence as usize;
				let texture = swapchain.direct_texture(sequence).or_else(|| {
					let image = swapchain.images[sequence]?;
					Some(resources.images.resource(image).texture.clone())
				});
				self.words[word] = texture.map_or(0, |texture| resource_id(texture.gpuResourceID()));
				self.swapchain_elements
					.push((word, element, handle, swapchain.drawable_generation[sequence]));
			}
		}

		// The new allocations were pinned first, so one the element keeps never stops being held in between.
		for address in std::mem::replace(&mut self.pins[element as usize], pins) {
			if address != 0 {
				for queue in queues.iter_mut() {
					queue.residency.unpin(address);
				}
			}
		}
	}

	/// Returns the resources written for the layout resource at `resource_index`, one per array element.
	pub(crate) fn resource_descriptors(&self, resource_index: usize) -> &[Option<Descriptor>] {
		let resource = self.layout.resources()[resource_index];
		let base = self.layout.element_base(resource_index) as usize;
		&self.descriptors[base..base + resource.count() as usize]
	}
}

/// The `ArgumentResources` struct lends a descriptor set the backend resources its argument-buffer entries name.
#[derive(Clone, Copy)]
pub(crate) struct ArgumentResources<'a> {
	pub(crate) buffers: &'a ResourceCollection<Buffer, graphics_hardware_interface::BaseBufferHandle, BufferHandle>,
	pub(crate) images: &'a ResourceCollection<Image, graphics_hardware_interface::BaseImageHandle, ImageHandle>,
	pub(crate) samplers: &'a [Retained<ProtocolObject<dyn mtl::MTLSamplerState>>],
	pub(crate) acceleration_structures: &'a super::acceleration_structures::AccelerationStructures,
	pub(crate) swapchains: &'a crate::resources::swapchain::Swapchains<Swapchain>,
}

/// Returns the 64-bit value Metal reads a texture, sampler, or acceleration structure from in an argument buffer.
pub(crate) fn resource_id(id: mtl::MTLResourceID) -> u64 {
	// SAFETY: `MTLResourceID` is a C struct with one 64-bit member, the value argument buffers store.
	unsafe { std::mem::transmute::<mtl::MTLResourceID, u64>(id) }
}

/// The `ArgumentBufferSnapshot` struct is one encoding of a descriptor set, which the commands that hold it keep
/// reading after the set changes.
pub(crate) struct ArgumentBufferSnapshot {
	/// The set version the buffer was encoded from.
	pub(crate) version: u64,
	pub(crate) buffer: Retained<ProtocolObject<dyn mtl::MTLBuffer>>,
	pub(crate) address: mtl::MTLGPUAddress,
}

/// The `Synchronizer` struct owns the Metal workloads associated with one GHI synchronization point.
///
/// A synchronizer with no pending workloads is signaled.
#[derive(Default)]
pub(crate) struct Synchronizer {
	workloads: SmallVec<[SubmittedBatch; 4]>,
}

impl Synchronizer {
	pub(crate) fn signal(&mut self, workload: SubmittedBatch) {
		self.workloads.push(workload);
	}

	/// Finishes every batch Metal already completed without blocking, and returns whether no batch is still running.
	///
	/// Panics with the first GPU error among the finished batches, after finishing all of them.
	pub(crate) fn poll(&mut self, queues: &mut [StoredQueue]) -> bool {
		let mut first_error = None;
		for workload in std::mem::take(&mut self.workloads) {
			// `Option::or` evaluates its argument first, so every finished batch is still finished.
			match workload.try_feedback() {
				Some(feedback) => first_error = first_error.or(workload.finish(feedback, queues)),
				None => self.workloads.push(workload),
			}
		}
		if let Some(error) = first_error {
			panic!("{error}");
		}
		self.workloads.is_empty()
	}

	/// Waits for every submitted batch, returns its commands to `queues` for reuse, and reports the first GPU error.
	pub(crate) fn wait(&mut self, queues: &mut [StoredQueue]) -> Option<String> {
		let mut first_error = None;
		for workload in self.workloads.drain(..) {
			first_error = first_error.or(workload.wait(queues));
		}
		first_error
	}
}

/// Capacity of [`PresentationState`]'s lock-free feedback ring (must be a power of two).
const PRESENTATION_FEEDBACK_CAPACITY: usize = 16;

/// Sentinel stored in [`PresentationSlot::latency_ns`] when Metal reports a dropped drawable (`presentedTime == 0`).
const DROPPED_PRESENTATION_LATENCY: u64 = u64::MAX;

/// One slot in the lock-free MPSC ring carrying asynchronous `addPresentedHandler` results back to the renderer.
struct PresentationSlot {
	/// Vyukov sequence counter coordinating concurrent Metal callback threads with the main-thread consumer.
	sequence: std::sync::atomic::AtomicU64,
	frame: std::sync::atomic::AtomicU64,
	/// Duration in nanoseconds, or [`DROPPED_PRESENTATION_LATENCY`] when the compositor skipped the drawable.
	latency_ns: std::sync::atomic::AtomicU64,
}

/// The `PresentationState` struct shares asynchronous presentation timestamps and frame latencies between Metal's
/// `addPresentedHandler` callback threads and the renderer's main thread without locks or per-frame allocations.
pub(crate) struct PresentationState {
	/// The `presentedTime` of the last drawable shown on screen, as `f64` bits. Zero means nothing was presented yet.
	pub last_presented_time: std::sync::atomic::AtomicU64,
	/// Set to `true` once the caller starts polling [`Context::presentation_feedback`], avoiding ring writes when unused.
	collecting: std::sync::atomic::AtomicBool,
	/// Producer write cursor (advanced atomically by Metal presentation callbacks).
	tail: std::sync::atomic::AtomicU64,
	/// Consumer read cursor (advanced by the main thread during `presentation_feedback`).
	head: std::sync::atomic::AtomicU64,
	slots: [PresentationSlot; PRESENTATION_FEEDBACK_CAPACITY],
}

impl PresentationState {
	/// Creates an empty presentation state with zeroed timestamps and an empty feedback ring.
	pub(crate) fn new() -> Self {
		Self {
			last_presented_time: std::sync::atomic::AtomicU64::new(0),
			collecting: std::sync::atomic::AtomicBool::new(false),
			tail: std::sync::atomic::AtomicU64::new(0),
			head: std::sync::atomic::AtomicU64::new(0),
			slots: std::array::from_fn(|index| PresentationSlot {
				sequence: std::sync::atomic::AtomicU64::new(index as u64),
				frame: std::sync::atomic::AtomicU64::new(0),
				latency_ns: std::sync::atomic::AtomicU64::new(0),
			}),
		}
	}

	/// Enables recording presentation latencies into the ring.
	pub(crate) fn enable_feedback(&self) {
		self.collecting.store(true, std::sync::atomic::Ordering::Release);
	}

	/// Records a Metal `addPresentedHandler` callback result without blocking or allocating.
	///
	/// If the bounded ring is full because the consumer stopped polling, the oldest unpolled entries stay intact and
	/// this entry is dropped so Metal's callback thread never stalls.
	pub(crate) fn record(&self, frame: u64, presented_time: f64, reserved_at: f64) {
		use std::sync::atomic::Ordering;
		if presented_time > 0.0 {
			self.last_presented_time.fetch_max(presented_time.to_bits(), Ordering::Release);
		}
		if !self.collecting.load(Ordering::Acquire) {
			return;
		}
		let encoded = if presented_time > 0.0 {
			std::time::Duration::try_from_secs_f64(presented_time - reserved_at)
				.ok()
				.and_then(|duration| u64::try_from(duration.as_nanos()).ok())
				.filter(|&ns| ns != DROPPED_PRESENTATION_LATENCY)
				.unwrap_or(DROPPED_PRESENTATION_LATENCY)
		} else {
			DROPPED_PRESENTATION_LATENCY
		};
		let mask = (PRESENTATION_FEEDBACK_CAPACITY - 1) as u64;
		let mut pos = self.tail.load(Ordering::Relaxed);
		loop {
			let slot = &self.slots[(pos & mask) as usize];
			let seq = slot.sequence.load(Ordering::Acquire);
			let diff = seq as i64 - pos as i64;
			if diff == 0 {
				match self
					.tail
					.compare_exchange_weak(pos, pos + 1, Ordering::Relaxed, Ordering::Relaxed)
				{
					Ok(_) => {
						slot.frame.store(frame, Ordering::Relaxed);
						slot.latency_ns.store(encoded, Ordering::Relaxed);
						slot.sequence.store(pos + 1, Ordering::Release);
						return;
					}
					Err(next) => pos = next,
				}
			} else if diff < 0 {
				return;
			} else {
				pos = self.tail.load(Ordering::Relaxed);
			}
		}
	}

	/// Pops the next recorded presentation feedback entry on the renderer thread without locking.
	pub(crate) fn pop_feedback(&self) -> Option<(u64, Option<std::time::Duration>)> {
		use std::sync::atomic::Ordering;
		let mask = (PRESENTATION_FEEDBACK_CAPACITY - 1) as u64;
		let pos = self.head.load(Ordering::Relaxed);
		let slot = &self.slots[(pos & mask) as usize];
		let seq = slot.sequence.load(Ordering::Acquire);
		if seq != pos + 1 {
			return None;
		}
		let frame = slot.frame.load(Ordering::Relaxed);
		let encoded = slot.latency_ns.load(Ordering::Relaxed);
		self.head.store(pos + 1, Ordering::Relaxed);
		slot.sequence
			.store(pos + PRESENTATION_FEEDBACK_CAPACITY as u64, Ordering::Release);
		let latency = (encoded != DROPPED_PRESENTATION_LATENCY).then(|| std::time::Duration::from_nanos(encoded));
		Some((frame, latency))
	}
}

pub(crate) struct Swapchain {
	pub layer: Retained<CAMetalLayer>,
	pub view: Retained<NSView>,
	/// Whether frames render directly into [`Self::drawables`] instead of [`Self::images`] when a drawable is acquired.
	///
	/// Each sequence keeps its own choice because a late-bound drawable can support storage writes
	/// while another sequence still uses its proxy.
	pub direct_drawable: [bool; MAX_FRAMES_IN_FLIGHT],
	/// The proxy image each frame sequence renders into when [`Self::direct_drawable`] is `false` or when an immediate
	/// window yields no drawable. A sequence gets its image the first time it falls back at a nonzero extent.
	pub images: [Option<ImageHandle>; MAX_FRAMES_IN_FLIGHT],
	pub uses: crate::Uses,
	pub extent: Extent,
	/// Host timestamp (`CACurrentMediaTime`) when each frame sequence reserved its swapchain slot after the GPU reuse
	/// wait, copied by value into the drawable's presented handler at presentation time.
	pub reserved_at: [f64; MAX_FRAMES_IN_FLIGHT],
	/// Lock-free presentation timestamps and feedback ring shared with Metal's `addPresentedHandler` callback threads.
	pub presentation: Arc<PresentationState>,
	/// The `last_presented_time` bits last converted to an `Instant`, with the result. Converting reads two clocks,
	/// so converting an unchanged presented time again would land on a slightly different instant.
	pub presented_instant: Option<(u64, std::time::Instant)>,
	/// The minimum time between presented frames; `None` presents on the next refresh. A display-linked swapchain
	/// keeps `None` here and holds frames apart through its link instead.
	pub present_interval: Option<std::time::Duration>,
	/// The display link that hands out this swapchain's drawables, for a display-synced swapchain. Without one, as for
	/// an immediate swapchain, drawables come from `nextDrawable` instead.
	pub display_link: Option<super::super::presentation::display_link::DisplayLink>,
	/// The drawable each frame sequence acquired for this frame: rendered into directly when [`Self::direct_drawable`]
	/// is `true`, or copied into at presentation otherwise.
	pub drawables: [Option<Retained<ProtocolObject<dyn CAMetalDrawable>>>; MAX_FRAMES_IN_FLIGHT],
	/// Monotonic generation per frame sequence, incremented whenever that sequence's active drawable or proxy image
	/// changes so bound descriptor sets can refresh their swapchain entries lazily.
	pub drawable_generation: [u64; MAX_FRAMES_IN_FLIGHT],
}

impl Swapchain {
	/// Returns the texture of the drawable frame sequence `sequence` renders into directly, or `None` when it renders
	/// into its proxy image. Attachments and descriptor entries both ask here, so they name the same surface.
	pub(crate) fn direct_texture(&self, sequence: usize) -> Option<Retained<ProtocolObject<dyn mtl::MTLTexture>>> {
		self.drawables[sequence]
			.as_ref()
			.filter(|_| self.direct_drawable[sequence])
			.map(|drawable| drawable.texture())
	}
}

#[cfg(test)]
mod tests {
	use std::sync::atomic::Ordering;
	use std::time::Duration;

	use super::{PRESENTATION_FEEDBACK_CAPACITY, PresentationState};

	#[test]
	fn presentation_state_ring_records_shown_dropped_and_drops_overflow_without_blocking() {
		let state = PresentationState::new();
		// Before enabling feedback, only `last_presented_time` updates.
		state.record(1, 10.0, 9.95);
		assert_eq!(f64::from_bits(state.last_presented_time.load(Ordering::Acquire)), 10.0);
		assert_eq!(state.pop_feedback(), None);

		state.enable_feedback();
		state.record(2, 10.050, 10.000);
		state.record(3, 0.0, 10.016);
		// Out-of-order older presented time never moves `last_presented_time` backward.
		state.record(4, 10.020, 10.000);
		assert_eq!(f64::from_bits(state.last_presented_time.load(Ordering::Acquire)), 10.050);

		let (frame, latency) = state.pop_feedback().unwrap();
		assert_eq!(frame, 2);
		assert_eq!(latency.unwrap().as_millis(), 50);
		assert_eq!(state.pop_feedback(), Some((3, None)));
		let (frame, latency) = state.pop_feedback().unwrap();
		assert_eq!(frame, 4);
		assert_eq!(latency.unwrap().as_millis(), 20);
		assert_eq!(state.pop_feedback(), None);

		// Overflow past ring capacity drops new entries rather than blocking producers.
		for frame in 0..(PRESENTATION_FEEDBACK_CAPACITY as u64 + 4) {
			state.record(100 + frame, 20.0 + frame as f64 * 0.016, 20.0 + frame as f64 * 0.016 - 0.010);
		}
		let drained: Vec<_> = std::iter::from_fn(|| state.pop_feedback()).collect();
		assert_eq!(drained.len(), PRESENTATION_FEEDBACK_CAPACITY);
		assert_eq!(drained.first().unwrap().0, 100);
		assert_eq!(drained.last().unwrap().0, 100 + PRESENTATION_FEEDBACK_CAPACITY as u64 - 1);
	}

	#[test]
	fn presentation_state_ring_accepts_concurrent_producers() {
		let state = PresentationState::new();
		state.enable_feedback();
		std::thread::scope(|scope| {
			for worker in 0..4u64 {
				let state = &state;
				scope.spawn(move || {
					for i in 0..4u64 {
						let frame = worker * 10 + i;
						state.record(frame, 5.0 + (frame as f64) * 0.001, 5.0);
					}
				});
			}
		});
		let mut frames: Vec<_> = std::iter::from_fn(|| state.pop_feedback())
			.map(|(frame, latency)| {
				assert!(latency.is_some_and(|d| d <= Duration::from_secs(1)));
				frame
			})
			.collect();
		frames.sort_unstable();
		assert_eq!(frames.len(), PRESENTATION_FEEDBACK_CAPACITY);
	}
}
