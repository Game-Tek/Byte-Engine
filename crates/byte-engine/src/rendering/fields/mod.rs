//! Vector fields the application drives and shaders read by name.
//!
//! A field is a 2D or 3D grid of vectors in a box of the world, such as wind over a meadow. Create a [`VectorField`]
//! with a [`crate::simulation::space::Transform`] through the world, and fill it with [`SetVectorFieldTexels`] or name
//! the compute pipeline that updates it each frame with [`VectorField::updated_by`]. The renderer keeps every field in
//! its [`Fields`], which it lends to scene pipelines: a material graph reads a field with a `field` node, and a
//! pipeline's shader takes the `Fields` layer and calls `field_vector` with the slot [`Fields::slot`] gives the field's
//! name. See [vector fields](/docs/reference/rendering/vector-fields).

mod field;
mod shader_data;
mod slots;
#[cfg(test)]
mod tests;

pub use field::{SetVectorFieldTexels, VectorField};
use ghi::context::ContextCreate as _;
use ghi::submission::command_buffer::{CommonCommandBufferMode as _, TransferRecording as _};
use ghi::submission::frame::Frame as _;
use shader_data::{FieldRecord, FieldTable, FieldUpdateData};
pub use slots::{FieldKind, MAX_FIELDS, MAX_FIELDS_PER_KIND};
use slots::{SlotError, Slots};
use utils::Extent;

use crate::core::messaging::listener::{DefaultListener, Listener as _};
use crate::core::messaging::message::DeleteMessage;
use crate::core::messaging::message_bus::MessageScope;
use crate::core::{factory::CreateMessage, handle::Handle};
use crate::rendering::render_pass::{RenderPassReturn, allocate_render_command, simple_compute};
use crate::rendering::shaders::set_layout::{Resource, SetBinder};
use crate::rendering::{PipelineManagerClient, ShownTransforms};
use crate::simulation::space::Transform;
use crate::simulation::time::MediaTime;

/// The format of every field image: the vector in the first three channels, and a value of the application's own in
/// the fourth.
const FIELD_FORMAT: ghi::Formats = ghi::Formats::RGBA16F;

/// The reference page that specifies vector fields.
const FIELDS_DOCS_PATH: &str = "reference/rendering/vector-fields";

/// The longest step an update shader is told, in seconds, so a stall doesn't arrive as one huge step.
const LONGEST_STEP: f32 = 0.1;

/// Maximum texels in one vector field (64M texels = 512 MiB in `RGBA16F`), guarding against unbounded GPU/staging
/// allocations or integer overflow from extreme 3D extents.
const MAX_FIELD_TEXELS: usize = 64 * 1024 * 1024;

/// Validates `extent` for a vector field and returns its total texel count when non-empty, within
/// [`MAX_FIELD_TEXELS`], and representable by [`ghi::ImageCopyLayout::new`].
pub(crate) fn validated_field_texel_count(extent: Extent) -> Option<usize> {
	let (width, height, depth) = extent.as_tuple();
	if width == 0 || height == 0 {
		return None;
	}
	let depth = depth.max(1);
	let normalized = Extent::cube(width, height, depth);
	let texels = (width as usize)
		.checked_mul(height as usize)?
		.checked_mul(depth as usize)?;
	if texels > MAX_FIELD_TEXELS {
		return None;
	}
	ghi::ImageCopyLayout::new(FIELD_FORMAT, normalized, depth as usize)?;
	Some(texels)
}

/// The state of the compute pipeline that updates one field.
struct Update {
	/// The pipeline's asset ID, to tell a field published again with the same pipeline from one that changed it.
	pipeline: String,
	pass: simple_compute::Pass,
	/// What the shader is told, one copy per frame in flight.
	data: ghi::BufferHandle<FieldUpdateData>,
	inputs: [[f32; 4]; 4],
}

/// One live field's GPU state.
struct Live {
	extent: Extent,
	/// One image for a field the CPU fills. A field a shader updates has a copy per frame in flight, so the shader
	/// reads last frame's copy while it writes this frame's; every frame then writes the whole current copy.
	image: ghi::ImageHandle,
	box_to_world: math::Matrix,
	update: Option<Update>,
	/// Where texels the CPU sent wait for the copy into the image, one copy per frame in flight. `None` until the
	/// application first sends texels, so a field a shader drives pays for none.
	staging: Option<ghi::BufferHandle<[u8]>>,
	/// The texels to upload this frame.
	#[expect(
		clippy::disallowed_types,
		reason = "Texels arrive shared in a `SetVectorFieldTexels` message; see its `texels` field."
	)]
	pending: Option<std::sync::Arc<[[f32; 4]]>>,
	/// Whether the image still holds what it was created with, which is undefined, and must be cleared.
	fresh: bool,
}

/// The `Fields` struct holds every [`VectorField`] of the world for the shaders that read them, so a scene pipeline or a
/// render pass can find a field by name without knowing who drives it.
///
/// The renderer owns it and lends it to [`crate::rendering::pipelines::pipeline_manager::PipelineManager::prepare`].
/// To read a field in a shader of your own, take the `Fields` layer of
/// `::byte_engine::rendering::layouts::fields` in the shader, create a set from the pipeline's layout, fill it with
/// [`Self::write`], pass the shader the slot [`Self::slot`] returns, and call `field_vector` with it. Resolve the name
/// and write the set again whenever [`Self::generation`] changes.
pub struct Fields {
	slots: Slots,
	live: [Option<Live>; MAX_FIELDS],
	records: FieldTable,
	table: ghi::BufferHandle<FieldTable>,
	pipeline_manager: PipelineManagerClient,
	/// Reads `previous` in update shaders: linear, clamped to the edge.
	sampler: ghi::SamplerHandle,
	/// The frame time of the last prepare, to tell update shaders how long a step is.
	last_time: Option<MediaTime>,
	/// See [`Self::changed`].
	changed: bool,
	creations: DefaultListener<CreateMessage<VectorField>>,
	texels: DefaultListener<SetVectorFieldTexels>,
	deletions: DefaultListener<DeleteMessage>,
}

impl Fields {
	/// Creates the field table, and subscribes to the fields `world` creates.
	pub(crate) fn new(
		context: &mut ghi::implementation::Context,
		world: &MessageScope,
		pipeline_manager: PipelineManagerClient,
	) -> Self {
		let table = context.build_buffer(
			ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
				.name("Field Table")
				.host_access(ghi::HostAccess::Write)
				.copies(ghi::Copies::PerFrame),
		);

		Self {
			slots: Slots::default(),
			live: [const { None }; MAX_FIELDS],
			records: bytemuck::Zeroable::zeroed(),
			table,
			pipeline_manager,
			sampler: context
				.build_sampler(ghi::resources::sampler::Builder::new().addressing_mode(ghi::SamplerAddressingModes::Clamp)),
			last_time: None,
			changed: false,
			creations: world.factory::<VectorField>().listener(),
			texels: world.channel::<SetVectorFieldTexels>().listener(),
			deletions: world.channel::<DeleteMessage>().listener(),
		}
	}

	/// Returns the slot of the field named `name`, to pass to `field_vector` in a shader, or `None` while no field has
	/// that name. A shader given `u32::MAX` instead reads zero.
	pub fn slot(&self, name: &str) -> Option<u32> {
		self.slots.slot(name)
	}

	/// Returns a number that changes whenever a field is created or removed, which is when a stored slot or image can
	/// be stale.
	pub fn generation(&self) -> u64 {
		self.slots.generation()
	}

	/// Whether the frame being prepared moved a field or gave one new contents, which changes every scene that reads it.
	pub(crate) fn changed(&self) -> bool {
		self.changed
	}

	/// Binds the table and every live field's image to a set of the `Fields` layer, through `set`.
	///
	/// Call it once the set is created, and again whenever [`Self::generation`] changes. Create the set from the layout
	/// [`PipelineManagerClient::layout`] returns for the pipeline that reads the fields.
	pub fn write(&self, frame: &mut ghi::implementation::Frame, set: SetBinder<'_>) {
		frame.write(&[set.buffer("field_table", self.table)]);
		for (slot, image) in self.images() {
			let array = match FieldKind::of_slot(slot) {
				FieldKind::Plane => "fields_2d",
				FieldKind::Volume => "fields_3d",
			};
			frame.write(&[set.texture_element(array, image, FieldKind::image_index(slot))]);
		}
	}

	/// Returns the buffer that holds the field table, for a layer of another set that declares it too.
	pub(crate) fn table(&self) -> ghi::BufferHandle<FieldTable> {
		self.table
	}

	/// Returns every live field's slot and image, for a layer of another set that declares the image arrays too.
	/// [`FieldKind::of_slot`] and [`FieldKind::image_index`] say which array and element a slot's image belongs in.
	pub(crate) fn images(&self) -> impl Iterator<Item = (u32, ghi::ImageHandle)> + '_ {
		(0..)
			.zip(&self.live)
			.filter_map(|(slot, live)| Some((slot, live.as_ref()?.image)))
	}

	/// Applies the creations, texels, and deletions published since the last frame, moves fields with their
	/// transforms, and uploads the table. Returns the commands that bring the images up to date, by upload or by
	/// update shader, which the frame must record before any command that reads a field. `time` is the frame's time.
	pub(crate) fn prepare<'a>(
		&mut self,
		frame: &mut ghi::implementation::Frame,
		transforms: &ShownTransforms,
		time: MediaTime,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		self.adopt_deletions();
		self.adopt_creations(frame, transforms);
		self.adopt_texels();
		self.changed = false;
		if self.live.iter().any(Option::is_some) {
			for (handle, transform) in transforms.changed() {
				if let Some(slot) = self.slots.slot_of(*handle)
					&& let Some(live) = &mut self.live[slot as usize]
				{
					live.box_to_world = transform.get_matrix();
					self.records.fields[slot as usize] = FieldRecord::bound(live.box_to_world);
					self.changed = true;
				}
			}
		}
		// Each frame in flight has its own copy of the table, so every frame writes all of it.
		*frame.map(self.table) = self.records;

		let delta_time = self.last_time.map_or(0.0, |last| {
			(time.as_seconds_f32() - last.as_seconds_f32()).clamp(0.0, LONGEST_STEP)
		});
		self.last_time = Some(time);

		let mut clears = bumpalo::collections::Vec::new_in(frame_allocator);
		let mut copies = bumpalo::collections::Vec::new_in(frame_allocator);
		let mut updates = bumpalo::collections::Vec::new_in(frame_allocator);
		for live in self.live.iter_mut().flatten() {
			let fresh = std::mem::take(&mut live.fresh);
			let clear = (live.image.into(), ghi::ClearValue::Color(utils::RGBA::transparent()));
			let Some(update) = &mut live.update else {
				// The CPU fills this field's one image, which keeps what it holds between uploads.
				if let Some(texels) = live.pending.take() {
					copies.push(stage_texels(frame, live, &texels));
				} else if fresh {
					clears.push(clear);
				}
				continue;
			};
			// This frame's copy holds what an older frame wrote, so every branch below writes all of it.
			let ready = update.pass.ready(frame);
			// Texels the application sent stand in for the update. Until the pipeline is ready they are kept and
			// uploaded again each frame, which is how the field holds them across its copies.
			let texels = if ready.is_some() {
				live.pending.take()
			} else {
				live.pending.clone()
			};
			if let Some(texels) = texels {
				copies.push(stage_texels(frame, live, &texels));
			} else if let (Some(ready), false) = (ready, fresh) {
				*frame.map(update.data) = FieldUpdateData {
					box_to_world: live.box_to_world.into(),
					extent: live.extent.as_tuple().into(),
					time: time.as_seconds_f32(),
					delta_time,
					_padding: [0; 3],
					inputs: update.inputs,
				};
				updates.push((ready, live.extent));
			} else {
				// No pipeline yet, or no last frame for it to read: the field is zero.
				clears.push(clear);
			}
		}
		if clears.is_empty() && copies.is_empty() && updates.is_empty() {
			return None;
		}
		self.changed = true;
		let (clears, copies, updates) = (clears.into_bump_slice(), copies.into_bump_slice(), updates.into_bump_slice());
		Some(allocate_render_command(frame_allocator, move |c| {
			c.region(
				|label| label.write_str("Fields"),
				|c| {
					if !clears.is_empty() {
						c.clear_images(clears);
					}
					if !copies.is_empty() {
						c.copy_buffer_to_images(copies);
					}
					for (update, extent) in updates {
						update.record(c, *extent);
					}
				},
			);
		}))
	}

	/// Frees the slots of deleted fields. Their images stay allocated: the GHI destroys no image yet; see `todo.md`.
	fn adopt_deletions(&mut self) {
		while let Some(message) = self.deletions.read() {
			self.remove(message.into_handle());
		}
	}

	fn remove(&mut self, handle: Handle) {
		if let Some(slot) = self.slots.release(handle) {
			self.live[slot as usize] = None;
			self.records.fields[slot as usize] = FieldRecord::default();
		}
	}

	/// Gives new fields a slot and an image. A field published again under its handle is replaced when its name,
	/// extent, or update pipeline changed, and otherwise keeps what it holds and takes the new inputs.
	fn adopt_creations(&mut self, frame: &mut ghi::implementation::Frame, transforms: &ShownTransforms) {
		while let Some(message) = self.creations.read() {
			let handle = message.handle();
			let field = message.into_data();
			// A two-dimensional extent has no depth; the field it describes is one texel deep.
			let extent = Extent::cube(field.extent().width(), field.extent().height(), field.extent().depth().max(1));
			if let Some(slot) = self.slots.slot_of(handle) {
				let same_name = self.slots.slot(field.name()) == Some(slot);
				if let Some(live) = self.live[slot as usize].as_mut().filter(|live| {
					same_name
						&& live.extent == extent
						&& live.update.as_ref().map(|update| update.pipeline.as_str()) == field.update()
				}) {
					if let Some(update) = &mut live.update {
						update.inputs = field.inputs();
					}
					continue;
				}
				self.remove(handle);
			}

			if extent.width() == 0 || extent.height() == 0 {
				log::error!(
					"Vector field '{}' was not created: its extent has no texels. The most likely cause is an extent built from a size that was not known yet. Give it at least one texel along its width and its height. See {}.",
					field.name(),
					utils::online_docs_url(FIELDS_DOCS_PATH),
				);
				continue;
			}
			if validated_field_texel_count(extent).is_none() {
				log::error!(
					"Vector field '{}' was not created: its extent {:?} exceeds the {MAX_FIELD_TEXELS}-texel limit or overflows staging layout. The most likely cause is a huge 3D extent. Reduce the field's width, height, or depth so width * height * depth <= {MAX_FIELD_TEXELS}. See {}.",
					field.name(),
					extent,
					utils::online_docs_url(FIELDS_DOCS_PATH),
				);
				continue;
			}
			let kind = FieldKind::of(extent);
			let slot = match self.slots.take(handle, field.name(), kind) {
				Ok(slot) => slot,
				Err(SlotError::NameTaken) => {
					log::error!(
						"Vector field '{}' was not created: another field has that name. The most likely cause is a field created twice, or two systems that chose the same name. Delete the first field or give this one another name. See {}.",
						field.name(),
						utils::online_docs_url(FIELDS_DOCS_PATH),
					);
					continue;
				}
				Err(SlotError::Full) => {
					log::error!(
						"Vector field '{}' was not created: all {MAX_FIELDS_PER_KIND} fields of its shape exist already. The most likely cause is fields that were never deleted. Delete the fields nothing reads any more. See {}.",
						field.name(),
						utils::online_docs_url(FIELDS_DOCS_PATH),
					);
					continue;
				}
			};

			let mut uses = ghi::Uses::Image | ghi::Uses::TransferDestination | ghi::Uses::Clear;
			let mut copies = ghi::Copies::One;
			if field.update().is_some() {
				uses |= ghi::Uses::Storage;
				copies = ghi::Copies::PerFrame;
			}
			let image = frame.build_image(
				ghi::resources::image::Builder::new(FIELD_FORMAT, uses)
					.name(field.name())
					.extent(match kind {
						FieldKind::Plane => Extent::rectangle(extent.width(), extent.height()),
						FieldKind::Volume => extent,
					})
					.copies(copies),
			);
			let update = field.update().map(|pipeline| {
				let data = frame.build_buffer(
					ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
						.name("Field Update")
						.host_access(ghi::HostAccess::Write)
						.copies(ghi::Copies::PerFrame),
				);
				// The shader names these three descriptors; see the reference's update shaders.
				let pass = simple_compute::Pipeline::compile(&self.pipeline_manager, "Field Update", pipeline).bind(
					"Field Update",
					&[
						Resource::buffer("update", data),
						Resource::previous_frame("previous", image, self.sampler),
						Resource::image("field", image),
					],
				);
				Update {
					pipeline: pipeline.to_string(),
					pass,
					data,
					inputs: field.inputs(),
				}
			});
			let box_to_world = transforms
				.get(handle)
				.map_or_else(math::Matrix::identity, Transform::get_matrix);
			self.live[slot as usize] = Some(Live {
				extent,
				image,
				box_to_world,
				update,
				staging: None,
				pending: None,
				fresh: true,
			});
			self.records.fields[slot as usize] = FieldRecord::bound(box_to_world);
		}
	}

	/// Keeps the newest texels sent to each field for this frame's upload.
	fn adopt_texels(&mut self) {
		while let Some(message) = self.texels.read() {
			let Some(live) = self
				.slots
				.slot_of(message.field())
				.and_then(|slot| self.live[slot as usize].as_mut())
			else {
				log::warn!(
					"Vector field texels were left out: their handle names no field. The most likely cause is texels sent on another scope than the field was created on, or after the field was deleted. Send them on the scope that created the field, with the handle it returned. See {}.",
					utils::online_docs_url(FIELDS_DOCS_PATH),
				);
				continue;
			};
			let (width, height, depth) = live.extent.as_tuple();
			let Some(expected) = (width as usize)
				.checked_mul(height as usize)
				.and_then(|area| area.checked_mul(depth.max(1) as usize))
			else {
				log::warn!(
					"Vector field texels were left out: the field extent {width} x {height} x {depth} overflowed texel count. The most likely cause is an invalid field extent. Recreate the field with smaller dimensions. See {}.",
					utils::online_docs_url(FIELDS_DOCS_PATH),
				);
				continue;
			};
			if message.texels().len() != expected {
				log::warn!(
					"Vector field texels were left out: the message holds {} texels and the field has {expected}. The most likely cause is texels computed for another extent. Send one texel for each of the field's {width} x {height} x {depth} texels. See {}.",
					message.texels().len(),
					utils::online_docs_url(FIELDS_DOCS_PATH),
				);
				continue;
			}
			live.pending = Some(message.into_texels());
		}
	}
}

/// Writes `texels` as half floats into this frame's copy of the field's staging buffer, and returns the copy from it
/// into the field's image.
fn stage_texels(
	frame: &mut ghi::implementation::Frame,
	live: &mut Live,
	texels: &[[f32; 4]],
) -> ghi::BufferImageCopyDescriptor {
	let layout = ghi::ImageCopyLayout::new(FIELD_FORMAT, live.extent, live.extent.depth().max(1) as usize)
		.expect("Vector field layout overflowed. The most likely cause is an extent too large to address.");
	let staging = *live.staging.get_or_insert_with(|| {
		frame.build_buffer::<[u8]>(
			ghi::resources::buffer::Builder::new(ghi::Uses::TransferSource)
				.name("Field Staging")
				.host_access(ghi::HostAccess::Write)
				.copies(ghi::Copies::PerFrame)
				.length(layout.padded_size),
		)
	});
	let width = live.extent.width() as usize;
	let rows = frame.map(staging)[..layout.padded_size].chunks_exact_mut(layout.padded_bytes_per_row);
	// Slices follow each other without padding between them, so every staged row follows the previous one.
	for (row, texels) in rows.zip(texels.chunks_exact(width)) {
		let row: &mut [[f16; 4]] = bytemuck::cast_slice_mut(&mut row[..layout.compact_bytes_per_row]);
		for (staged, texel) in row.iter_mut().zip(texels) {
			*staged = texel.map(|component| component as f16);
		}
	}
	layout.copy(staging.into(), 0, live.image.into(), 0)
}
