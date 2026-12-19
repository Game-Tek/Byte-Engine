use utils::Extent;

use crate::core::{Entity, handle::Handle};

/// The `VectorField` struct puts a named grid of vectors in the world for shaders to read, such as wind that bends
/// grass or a current that pushes foam, so application code decides what the field holds from frame to frame.
///
/// Create one through [`crate::core::factory::Creator::create`] together with a
/// [`crate::simulation::space::Transform`]. The transform places the field's box, which is the cube from -0.5 to 0.5
/// before the transform applies, so its scale is the box's size. A field whose extent is one texel deep spans the box
/// along x and z, its width along x and its height along z, and is constant along y. Delete the handle to remove the
/// field.
///
/// A new field holds zero everywhere. Next, fill it from the CPU with [`SetVectorFieldTexels`], or name a compute
/// pipeline with [`Self::updated_by`] for the engine to run over it each frame. Read it from a material graph with a
/// `field` node or from a pass shader through [`super::Fields`]. See
/// [vector fields](/docs/reference/rendering/vector-fields).
///
/// ```
/// # use byte_engine::rendering::VectorField;
/// let wind = VectorField::new("wind", utils::Extent::cube(64, 16, 64)).updated_by("shaders/wind.pipeline");
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct VectorField {
	name: String,
	extent: Extent,
	update: Option<String>,
	inputs: [[f32; 4]; 4],
}

impl VectorField {
	/// Describes a field shaders find as `name`, with `extent` texels along the box's x, y, and z axes, or along x and
	/// z when the extent is one texel deep.
	pub fn new(name: impl Into<String>, extent: Extent) -> Self {
		Self {
			name: name.into(),
			extent,
			update: None,
			inputs: [[0.0; 4]; 4],
		}
	}

	/// Has the engine run the compute pipeline `pipeline` over the field once a frame, before anything reads the
	/// field. Its shader reads last frame's field and writes this frame's; see
	/// [update shaders](/docs/reference/rendering/vector-fields#update-shaders) for the descriptors it declares.
	///
	/// Next, steer the shader with [`Self::with_inputs`].
	pub fn updated_by(mut self, pipeline: impl Into<String>) -> Self {
		self.update = Some(pipeline.into());
		self
	}

	/// Gives the update shader four vectors to read as `update.inputs`, such as a wind direction and a gust strength.
	///
	/// To change them later, publish the field again under its handle with
	/// [`crate::core::factory::Factory::derive`]: a field whose name, extent, and pipeline are unchanged keeps what it
	/// holds and takes the new inputs.
	pub fn with_inputs(mut self, inputs: [[f32; 4]; 4]) -> Self {
		self.inputs = inputs;
		self
	}

	/// The name shaders find the field by.
	pub fn name(&self) -> &str {
		&self.name
	}

	/// How many texels the field has along each axis of its box.
	pub fn extent(&self) -> Extent {
		self.extent
	}

	/// The compute pipeline that updates the field each frame, if it has one.
	pub fn update(&self) -> Option<&str> {
		self.update.as_deref()
	}

	/// The vectors the update shader reads as `update.inputs`.
	pub fn inputs(&self) -> [[f32; 4]; 4] {
		self.inputs
	}
}

impl Entity for VectorField {}

/// The `SetVectorFieldTexels` struct replaces everything a [`VectorField`] holds with values the application computed
/// on the CPU, such as a wind solve that runs with the simulation.
///
/// Send it on the channel of the scope the field was created on, with the handle the field was created with. Shaders
/// read the new texels from the next frame the renderer draws. A message with the wrong number of texels, or for a
/// handle that names no field, is logged and left out.
#[derive(Debug, Clone, PartialEq)]
pub struct SetVectorFieldTexels {
	field: Handle,
	#[expect(
		clippy::disallowed_types,
		reason = "The message bus clones a message for every listener that reads it, so owned texels would be copied, megabytes a frame. The sender and each reader hold them at once, so no one of them can own them."
	)]
	texels: std::sync::Arc<[[f32; 4]]>,
}

impl SetVectorFieldTexels {
	/// Fills the field created with `field` from `texels`: one per texel of the field's extent, in rows of its width,
	/// one row after another up its height, one slice after another through its depth. Each texel is the vector in
	/// its first three components and a value of the application's own in the fourth. The field stores them as half
	/// floats.
	///
	/// The texels are shared, not copied: keep a clone of the `Arc` to write the next frame's values into once the
	/// renderer let go of this one, with [`std::sync::Arc::get_mut`].
	#[expect(
		clippy::disallowed_types,
		reason = "See the `texels` field: the message bus clones messages, so the payload is shared."
	)]
	pub fn new(field: Handle, texels: impl Into<std::sync::Arc<[[f32; 4]]>>) -> Self {
		Self {
			field,
			texels: texels.into(),
		}
	}

	/// The handle the field was created with.
	pub fn field(&self) -> Handle {
		self.field
	}

	/// The texels the field takes.
	pub fn texels(&self) -> &[[f32; 4]] {
		&self.texels
	}

	/// Gives up the message for its texels, still shared with the sender.
	#[expect(clippy::disallowed_types, reason = "See the `texels` field.")]
	pub(crate) fn into_texels(self) -> std::sync::Arc<[[f32; 4]]> {
		self.texels
	}
}
