//! The slots the VM finds a program's resources at, and the values of a stage's interface.

/// The `ResourceSlot` struct provides a stable lookup key for host resources and VM interface resources.
///
/// A host resource is one descriptor of one of the program's descriptor sets: the set's position and the descriptor's
/// index among the set's densely stored descriptors, which [`crate::Placement`] gives for a binding. Element `i` of an
/// array binding is the descriptor `i` after its first one. Bind resources with
/// [`crate::vm::DescriptorBindings`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResourceSlot {
	set: u32,
	slot: u32,
	// The kind keeps internal VM namespaces distinct from host resources that use the same numeric slot.
	kind: ResourceSlotKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum ResourceSlotKind {
	Resource,
	PushConstant,
	DynamicResource,
	/// The image a tile stage writes as its output at a location.
	Output,
}

impl ResourceSlot {
	/// Names descriptor `slot` of the program's first descriptor set, the only one of a program without layers.
	pub const fn new(slot: u32) -> Self {
		Self::in_set(0, slot)
	}

	/// Names descriptor `slot` of the descriptor set at position `set`.
	pub const fn in_set(set: u32, slot: u32) -> Self {
		Self {
			set,
			slot,
			kind: ResourceSlotKind::Resource,
		}
	}

	/// Names the first descriptor of a placed binding.
	pub(super) const fn placed(placement: crate::Placement) -> Self {
		Self::in_set(placement.set, placement.resource)
	}

	/// Returns the position of the descriptor set that holds the resource.
	pub const fn set(&self) -> u32 {
		self.set
	}

	/// Returns the index of the descriptor within its set.
	pub const fn slot(&self) -> u32 {
		self.slot
	}

	/// Names the descriptor `offset` places after this one in the same set, such as element `offset` of an array.
	pub const fn offset(self, offset: u32) -> Self {
		Self {
			slot: self.slot + offset,
			..self
		}
	}

	const fn virtual_slot(slot: u32, kind: ResourceSlotKind) -> Self {
		Self { set: 0, slot, kind }
	}

	pub(super) const fn is_dynamic_resource(&self) -> bool {
		matches!(self.kind, ResourceSlotKind::DynamicResource)
	}
}

pub(super) const PUSH_CONSTANT_SLOT: ResourceSlot = ResourceSlot::virtual_slot(0, ResourceSlotKind::PushConstant);

/// Returns the slot a tile stage's output image at `location` is bound at.
pub(super) const fn output_slot(location: u8) -> ResourceSlot {
	ResourceSlot::virtual_slot(location as u32, ResourceSlotKind::Output)
}

/// The `StageValue` enum names one value of a stage's interface: an input the host sets before a run, or an output
/// the run writes. [`DescriptorBindings`](super::DescriptorBindings) keeps their values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StageValue {
	/// The input at a location.
	Input(u8),
	/// The output at a location.
	Output(u8),
	VertexIndex,
	InstanceIndex,
	PrimitiveIndex,
	/// The position a vertex stage returns.
	Position,
	/// The render target array layer a vertex stage returns.
	RenderTargetArrayIndex,
	/// The depth a fragment stage returns in place of the rasterized one.
	FragmentDepth,
}

impl StageValue {
	/// Describes the value in an error, as a test names it.
	pub(super) fn describe(self) -> String {
		match self {
			StageValue::Input(location) => format!("input {location}"),
			StageValue::Output(location) => format!("output {location}"),
			StageValue::VertexIndex => "vertex_index".to_string(),
			StageValue::InstanceIndex => "instance_index".to_string(),
			StageValue::PrimitiveIndex => "primitive_index".to_string(),
			StageValue::Position => "position".to_string(),
			StageValue::RenderTargetArrayIndex => "render_target_array_index".to_string(),
			StageValue::FragmentDepth => "depth".to_string(),
		}
	}
}

pub(super) fn dynamic_resource_slot(register: usize) -> ResourceSlot {
	ResourceSlot::virtual_slot(
		u32::try_from(register).expect(
			"Invalid VM resource register. The most likely cause is that compilation produced more registers than the flat slot representation can address.",
		),
		ResourceSlotKind::DynamicResource,
	)
}
