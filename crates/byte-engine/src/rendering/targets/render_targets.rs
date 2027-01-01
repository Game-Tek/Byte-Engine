//! The render targets each sink's graph creates, which render pass builders write and the renderer records.

use std::ops::RangeInclusive;

use ghi::context::ContextCreate as _;
use smallvec::SmallVec;
use utils::Extent;
use utils::RGBA;

/// The most render targets one sink may hold, which sizes [`TargetSet`].
pub(crate) const MAX_TARGETS_PER_SINK: usize = 256;

/// Per-sink render target identifier for querying whether enabled passes read a target via `Sink::reads`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetId(u8);

impl TargetId {
	/// Names the target that is `ordinal`-th among its sink's, which is below [`MAX_TARGETS_PER_SINK`].
	pub(crate) fn new(ordinal: usize) -> Self {
		Self(ordinal as u8)
	}
}

/// Bitset of one sink's render targets (e.g. targets read by enabled passes this frame).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TargetSet([u64; MAX_TARGETS_PER_SINK / 64]);

impl TargetSet {
	/// Adds `target` to the set.
	pub(crate) fn insert(&mut self, target: TargetId) {
		let bit = target.0 as usize;
		self.0[bit / 64] |= 1 << (bit % 64);
	}

	/// Returns whether the set holds `target`.
	pub fn contains(&self, target: TargetId) -> bool {
		let bit = target.0 as usize;
		self.0[bit / 64] & (1 << (bit % 64)) != 0
	}

	/// Returns the targets either set holds.
	pub(crate) fn union(self, other: Self) -> Self {
		Self(std::array::from_fn(|word| self.0[word] | other.0[word]))
	}
}

/// Step in a sink's frame; variant order matches recording order (scenes, passes, presentation, overlays, debug views).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum RenderNode {
	/// A scene pipeline manager, by registration index.
	Scene(usize),
	/// A post-scene render pass, by registration index.
	Pass(usize),
	/// The copy that presents scene color when no post-scene pass writes the swapchain.
	Presentation,
	/// Post-scene overlay drawing over the sink's final target, by registration index.
	Over(usize),
	/// The pass that tiles the shown debug views over the presented image; see `crate::rendering::debug::debug_views`.
	DebugView,
}

impl RenderNode {
	/// Reports whether the node is an overlay that draws over its sink's final target.
	pub(crate) fn is_over(self) -> bool {
		matches!(self, Self::Over(_))
	}
}

/// Target first used by `node`; discarded if `node` records, or cleared with `clear` if idle and later nodes read it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FirstUse {
	pub(crate) node: RenderNode,
	pub(crate) image: ghi::BaseImageHandle,
	pub(crate) clear: Option<ghi::ClearValue>,
}

/// Frame plan for a sink's shared-memory targets: pass `members` to `place_image_group`, then initialize `first_uses`.
pub(crate) struct SinkTargetPlan {
	pub(crate) group: ghi::ImageGroupHandle,
	pub(crate) members: SmallVec<[ghi::ImageGroupMember; 32]>,
	pub(crate) first_uses: SmallVec<[FirstUse; 32]>,
}

/// Memory placement and per-frame initialization policy for a render target passed to [`RenderTargets::insert`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
	/// Aliased inside the sink's image group; cleared if its first node is idle and later nodes read it.
	Member,
	/// The image keeps its contents across frames, which its passes update themselves.
	Persistent,
	/// One copy per frame in flight so the next frame can read history via [`RenderTargets::history`]; cleared if first node is idle.
	PerFrame(ghi::ImageHandle),
}

/// Sizing rule relative to a sink's extent so targets track resizes consistently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetScale {
	divisor: u32,
	/// Whether a partial block of `divisor` pixels at the right or bottom edge takes a texel of its own.
	rounds_up: bool,
}

impl TargetScale {
	/// The sink's own extent.
	pub const FULL: Self = Self::divided(1);

	/// The sink's extent divided by `divisor`, rounded down and at least one: `2` gives half resolution.
	pub const fn divided(divisor: u32) -> Self {
		Self {
			divisor,
			rounds_up: false,
		}
	}

	/// One texel per `tile` × `tile` pixels of the sink, a partial tile at the right or bottom edge included.
	pub const fn tiles(tile: u32) -> Self {
		Self {
			divisor: tile,
			rounds_up: true,
		}
	}

	/// Returns the image extent for a sink at `extent`.
	fn of(self, extent: Extent) -> Extent {
		if self.rounds_up {
			Extent::rectangle(
				extent.width().div_ceil(self.divisor).max(1),
				extent.height().div_ceil(self.divisor).max(1),
			)
		} else {
			extent.scaled_down(self.divisor)
		}
	}
}

/// The `Target` struct describes one render-target image a sink's graph created.
struct Target {
	image: ghi::BaseImageHandle,
	format: ghi::Formats,
	/// Every use the image was built for.
	uses: ghi::Uses,
	/// Previous `main` and writing node when this target can alias it on idle frames; see [`RenderTargets::forward_main`].
	forwards: Option<(usize, RenderNode)>,
	/// Wider-use image this target can alias when `node` writes through it; see [`RenderTargets::stand_in`].
	stand_in: Option<(usize, RenderNode)>,
	sink: usize,
	/// How the image's size follows the sink's extent.
	scale: TargetScale,
	/// True from the upscaling pass onward so the image tracks output extent instead of render extent.
	at_output: bool,
	/// How the image gets its memory and its first contents each frame.
	placement: Placement,
	/// Whether the image holds the mask of marked entities or what it's made from, which stays `1×1` without marks.
	marked: bool,
	/// The debug target pool slot this image is, if it is one. A free slot is sized `1×1`; see [`RenderTargets::debug_pool`].
	debug_slot: Option<u32>,
}

/// Tracks sink-scoped render images, names, and node accesses so the renderer can size and alias them each frame.
pub struct RenderTargets {
	/// Every render-target image, indexed by the image index the other lists refer to.
	targets: Vec<Target>,
	/// The image group of each sink that has one.
	groups: Vec<(usize, ghi::ImageGroupHandle)>,
	/// The images each node of a sink uses, by image index.
	node_accesses: Vec<(usize, RenderNode, SmallVec<[usize; 8]>)>,
	/// Maps a sink-scoped name to an image index. Later entries for a name replace earlier ones.
	pub(in super::super) by_name: Vec<(usize, String, usize)>,
	/// The sinks whose upscaling pass is built, so the targets created from then on follow the output extent.
	output_sinks: SmallVec<[usize; 4]>,
}

impl Default for RenderTargets {
	fn default() -> Self {
		Self::new()
	}
}

impl RenderTargets {
	pub fn new() -> Self {
		Self {
			targets: Vec::with_capacity(32),
			groups: Vec::new(),
			node_accesses: Vec::with_capacity(32),
			by_name: Vec::with_capacity(32),
			output_sinks: SmallVec::new(),
		}
	}

	pub fn alias(&mut self, sink_id: usize, orig: &str, alias: &str) {
		if let Some(index) = self.get_image_index(orig, sink_id) {
			self.by_name.push((sink_id, alias.to_string(), index));
		}
	}

	/// Returns or lazily creates `sink_id`'s shared-memory image group for [`Placement::Member`] targets.
	pub(crate) fn group(&mut self, sink_id: usize, context: &mut ghi::implementation::Context) -> ghi::ImageGroupHandle {
		if let Some((_, group)) = self.groups.iter().find(|(sink, _)| *sink == sink_id) {
			return *group;
		}
		let group = context.create_image_group(Some(&format!("Sink {sink_id} Render Targets")));
		self.groups.push((sink_id, group));
		group
	}

	/// Switches subsequent targets for `sink_id` from render extent to output extent (called by the upscaling pass; panics if called twice).
	pub(crate) fn begin_output(&mut self, sink_id: usize) {
		assert!(
			!self.is_output(sink_id),
			"Sink {sink_id} has two upscaling passes. The most likely cause is that two setup functions install a pass that calls `RenderPassBuilder::create_output_main_render_target`. Install only one of them."
		);
		self.output_sinks.push(sink_id);
	}

	/// Reports whether `sink_id`'s upscaling pass is built, so the nodes built from now on render at its output extent.
	pub(crate) fn is_output(&self, sink_id: usize) -> bool {
		self.output_sinks.contains(&sink_id)
	}

	/// Registers a sink target sized by `scale` ([`Placement::Member`] targets are placed with the sink's image group) and returns its index.
	pub fn insert(
		&mut self,
		name: String,
		sink_id: usize,
		image: ghi::BaseImageHandle,
		format: ghi::Formats,
		uses: ghi::Uses,
		scale: TargetScale,
		placement: Placement,
	) -> usize {
		assert!(
			scale.divisor > 0,
			"Render target '{name}' has a zero resolution divisor. The most likely cause is a divisor computed from an empty value."
		);
		if self.get_image_index(&name, sink_id).is_some() {
			panic!(
				"Render target image '{name}' already exists for sink {sink_id}. The most likely cause is that two render pipeline setup paths create the same named target."
			);
		};

		let sink_targets = self.targets.iter().filter(|target| target.sink == sink_id).count();
		assert!(
			sink_targets < MAX_TARGETS_PER_SINK,
			"Render target '{name}' is sink {sink_id}'s target number {}, more than a sink holds. The most likely cause is a pass that creates a target per frame or per item. Create the target once, or raise `MAX_TARGETS_PER_SINK`.",
			sink_targets + 1
		);
		let index = self.targets.len();
		let at_output = self.is_output(sink_id);
		self.targets.push(Target {
			image,
			format,
			uses,
			forwards: None,
			stand_in: None,
			sink: sink_id,
			scale,
			at_output,
			placement,
			marked: false,
			debug_slot: None,
		});
		self.by_name.push((sink_id, name, index));

		index
	}

	/// Makes the target at `index` follow the output extent while a frame marks entities, and stay `1×1` otherwise. The
	/// mask overlays the final image, so it has the output's extent even though the scene draws it before upscaling.
	pub(crate) fn follow_marks(&mut self, index: usize) {
		self.targets[index].marked = true;
		self.targets[index].at_output = true;
	}

	/// Allows `replacement` to alias `source` when `node` is idle (avoiding a copy) if both are compatible group members.
	pub(crate) fn forward_main(&mut self, replacement: usize, source: usize, node: RenderNode) -> bool {
		let forwards = self.can_be_image_of(replacement, source);
		if forwards {
			self.targets[replacement].forwards = Some((source, node));
		}
		forwards
	}

	/// Allows `target` to alias wider-use `stand_in` when `node` needs extra uses (e.g. storage that disables compression) only on some frames.
	pub(crate) fn stand_in(&mut self, target: usize, stand_in: usize, node: RenderNode) -> bool {
		let stands_in = self.can_be_image_of(target, stand_in);
		if stands_in {
			self.targets[target].stand_in = Some((stand_in, node));
		}
		stands_in
	}

	/// Returns a target's uses, which an image that stands in for it must also have.
	pub(crate) fn uses(&self, index: usize) -> ghi::Uses {
		self.targets[index].uses
	}

	/// True if `source` can back `target` (both group members with matching sink, format, extent, and superset uses).
	fn can_be_image_of(&self, target: usize, source: usize) -> bool {
		let (from, to) = (&self.targets[source], &self.targets[target]);
		from.sink == to.sink
			&& from.format == to.format
			&& from.at_output == to.at_output
			&& from.scale == to.scale
			&& from.uses.contains(to.uses)
			&& from.placement == Placement::Member
			&& to.placement == Placement::Member
	}

	/// Resolves `index` through idle-node forwards and active stand-ins to its backing image index.
	fn forwarded(&self, index: usize, idle: &[RenderNode], standing_in: &[RenderNode]) -> usize {
		let mut image = index;
		loop {
			let target = &self.targets[image];
			image = match (target.forwards, target.stand_in) {
				(Some((source, node)), _) if idle.contains(&node) => source,
				(_, Some((stand_in, node))) if standing_in.contains(&node) => stand_in,
				_ => return image,
			};
		}
	}

	/// Returns or creates `sink_id`'s output-sized debug target pool (`Debug View <slot>`); unused slots stay `1×1`.
	pub(crate) fn debug_pool(
		&mut self,
		sink_id: usize,
		pool_size: u32,
		mut build_image: impl FnMut(ghi::resources::image::Builder<'_>) -> ghi::BaseImageHandle,
	) -> SmallVec<[(usize, ghi::BaseImageHandle); 15]> {
		let existing = self
			.targets
			.iter()
			.enumerate()
			.filter(|(_, target)| target.sink == sink_id && target.debug_slot.is_some())
			.map(|(index, target)| (index, target.image))
			.collect::<SmallVec<[_; 15]>>();
		if !existing.is_empty() {
			return existing;
		}
		(0..pool_size)
			.map(|slot| {
				let name = format!("Debug View {slot}");
				let uses = ghi::Uses::Storage | ghi::Uses::Image | ghi::Uses::TransferSource;
				let image =
					build_image(ghi::resources::image::Builder::new(crate::rendering::SCENE_COLOR_FORMAT, uses).name(&name));
				let index = self.insert(
					name,
					sink_id,
					image,
					crate::rendering::SCENE_COLOR_FORMAT,
					uses,
					TargetScale::FULL,
					Placement::Persistent,
				);
				// Debug slots tile over final output, so they follow output extent even if created before upscaling.
				self.targets[index].debug_slot = Some(slot);
				self.targets[index].at_output = true;
				(index, image)
			})
			.collect()
	}

	/// Returns the per-frame image a sink's `name` resolves to, when it is a [`Placement::PerFrame`] target.
	pub fn history(&self, name: &str, sink_id: usize) -> Option<ghi::ImageHandle> {
		match self.targets[self.get_image_index(name, sink_id)?].placement {
			Placement::PerFrame(image) => Some(image),
			Placement::Member | Placement::Persistent => None,
		}
	}

	/// Returns the image and format a sink's `name` currently resolves to.
	pub fn get(&self, name: &str, sink_id: usize) -> Option<(ghi::BaseImageHandle, ghi::Formats)> {
		self.get_image_index(name, sink_id).map(|index| self.image(index))
	}

	/// Returns the identity the image stored at `index` has among its sink's targets.
	pub(crate) fn id(&self, index: usize) -> TargetId {
		let sink = self.targets[index].sink;
		// Targets are only ever added, so a target's position among its sink's never changes.
		let ordinal = self.targets[..index].iter().filter(|target| target.sink == sink).count();
		TargetId::new(ordinal)
	}

	/// Returns the image and format stored at `index`.
	pub(crate) fn image(&self, index: usize) -> (ghi::BaseImageHandle, ghi::Formats) {
		let target = &self.targets[index];
		(target.image, target.format)
	}

	pub(crate) fn get_image_index(&self, name: &str, sink_id: usize) -> Option<usize> {
		self.by_name
			.iter()
			.rev()
			.find(|(sink, n, _)| *sink == sink_id && n == name)
			.map(|(_, _, i)| *i)
	}

	/// Snapshots current names that resolve to one of the selected image indices.
	pub(crate) fn names_for_images(&self, sink_id: usize, indices: &[usize]) -> Vec<(String, ghi::BaseImageHandle)> {
		self.by_name
			.iter()
			.enumerate()
			.filter(|(position, (sink, _, index))| {
				*sink == sink_id && indices.contains(index) && self.is_current_name_mapping(*position)
			})
			.map(|(_, (_, name, index))| (name.clone(), self.targets[*index].image))
			.collect()
	}

	fn is_current_name_mapping(&self, position: usize) -> bool {
		let (sink, name, _) = &self.by_name[position];
		!self.by_name[position + 1..]
			.iter()
			.any(|(later_sink, later_name, _)| later_sink == sink && later_name == name)
	}

	/// Records image indices accessed by `node` so [`Self::plan`] can compute target lifetimes.
	pub(crate) fn record_node(&mut self, sink_id: usize, node: RenderNode, accesses: impl IntoIterator<Item = usize>) {
		let mut accesses = accesses.into_iter().collect::<SmallVec<[usize; 8]>>();
		accesses.sort_unstable();
		accesses.dedup();
		self.node_accesses.push((sink_id, node, accesses));
	}

	/// Plans shared-memory lifetimes and first-use initializations for `sink_id`, aliasing `idle` forwards and `standing_in` targets.
	pub(crate) fn plan(
		&self,
		sink_id: usize,
		extents: SinkExtents,
		idle: &[RenderNode],
		standing_in: &[RenderNode],
	) -> Option<SinkTargetPlan> {
		let (_, group) = *self.groups.iter().find(|(sink, _)| *sink == sink_id)?;
		let mut nodes = self
			.node_accesses
			.iter()
			.filter(|(sink, ..)| *sink == sink_id)
			.map(|(_, node, accesses)| (*node, accesses.as_slice()))
			.collect::<SmallVec<[_; 32]>>();
		nodes.sort_unstable_by_key(|(node, _)| *node);

		let mut plan = SinkTargetPlan {
			group,
			members: SmallVec::new(),
			first_uses: SmallVec::new(),
		};
		let sink_targets = || self.targets.iter().enumerate().filter(|(_, target)| target.sink == sink_id);
		for (index, target) in sink_targets() {
			let image = self.forwarded(index, idle, standing_in);
			// An image that stands in for later replacements lives until the last of them is used.
			let last = sink_targets()
				.filter(|(other, _)| self.forwarded(*other, idle, standing_in) == index)
				.map(|(other, _)| *lifetime(&nodes, other).end())
				.max();
			let own = lifetime(&nodes, index);
			let (first, last) = (*own.start(), last.unwrap_or(*own.end()));
			match target.placement {
				Placement::Member => plan.members.push(ghi::ImageGroupMember {
					image: target.image,
					extent: target.extent(extents),
					lifetime: first..=last,
					alias_of: (image != index).then(|| self.targets[image].image),
				}),
				// A persistent image keeps what its passes wrote, so it is neither placed nor initialized.
				Placement::Persistent => continue,
				Placement::PerFrame(_) => {}
			}
			// A target that is another's image holds that image's contents, so it gets none of its own.
			if image != index {
				continue;
			}
			if let Some((node, _)) = nodes.get(first as usize) {
				plan.first_uses.push(FirstUse {
					node: *node,
					image: target.image,
					// Single-node members need no clear when idle (no later reader); per-frame history always does.
					clear: (target.placement != Placement::Member || first != last).then(|| clear_value(target.format)),
				});
			}
		}
		Some(plan)
	}

	/// True if `name` holds valid data after scene passes (shared targets unused by scene nodes may be aliased to other data).
	pub(crate) fn holds_scene_output(&self, name: &str, sink_id: usize) -> bool {
		let Some(index) = self.get_image_index(name, sink_id) else {
			return false;
		};
		self.targets[index].placement != Placement::Member
			|| self.node_accesses.iter().any(|(sink, node, accesses)| {
				*sink == sink_id && matches!(node, RenderNode::Scene(_)) && accesses.contains(&index)
			})
	}

	/// Yields non-group targets and their extents; untaken debug slots (`debug_slots_taken` bit 0), and the
	/// mask's targets unless `marks`, stay `1×1`.
	pub(in super::super) fn get_images_for_sink(
		&self,
		index: usize,
		extents: SinkExtents,
		debug_slots_taken: u32,
		marks: bool,
	) -> impl Iterator<Item = (ghi::BaseImageHandle, Extent)> {
		self.targets
			.iter()
			.filter(move |target| target.sink == index && target.placement != Placement::Member)
			.map(move |target| {
				let extent = match target.debug_slot {
					// A debug slot no view holds keeps the smallest image, so an idle pool costs almost nothing.
					Some(slot) if debug_slots_taken & (1 << slot) == 0 => Extent::rectangle(1, 1),
					_ if target.marked && !marks => Extent::rectangle(1, 1),
					_ => target.extent(extents),
				};
				(target.image, extent)
			})
	}
}

/// Render and output extents for a sink this frame, used to size pre- and post-upscale targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SinkExtents {
	/// The extent scene pipelines and the passes before the upscaling pass render at.
	pub(crate) render: Extent,
	/// The sink's own extent, which the upscaling pass and the passes after it render at.
	pub(crate) output: Extent,
}

impl SinkExtents {
	/// Returns the extents of a sink that renders and outputs at `extent`, with no upscaling.
	#[cfg(test)]
	pub(crate) fn uniform(extent: Extent) -> Self {
		Self {
			render: extent,
			output: extent,
		}
	}
}

impl Target {
	/// Returns the extent the image needs this frame: the extent its node renders at, divided by its divisor.
	fn extent(&self, extents: SinkExtents) -> Extent {
		let sink_extent = if self.at_output { extents.output } else { extents.render };
		self.scale.of(sink_extent)
	}
}

/// First and last recording-order node indices using `index` (defaults to `0..=0` so unused targets still get memory).
fn lifetime(nodes: &[(RenderNode, &[usize])], index: usize) -> RangeInclusive<u32> {
	let uses =
		|(position, (_, accesses)): (usize, &(RenderNode, &[usize]))| accesses.contains(&index).then_some(position as u32);
	let first = nodes.iter().enumerate().find_map(uses).unwrap_or(0);
	let last = nodes.iter().enumerate().rev().find_map(uses).unwrap_or(first);
	first..=last
}

/// Returns the value that clears an image of `format` to empty contents.
fn clear_value(format: ghi::Formats) -> ghi::ClearValue {
	if format.is_depth() {
		ghi::ClearValue::Depth(0.0)
	} else if format == ghi::Formats::U32 {
		ghi::ClearValue::Integer(0, 0, 0, 0)
	} else {
		ghi::ClearValue::Color(RGBA::black())
	}
}

#[cfg(test)]
mod tests {
	use utils::Extent;

	use super::{Placement, RenderNode, RenderTargets, SinkExtents, TargetScale};
	use crate::rendering::renderer::tests::image_handle;

	/// Inserts a target of sink 0 named `name` with `image`, `format`, and `uses`, sized by `scale`.
	fn insert(
		targets: &mut RenderTargets,
		name: &str,
		image: ghi::BaseImageHandle,
		(format, uses): (ghi::Formats, ghi::Uses),
		scale: TargetScale,
		placement: Placement,
	) -> usize {
		targets.insert(name.into(), 0, image, format, uses, scale, placement)
	}

	/// A shared-memory target built for `uses`.
	fn member(uses: ghi::Uses) -> (ghi::Formats, ghi::Uses) {
		(ghi::Formats::RGBA16F, uses)
	}

	/// Three chained shared targets (`a` -> `b` -> `c`) with out-of-order node registration.
	fn chained_targets() -> (RenderTargets, [ghi::BaseImageHandle; 3]) {
		let mut targets = RenderTargets::new();
		targets.groups.push((0, ghi::debug::Device::new().create_image_group(None)));
		let images = [1, 2, 3].map(image_handle);
		let [a, b, c] = [("a", images[0]), ("b", images[1]), ("c", images[2])].map(|(name, image)| {
			insert(
				&mut targets,
				name,
				image,
				member(ghi::Uses::empty()),
				TargetScale::FULL,
				Placement::Member,
			)
		});
		targets.record_node(0, RenderNode::Pass(1), [b, c]);
		targets.record_node(0, RenderNode::Scene(0), [a]);
		targets.record_node(0, RenderNode::Pass(0), [a, b]);
		(targets, images)
	}

	/// Verifies recording-order lifetimes and that single-node shared targets omit idle clears.
	#[test]
	fn shared_targets_live_from_their_first_to_their_last_node_in_recording_order() {
		let (targets, [a, b, c]) = chained_targets();
		let plan = targets
			.plan(0, SinkExtents::uniform(Extent::rectangle(8, 4)), &[], &[])
			.unwrap();

		let lifetimes = plan
			.members
			.iter()
			.map(|member| (member.image, member.lifetime.clone()))
			.collect::<Vec<_>>();
		assert_eq!(lifetimes, [(a, 0..=1), (b, 1..=2), (c, 2..=2)]);
		let first_uses = plan
			.first_uses
			.iter()
			.map(|first_use| (first_use.image, first_use.node, first_use.clear.is_some()))
			.collect::<Vec<_>>();
		assert_eq!(
			first_uses,
			[
				(a, RenderNode::Scene(0), true),
				(b, RenderNode::Pass(0), true),
				(c, RenderNode::Pass(1), false)
			]
		);
		assert!(
			targets
				.plan(1, SinkExtents::uniform(Extent::rectangle(8, 4)), &[], &[])
				.is_none()
		);
	}

	/// Verifies stand-in aliasing on active frames and rejection of stand-ins with fewer uses.
	#[test]
	fn a_target_is_its_stand_ins_image_while_its_node_writes_through_it() {
		// The scene writes `a`; the first pass reads it and writes `b`, or `b`'s stand-in; the second pass reads `b`.
		let mut targets = RenderTargets::new();
		targets.groups.push((0, ghi::debug::Device::new().create_image_group(None)));
		let images = [1, 2, 3].map(image_handle);
		let [a, b, wide] = [
			("a", ghi::Uses::Image),
			("b", ghi::Uses::Image),
			("wide", ghi::Uses::Image | ghi::Uses::Storage),
		]
		.map(|(name, uses)| {
			let image = images[targets.targets.len()];
			insert(&mut targets, name, image, member(uses), TargetScale::FULL, Placement::Member)
		});
		targets.record_node(0, RenderNode::Scene(0), [a]);
		targets.record_node(0, RenderNode::Pass(0), [a, b, wide]);
		targets.record_node(0, RenderNode::Pass(1), [b]);
		assert!(targets.stand_in(b, wide, RenderNode::Pass(0)));
		assert!(!targets.stand_in(wide, b, RenderNode::Pass(0)));
		let placed = |standing_in: &[RenderNode]| {
			let plan = targets
				.plan(0, SinkExtents::uniform(Extent::rectangle(8, 4)), &[], standing_in)
				.unwrap();
			plan.members
				.iter()
				.map(|member| (member.image, member.lifetime.clone(), member.alias_of))
				.collect::<Vec<_>>()
		};
		let [a, b, wide] = images;

		assert_eq!(placed(&[]), [(a, 0..=1, None), (b, 1..=2, None), (wide, 1..=1, None)]);
		// The stand-in lives until the second pass has read it as `b`.
		assert_eq!(
			placed(&[RenderNode::Pass(0)]),
			[(a, 0..=1, None), (b, 1..=2, Some(wide)), (wide, 1..=2, None)]
		);
	}

	/// Verifies idle-node `main` forwarding extends source lifetime and rejects incompatible replacements.
	#[test]
	fn an_idle_nodes_replacement_is_placed_as_the_main_it_replaces() {
		let (mut targets, [a, b, c]) = chained_targets();
		let index = |targets: &RenderTargets, name| targets.get_image_index(name, 0).unwrap();
		let (a_index, b_index, c_index) = (index(&targets, "a"), index(&targets, "b"), index(&targets, "c"));
		assert!(targets.forward_main(b_index, a_index, RenderNode::Pass(0)));
		assert!(targets.forward_main(c_index, b_index, RenderNode::Pass(1)));
		let extents = SinkExtents::uniform(Extent::rectangle(8, 4));
		let members = |idle: &[RenderNode]| {
			let plan = targets.plan(0, extents, idle, &[]).unwrap();
			let members = plan
				.members
				.iter()
				.map(|member| (member.image, member.lifetime.clone(), member.alias_of))
				.collect::<Vec<_>>();
			let first_uses = plan.first_uses.iter().map(|first_use| first_use.image).collect::<Vec<_>>();
			(members, first_uses)
		};

		// While every node records, each target is its own image.
		let (placed, first_uses) = members(&[]);
		assert_eq!(placed, [(a, 0..=1, None), (b, 1..=2, None), (c, 2..=2, None)]);
		assert_eq!(first_uses, [a, b, c]);

		// The first pass is idle: `b` is `a`'s image, and `a` lives until the second pass has read it as `b`.
		let (placed, first_uses) = members(&[RenderNode::Pass(0)]);
		assert_eq!(placed, [(a, 0..=2, None), (b, 1..=2, Some(a)), (c, 2..=2, None)]);
		assert_eq!(first_uses, [a, c]);

		// Both passes are idle: every `main` is the scene's.
		let (placed, first_uses) = members(&[RenderNode::Pass(0), RenderNode::Pass(1)]);
		assert_eq!(placed, [(a, 0..=2, None), (b, 1..=2, Some(a)), (c, 2..=2, Some(a))]);
		assert_eq!(first_uses, [a]);

		let mut targets = RenderTargets::new();
		let scene = (ghi::Formats::RGBu11u11u10, ghi::Uses::Image);
		let scene = insert(
			&mut targets,
			"scene",
			image_handle(1),
			scene,
			TargetScale::FULL,
			Placement::Member,
		);
		let encoded = insert(
			&mut targets,
			"encoded",
			image_handle(2),
			member(ghi::Uses::Image),
			TargetScale::FULL,
			Placement::Member,
		);
		let storage = (ghi::Formats::RGBu11u11u10, ghi::Uses::Image | ghi::Uses::Storage);
		let storage = insert(
			&mut targets,
			"storage",
			image_handle(3),
			storage,
			TargetScale::FULL,
			Placement::Member,
		);
		assert!(!targets.forward_main(encoded, scene, RenderNode::Pass(0)));
		// The scene's image lacks a use the replacement's readers and writers need.
		assert!(!targets.forward_main(storage, scene, RenderNode::Pass(0)));
	}

	/// Verifies persistent targets resize independently while group members are planned together.
	#[test]
	fn persistent_targets_resize_alone_while_shared_targets_are_placed_with_their_group() {
		let (mut targets, _) = chained_targets();
		let persistent = image_handle(4);
		insert(
			&mut targets,
			"persistent",
			persistent,
			member(ghi::Uses::empty()),
			TargetScale::divided(2),
			Placement::Persistent,
		);
		let extent = Extent::rectangle(8, 4);

		let plan = targets.plan(0, SinkExtents::uniform(extent), &[], &[]).unwrap();
		assert!(plan.members.iter().all(|member| member.image != persistent));
		assert!(plan.members.iter().all(|member| member.extent == extent));
		assert_eq!(
			targets
				.get_images_for_sink(0, SinkExtents::uniform(extent), 0, false)
				.collect::<Vec<_>>(),
			[(persistent, Extent::rectangle(4, 2))]
		);
		assert!(targets.holds_scene_output("a", 0));
		assert!(!targets.holds_scene_output("c", 0));
		assert!(targets.holds_scene_output("persistent", 0));
		assert!(!targets.holds_scene_output("missing", 0));
	}

	#[test]
	fn history_targets_follow_the_sink_extent() {
		let history = ghi::debug::Device::new().build_image(
			ghi::resources::image::Builder::new(ghi::Formats::RGBA16F, ghi::Uses::Image)
				.name("History")
				.copies(ghi::Copies::PerFrame),
		);
		let mut targets = RenderTargets::new();
		insert(
			&mut targets,
			"History",
			history.into(),
			member(ghi::Uses::empty()),
			TargetScale::divided(2),
			Placement::PerFrame(history),
		);

		assert_eq!(targets.history("History", 0), Some(history));
		assert_eq!(targets.history("History", 1), None);
		assert_eq!(
			targets
				.get_images_for_sink(0, SinkExtents::uniform(Extent::rectangle(1919, 1080)), 0, false)
				.collect::<Vec<_>>(),
			[(history.into(), Extent::rectangle(959, 540))]
		);
	}

	#[test]
	fn debug_pool_slots_follow_the_sink_extent_only_while_taken() {
		let mut targets = RenderTargets::new();
		let mut next = 10;
		let mut build = |_: ghi::resources::image::Builder<'_>| {
			next += 1;
			image_handle(next)
		};
		let pool = targets.debug_pool(0, 2, &mut build);
		assert_eq!(pool.len(), 2);
		// The pool is created once per sink.
		assert_eq!(targets.debug_pool(0, 2, &mut build), pool);
		assert_eq!(targets.get("Debug View 1", 0).map(|(image, _)| image), Some(pool[1].1));
		let extent = Extent::rectangle(8, 4);

		let extents = |targets: &RenderTargets, taken: u32| {
			targets
				.get_images_for_sink(0, SinkExtents::uniform(extent), taken, false)
				.map(|(_, extent)| extent)
				.collect::<Vec<_>>()
		};
		assert_eq!(extents(&targets, 0), [Extent::rectangle(1, 1), Extent::rectangle(1, 1)]);
		assert_eq!(extents(&targets, 0b10), [Extent::rectangle(1, 1), extent]);
		assert!(targets.holds_scene_output("Debug View 0", 0));
	}

	#[test]
	fn targets_created_from_the_upscaling_pass_on_follow_the_output_extent() {
		let mut targets = RenderTargets::new();
		let (scene, upscaled) = (image_handle(1), image_handle(2));
		insert(
			&mut targets,
			"scene",
			scene,
			member(ghi::Uses::empty()),
			TargetScale::FULL,
			Placement::Persistent,
		);
		targets.begin_output(0);
		insert(
			&mut targets,
			"upscaled",
			upscaled,
			member(ghi::Uses::empty()),
			TargetScale::divided(2),
			Placement::Persistent,
		);
		let extents = SinkExtents {
			render: Extent::rectangle(1280, 720),
			output: Extent::rectangle(1920, 1080),
		};

		assert_eq!(
			targets.get_images_for_sink(0, extents, 0, false).collect::<Vec<_>>(),
			[(scene, Extent::rectangle(1280, 720)), (upscaled, Extent::rectangle(960, 540))]
		);
		assert!(targets.is_output(0));
		assert!(!targets.is_output(1));
	}

	/// Marked targets take the output extent, and only while entities are marked.
	#[test]
	fn marked_targets_take_memory_only_while_entities_are_marked() {
		let mut targets = RenderTargets::new();
		let marked = image_handle(1);
		insert(
			&mut targets,
			"marked",
			marked,
			member(ghi::Uses::empty()),
			TargetScale::FULL,
			Placement::Persistent,
		);
		targets.follow_marks(0);
		let extents = SinkExtents {
			render: Extent::rectangle(1280, 720),
			output: Extent::rectangle(1920, 1080),
		};
		for (marks, extent) in [(false, Extent::square(1)), (true, extents.output)] {
			let sized: Vec<_> = targets.get_images_for_sink(0, extents, 0, marks).collect();
			assert_eq!(sized, [(marked, extent)]);
		}
	}

	/// Scene and pass nodes record before the presentation copy, overlays after it, and the debug views last.
	#[test]
	fn the_debug_view_node_records_last() {
		assert!(RenderNode::Pass(usize::MAX) < RenderNode::Presentation);
		assert!(RenderNode::Presentation < RenderNode::Over(0));
		assert!(RenderNode::Over(usize::MAX) < RenderNode::DebugView);
	}
}
