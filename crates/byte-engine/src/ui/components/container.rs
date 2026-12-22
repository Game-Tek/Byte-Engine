use super::super::{
	flow,
	geometry::{Depth, Position, Sizing},
};
use crate::ui::flow::{FlowInput, FlowOutput, Size};

/// An annular sector a container is shaped as instead of a rounded rectangle.
///
/// The sector is centered in the container and its outer radius is half the shorter side.
/// Angles are radians; zero points right and they grow clockwise on screen. A `sweep` of a
/// full turn or more is a ring, and `inner` is the hole radius as a ratio of the outer radius,
/// where zero makes a pie slice. `inset` pulls both straight edges inward by that many layout
/// units, so neighboring sectors keep a constant gap from hub to rim instead of an angular one.
/// Painting and pointer hits follow the sector; a clipping sector still masks its
/// descendants to its rectangle and corner radius.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sector {
	pub start: f32,
	pub sweep: f32,
	pub inner: f32,
	pub inset: f32,
}

impl Sector {
	pub const FULL_TURN: f32 = std::f32::consts::TAU;

	pub fn new(start: f32, sweep: f32, inner: f32) -> Self {
		Self {
			start,
			sweep,
			inner,
			inset: 0.0,
		}
	}

	pub fn inset(self, inset: f32) -> Self {
		Self { inset, ..self }
	}

	/// Reports whether a point, measured from the sector's center with the outer radius given, lies in it.
	pub fn contains(&self, dx: f32, dy: f32, outer: f32) -> bool {
		let radius = dx.hypot(dy);
		if radius > outer || radius < self.inner.clamp(0.0, 1.0) * outer {
			return false;
		}
		if self.sweep >= Self::FULL_TURN {
			return true;
		}
		let sweep = self.sweep.max(0.0);
		let angle = (dy.atan2(dx) - self.start).rem_euclid(Self::FULL_TURN);
		if angle >= sweep {
			return false;
		}
		// Inside the wedge, the point must also clear both straight edges by the inset.
		let inset = self.inset.max(0.0);
		if inset <= 0.0 {
			return true;
		}
		[self.start, self.start + sweep].iter().all(|edge| {
			let (ex, ey) = (edge.cos(), edge.sin());
			let along = (dx * ex + dy * ey).max(0.0);
			(dx - ex * along).hypot(dy - ey * along) >= inset
		})
	}
}

/// How much one edge of a [`Trapezoid`] slants inward from the container's box.
///
/// For horizontal trapezoids (left and right edges), positive pulls the top corner inward and
/// negative pulls the bottom corner inward. For vertical trapezoids (top and bottom edges),
/// positive pulls the left corner inward and negative pulls the right corner inward.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Slant {
	/// A straight edge with no slant.
	#[default]
	None,
	/// Pulls one end of the edge inward by a distance in layout units.
	Units(f32),
	/// Tilts the edge by an angle in degrees from the box's axis, resolved against the
	/// perpendicular dimension (`height * tan(deg)` for left/right, `width * tan(deg)` for top/bottom).
	Degrees(f32),
}

impl Slant {
	/// Creates a layout-unit slant.
	pub fn units(value: f32) -> Self {
		Self::Units(value)
	}

	/// Creates an angular slant in degrees.
	pub fn degrees(degrees: f32) -> Self {
		Self::Degrees(degrees)
	}

	fn scaled(self, factor: f32) -> Self {
		match self {
			Self::None => Self::None,
			Self::Units(value) => Self::Units(value * factor),
			Self::Degrees(degrees) => Self::Degrees(degrees),
		}
	}

	fn resolve(self, perpendicular: f32) -> f32 {
		match self {
			Self::Units(value) if value.is_finite() => value,
			Self::Degrees(degrees) if degrees.is_finite() && perpendicular > 0.0 => {
				perpendicular * degrees.clamp(-89.9, 89.9).to_radians().tan()
			}
			_ => 0.0,
		}
	}
}

impl From<f32> for Slant {
	fn from(units: f32) -> Self {
		Self::Units(units)
	}
}

impl std::ops::Neg for Slant {
	type Output = Self;

	fn neg(self) -> Self::Output {
		match self {
			Self::None => Self::None,
			Self::Units(value) => Self::Units(-value),
			Self::Degrees(degrees) => Self::Degrees(-degrees),
		}
	}
}

/// A trapezoid a container is shaped as instead of a rounded rectangle.
///
/// Two opposing edges slant inward by a [`Slant`] in layout units or degrees while the other two
/// stay parallel. By default the top and bottom edges stay horizontal and `first`/`second` slant
/// the left and right edges; when `vertical` is `true`, the left and right edges stay vertical and
/// `first`/`second` slant the top and bottom edges instead.
///
/// Insets that overlap on a parallel edge scale down together, as `fitted_radii` does, so
/// opposing edges never cross. Painting and pointer hits follow the trapezoid; a clipping trapezoid
/// still masks its descendants to its rectangle and corner radius.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Trapezoid {
	/// Slant of the left edge when horizontal, or the top edge when vertical.
	pub first: Slant,
	/// Slant of the right edge when horizontal, or the bottom edge when vertical.
	pub second: Slant,
	/// When `true`, the left and right edges stay vertical and `first`/`second` slant the top and
	/// bottom edges; when `false`, the top and bottom edges stay horizontal and `first`/`second`
	/// slant the left and right edges.
	pub vertical: bool,
}

impl Trapezoid {
	/// Creates a trapezoid with no slant, ready for per-side setters such as [`Self::left`] and
	/// [`Self::right_degrees`].
	pub fn new() -> Self {
		Self::default()
	}

	/// Creates a horizontal trapezoid from the slants of its left and right edges.
	pub fn horizontal(left: impl Into<Slant>, right: impl Into<Slant>) -> Self {
		Self {
			first: left.into(),
			second: right.into(),
			vertical: false,
		}
	}

	/// Creates a vertical trapezoid from the slants of its top and bottom edges.
	pub fn vertical(top: impl Into<Slant>, bottom: impl Into<Slant>) -> Self {
		Self {
			first: top.into(),
			second: bottom.into(),
			vertical: true,
		}
	}

	/// Creates a parallelogram whose left and right edges slant in the same direction.
	///
	/// Positive values lean right (top left and bottom right pulled inward); negative values lean
	/// left (top right and bottom left pulled inward).
	pub fn slant(slant: impl Into<Slant>) -> Self {
		let slant = slant.into();
		Self::horizontal(slant, -slant)
	}

	/// Creates a parallelogram whose left and right edges slant by `degrees`.
	///
	/// Positive values lean right; negative values lean left.
	pub fn slant_degrees(degrees: f32) -> Self {
		Self::slant(Slant::Degrees(degrees))
	}

	fn oriented(self, vertical: bool) -> Self {
		if self.vertical == vertical {
			self
		} else {
			Self { vertical, ..Self::new() }
		}
	}

	/// Sets the slant of the left edge (switching to horizontal orientation if previously vertical).
	pub fn left(self, slant: impl Into<Slant>) -> Self {
		Self {
			first: slant.into(),
			..self.oriented(false)
		}
	}

	/// Sets the slant of the left edge in degrees.
	pub fn left_degrees(self, degrees: f32) -> Self {
		self.left(Slant::Degrees(degrees))
	}

	/// Sets the slant of the right edge (switching to horizontal orientation if previously vertical).
	pub fn right(self, slant: impl Into<Slant>) -> Self {
		Self {
			second: slant.into(),
			..self.oriented(false)
		}
	}

	/// Sets the slant of the right edge in degrees.
	pub fn right_degrees(self, degrees: f32) -> Self {
		self.right(Slant::Degrees(degrees))
	}

	/// Sets the slant of the top edge (switching to vertical orientation if previously horizontal).
	pub fn top(self, slant: impl Into<Slant>) -> Self {
		Self {
			first: slant.into(),
			..self.oriented(true)
		}
	}

	/// Sets the slant of the top edge in degrees.
	pub fn top_degrees(self, degrees: f32) -> Self {
		self.top(Slant::Degrees(degrees))
	}

	/// Sets the slant of the bottom edge (switching to vertical orientation if previously horizontal).
	pub fn bottom(self, slant: impl Into<Slant>) -> Self {
		Self {
			second: slant.into(),
			..self.oriented(true)
		}
	}

	/// Sets the slant of the bottom edge in degrees.
	pub fn bottom_degrees(self, degrees: f32) -> Self {
		self.bottom(Slant::Degrees(degrees))
	}

	/// Scales layout-unit slants along the trapezoid's parallel axis by the inherited visual `scale`.
	/// Angular slants stay in degrees so they keep their angle.
	pub(crate) fn scaled(self, scale: [f32; 2]) -> Self {
		let factor = if self.vertical { scale[1] } else { scale[0] };
		Self {
			first: self.first.scaled(factor),
			second: self.second.scaled(factor),
			vertical: self.vertical,
		}
	}

	/// Resolves and fits the four corner insets (top left, top right, bottom right, bottom left) to
	/// a `width` by `height` box so opposing corners on either parallel edge never cross.
	pub(crate) fn fitted(&self, width: f32, height: f32) -> [f32; 4] {
		let fit = |length: f32, sum: f32| if sum > 0.0 { length.max(0.0) / sum } else { f32::INFINITY };
		let split = |slant: f32| (slant.max(0.0), (-slant).max(0.0));
		let (insets, factor) = if self.vertical {
			let (tl, tr) = split(self.first.resolve(width));
			let (bl, br) = split(self.second.resolve(width));
			([tl, tr, br, bl], fit(height, tl + bl).min(fit(height, tr + br)).min(1.0))
		} else {
			let (tl, bl) = split(self.first.resolve(height));
			let (tr, br) = split(self.second.resolve(height));
			([tl, tr, br, bl], fit(width, tl + tr).min(fit(width, bl + br)).min(1.0))
		};
		insets.map(|inset| inset * factor)
	}

	/// Reports whether a point `(x, y)`, measured from the box's top-left corner, lies inside the trapezoid.
	pub fn contains(&self, x: f32, y: f32, width: f32, height: f32) -> bool {
		if width <= 0.0 || height <= 0.0 {
			return false;
		}
		let [tl, tr, br, bl] = self.fitted(width, height);
		let vertices = if self.vertical {
			[[0.0, tl], [width, tr], [width, height - br], [0.0, height - bl]]
		} else {
			[[tl, 0.0], [width - tr, 0.0], [width - br, height], [bl, height]]
		};
		for index in 0..4 {
			let a = vertices[index];
			let b = vertices[(index + 1) % 4];
			if (x - a[0]) * (b[1] - a[1]) - (y - a[1]) * (b[0] - a[0]) > 0.0 {
				return false;
			}
		}
		true
	}
}

/// Non-rectangular shape a container can take for rendering and hit testing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ContainerShape {
	Sector(Sector),
	Trapezoid(Trapezoid),
}

/// Packed boolean flags for [`Container`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct ContainerFlags(u8);

impl ContainerFlags {
	pub(crate) const CLIP: u8 = 1 << 0;
	pub(crate) const HIT_TESTABLE: u8 = 1 << 1;
	/// Whether a directional focus move can choose the container; see [`crate::ui::Engine::move_focus`]. It changes
	/// neither layout nor drawing, so it stays out of [`ContainerProperties`].
	pub(crate) const FOCUSABLE: u8 = 1 << 2;
	/// Whether a press on the container can become a drag; see [`crate::ui::Engine::pointer_pressed`]. Like
	/// `FOCUSABLE`, it changes neither layout nor drawing.
	pub(crate) const DRAGGABLE: u8 = 1 << 3;
	/// Whether a directional move past the last child of this sequence comes back at the first, and the other way. It
	/// changes neither layout nor drawing, so it stays out of [`ContainerProperties`]. See
	/// [Sequences](/docs/reference/gui/focus#sequences).
	pub(crate) const FOCUS_WRAPS: u8 = 1 << 4;

	#[inline]
	pub(crate) const fn contains(self, bit: u8) -> bool {
		self.0 & bit != 0
	}

	#[inline]
	pub(crate) fn set(&mut self, bit: u8, enabled: bool) {
		if enabled {
			self.0 |= bit;
		} else {
			self.0 &= !bit;
		}
	}
}

/// Cold, rarely-set fields boxed out of [`Container`] so common layout boxes stay compact.
#[derive(Default)]
pub(crate) struct ContainerExtras {
	pub(crate) shape: Option<ContainerShape>,
	/// The point of the box that looks like its middle, as fractions of its width and height from its top-left corner,
	/// which centering flows line up; `None` for the middle. See [Visual center](/docs/reference/gui/layout#visual-center).
	pub(crate) visual_center: Option<[f32; 2]>,
	/// The spring that moves the children to where the flow places them, or `None` to jump there. It changes neither
	/// layout nor drawing until a placement changes, so it stays out of [`ContainerProperties`]. See
	/// [Placement motion](/docs/reference/gui/layout#placement-motion).
	pub(crate) placement: Option<crate::ui::Spring>,
	/// How the player and components scroll the flow children, or `None` for content that stays put. A scroll makes
	/// the container hit testable; see [Scrolling](/docs/reference/gui/layout#scrolling).
	pub(crate) scroll: Option<crate::ui::Scroll>,
	/// What the container is to a screen reader, or `None` for a group. It changes neither layout nor drawing, so it
	/// stays out of [`ContainerProperties`]. See [Accessibility tree](/docs/reference/gui/accessibility).
	pub(crate) role: Option<accesskit::Role>,
	/// The name a screen reader reads for the container, or `None` for none. Like `role`, it changes neither layout
	/// nor drawing.
	pub(crate) label: Option<std::borrow::Cow<'static, str>>,
	/// Whether a control that's on or off is on now, or `None` for a control that isn't either. Like `role`, it changes
	/// neither layout nor drawing.
	pub(crate) toggled: Option<bool>,
	/// What a control that holds a setting is set to now, as a screen reader reads it, or `None` for none. Like
	/// `role`, it changes neither layout nor drawing.
	pub(crate) value: Option<std::borrow::Cow<'static, str>>,
	/// The system pointer shape over the container and its descendants that set none, or `None` to take its parent's.
	/// It changes neither layout nor drawing, so it stays out of [`ContainerProperties`].
	pub(crate) pointer: Option<crate::rendering::Pointer>,
}

/// The `Container` struct is the retained state of a box that lays out, clips, and paints its children.
///
/// The engine owns every container. Declare one with [`crate::ui::ElementSlot::container`] and edit it with
/// [`crate::ui::EvaluationContext::update_container`]; both hand you [`crate::ui::Properties`] setters.
pub struct Container {
	/// The logical width: the space the container takes in its parent's flow and offers its children.
	pub width: Sizing,
	/// The logical height; see [`Self::width`].
	pub height: Sizing,
	/// The display width: the width the container is painted and clips its descendants at, resolved against the
	/// logical width and anchored at its top-left corner. Animate it instead of [`Self::width`] to resize what is seen
	/// without moving the children or the hit box.
	pub display_width: Sizing,
	/// The display height; see [`Self::display_width`].
	pub display_height: Sizing,
	/// The corner radii, top left, top right, bottom right, then bottom left, in layout units; see `fitted_radii`.
	pub corner_radii: [f32; 4],
	pub corner_exponent: f32,
	pub depth: Depth,
	pub position: Position,
	/// The room kept inside the left and right edges, then inside the top and bottom ones, before the flow children.
	pub padding: Size,
	/// Set through the container properties' `flow`, which also counts the write in `flow_writes`.
	pub(crate) flow: utils::InlineCopyFn<FlowInput, FlowOutput>,
	/// How many times `flow` was set, which tells custom flows apart. See [`flow::FlowIdentity`].
	pub(crate) flow_writes: u32,
	/// Packed boolean flags (`clip`, `hit_testable`, `focusable`, `draggable`, `focus_wraps`).
	pub(crate) flags: ContainerFlags,
	/// Cold, rarely-set container fields allocated on first use.
	pub(crate) extras: Option<Box<ContainerExtras>>,
}

/// Every container layout/clip property, compared to prove an edit changed nothing.
#[derive(Clone, PartialEq)]
pub(crate) struct ContainerProperties {
	pub(crate) width: Sizing,
	pub(crate) height: Sizing,
	pub(crate) display_width: Sizing,
	pub(crate) display_height: Sizing,
	pub(crate) corner_radii: [f32; 4],
	pub(crate) corner_exponent: f32,
	pub(crate) shape: Option<ContainerShape>,
	pub(crate) depth: Depth,
	pub(crate) position: Position,
	pub(crate) clip: bool,
	pub(crate) hit_testable: bool,
	pub(crate) padding: Size,
	pub(crate) flow: flow::FlowIdentity,
	pub(crate) visual_center: Option<[f32; 2]>,
}

impl Container {
	#[inline]
	pub fn clip(&self) -> bool {
		self.flags.contains(ContainerFlags::CLIP)
	}

	#[inline]
	pub(crate) fn set_clip(&mut self, enabled: bool) {
		self.flags.set(ContainerFlags::CLIP, enabled);
	}

	#[inline]
	pub(crate) fn set_hit_testable(&mut self, enabled: bool) {
		self.flags.set(ContainerFlags::HIT_TESTABLE, enabled);
	}

	#[inline]
	pub(crate) fn focusable(&self) -> bool {
		self.flags.contains(ContainerFlags::FOCUSABLE)
	}

	#[inline]
	pub(crate) fn set_focusable(&mut self, enabled: bool) {
		self.flags.set(ContainerFlags::FOCUSABLE, enabled);
	}

	#[inline]
	pub(crate) fn draggable(&self) -> bool {
		self.flags.contains(ContainerFlags::DRAGGABLE)
	}

	#[inline]
	pub(crate) fn set_draggable(&mut self, enabled: bool) {
		self.flags.set(ContainerFlags::DRAGGABLE, enabled);
	}

	#[inline]
	pub(crate) fn focus_wraps(&self) -> bool {
		self.flags.contains(ContainerFlags::FOCUS_WRAPS)
	}

	#[inline]
	pub(crate) fn set_focus_wraps(&mut self, enabled: bool) {
		self.flags.set(ContainerFlags::FOCUS_WRAPS, enabled);
	}

	#[inline]
	pub(crate) fn shape(&self) -> Option<ContainerShape> {
		self.extras.as_deref().and_then(|extras| extras.shape)
	}

	#[inline]
	pub(crate) fn set_shape(&mut self, shape: Option<ContainerShape>) {
		if shape.is_some() || self.extras.is_some() {
			self.extras.get_or_insert_with(Default::default).shape = shape;
		}
	}

	#[inline]
	pub fn visual_center(&self) -> Option<[f32; 2]> {
		self.extras.as_deref().and_then(|extras| extras.visual_center)
	}

	#[inline]
	pub(crate) fn set_visual_center(&mut self, visual_center: Option<[f32; 2]>) {
		if visual_center.is_some() || self.extras.is_some() {
			self.extras.get_or_insert_with(Default::default).visual_center = visual_center;
		}
	}

	#[inline]
	pub(crate) fn placement(&self) -> Option<crate::ui::Spring> {
		self.extras.as_deref().and_then(|extras| extras.placement)
	}

	#[inline]
	pub(crate) fn set_placement(&mut self, placement: Option<crate::ui::Spring>) {
		if placement.is_some() || self.extras.is_some() {
			self.extras.get_or_insert_with(Default::default).placement = placement;
		}
	}

	#[inline]
	pub(crate) fn scroll(&self) -> Option<crate::ui::Scroll> {
		self.extras.as_deref().and_then(|extras| extras.scroll)
	}

	#[inline]
	pub(crate) fn set_scroll(&mut self, scroll: Option<crate::ui::Scroll>) {
		if scroll.is_some() || self.extras.is_some() {
			self.extras.get_or_insert_with(Default::default).scroll = scroll;
		}
	}

	#[inline]
	pub(crate) fn role(&self) -> Option<accesskit::Role> {
		self.extras.as_deref().and_then(|extras| extras.role)
	}

	#[inline]
	pub(crate) fn set_role(&mut self, role: Option<accesskit::Role>) {
		if role.is_some() || self.extras.is_some() {
			self.extras.get_or_insert_with(Default::default).role = role;
		}
	}

	#[inline]
	pub(crate) fn label(&self) -> Option<&str> {
		self.extras.as_deref().and_then(|extras| extras.label.as_deref())
	}

	#[inline]
	pub(crate) fn set_label(&mut self, label: Option<std::borrow::Cow<'static, str>>) {
		if label.is_some() || self.extras.is_some() {
			self.extras.get_or_insert_with(Default::default).label = label;
		}
	}

	#[inline]
	pub(crate) fn toggled(&self) -> Option<bool> {
		self.extras.as_deref().and_then(|extras| extras.toggled)
	}

	#[inline]
	pub(crate) fn set_toggled(&mut self, toggled: Option<bool>) {
		if toggled.is_some() || self.extras.is_some() {
			self.extras.get_or_insert_with(Default::default).toggled = toggled;
		}
	}

	#[inline]
	pub(crate) fn value(&self) -> Option<&str> {
		self.extras.as_deref().and_then(|extras| extras.value.as_deref())
	}

	#[inline]
	pub(crate) fn set_value(&mut self, value: Option<std::borrow::Cow<'static, str>>) {
		if value.is_some() || self.extras.is_some() {
			self.extras.get_or_insert_with(Default::default).value = value;
		}
	}

	#[inline]
	pub fn pointer(&self) -> Option<crate::rendering::Pointer> {
		self.extras.as_deref().and_then(|extras| extras.pointer)
	}

	#[inline]
	pub(crate) fn set_pointer(&mut self, pointer: Option<crate::rendering::Pointer>) {
		if pointer.is_some() || self.extras.is_some() {
			self.extras.get_or_insert_with(Default::default).pointer = pointer;
		}
	}

	/// Returns the layout/clip properties compared across edits.
	pub(crate) fn properties(&self) -> ContainerProperties {
		ContainerProperties {
			width: self.width,
			height: self.height,
			display_width: self.display_width,
			display_height: self.display_height,
			corner_radii: self.corner_radii,
			corner_exponent: self.corner_exponent,
			shape: self.shape(),
			depth: self.depth,
			position: self.position.clone(),
			clip: self.clip(),
			hit_testable: self.takes_hits(),
			padding: self.padding,
			flow: self.flow_identity(),
			visual_center: self.visual_center(),
		}
	}

	/// Whether hits stop at the container: when it's hit testable, or when it scrolls, so a press or a scroll on the
	/// room between its children still reaches it.
	pub(crate) fn takes_hits(&self) -> bool {
		self.flags.contains(ContainerFlags::HIT_TESTABLE) || self.scroll().is_some()
	}

	/// Identifies the flow, so edits that leave it alone keep the retained placement.
	pub(crate) fn flow_identity(&self) -> flow::FlowIdentity {
		flow::identity(&self.flow, self.flow_writes)
	}

	/// Subtracts padding on both sides of each axis for inner flow space.
	pub(crate) fn inner_size(&self, size: Size) -> Size {
		Size::new(
			(size.x() - self.padding.x() * 2.0).max(0.0),
			(size.y() - self.padding.y() * 2.0).max(0.0),
		)
	}
}

impl Default for Container {
	fn default() -> Self {
		Self {
			width: Sizing::full(),
			height: Sizing::full(),
			display_width: Sizing::full(),
			display_height: Sizing::full(),
			corner_radii: [0.0; 4],
			corner_exponent: 2.0,
			depth: Depth::default(),
			position: Position::default(),
			padding: Size::new(0, 0),
			flow: utils::InlineCopyFn::<FlowInput, FlowOutput>::new(flow::grid),
			flow_writes: 0,
			flags: ContainerFlags(ContainerFlags::CLIP),
			extras: None,
		}
	}
}

/// Fits corner `radii`, top left, top right, bottom right, bottom left, to a `width` by `height` box as CSS does: a
/// negative or non-finite radius counts as 0, and where two radii on one side add up to more than that side, all four
/// scale down by the same factor until they fit.
pub(crate) fn fitted_radii(radii: [f32; 4], width: f32, height: f32) -> [f32; 4] {
	let radii = radii.map(|radius| if radius.is_finite() { radius.max(0.0) } else { 0.0 });
	let [top_left, top_right, bottom_right, bottom_left] = radii;
	// Each side's length over the radii that share it; a side without radii needs no scaling.
	let fit = |length: f32, sum: f32| if sum > 0.0 { length.max(0.0) / sum } else { f32::INFINITY };
	let factor = fit(width, top_left + top_right)
		.min(fit(width, bottom_left + bottom_right))
		.min(fit(height, top_left + bottom_left))
		.min(fit(height, top_right + bottom_right))
		.min(1.0);
	radii.map(|radius| radius * factor)
}

/// The corners of a border's inner edge, as CSS draws them, for outer corner `radii` and side `widths`, top, right,
/// bottom, left: each corner is elliptical, its outer radius less the adjacent left or right width across and less the
/// adjacent top or bottom width down, each at least 0. Returns (across, down) for top left, top right, bottom right,
/// then bottom left.
pub(crate) fn inner_corners(radii: [f32; 4], widths: [f32; 4]) -> [[f32; 2]; 4] {
	let [top, right, bottom, left] = widths;
	let inner = |radius: f32, across: f32, down: f32| [(radius - across).max(0.0), (radius - down).max(0.0)];
	[
		inner(radii[0], left, top),
		inner(radii[1], right, top),
		inner(radii[2], right, bottom),
		inner(radii[3], left, bottom),
	]
}

#[cfg(test)]
mod corner_tests {
	use super::*;

	#[test]
	fn radii_that_overlap_on_a_side_scale_down_together() {
		assert_eq!(
			fitted_radii([10.0; 4], 100.0, 100.0),
			[10.0; 4],
			"radii that fit keep their size"
		);
		assert_eq!(
			fitted_radii([40.0; 4], 60.0, 100.0),
			[30.0; 4],
			"a uniform radius stops at half the shorter side"
		);
		assert_eq!(fitted_radii([60.0, 40.0, 0.0, 0.0], 50.0, 100.0), [30.0, 20.0, 0.0, 0.0]);
		assert_eq!(fitted_radii([-4.0, f32::NAN, 3.0, 0.0], 10.0, 10.0), [0.0, 0.0, 3.0, 0.0]);
	}

	#[test]
	fn an_inner_corner_loses_each_adjacent_width_on_its_own_axis() {
		assert_eq!(
			inner_corners([10.0; 4], [2.0, 4.0, 6.0, 8.0]),
			[[2.0, 8.0], [6.0, 8.0], [6.0, 4.0], [2.0, 4.0]]
		);
		assert_eq!(
			inner_corners([3.0; 4], [5.0; 4]),
			[[0.0, 0.0]; 4],
			"a wide border squares the inner corner"
		);
	}

	#[test]
	fn trapezoid_insets_scale_down_when_they_exceed_an_edge() {
		assert_eq!(
			Trapezoid::horizontal(20.0, 20.0).fitted(100.0, 50.0),
			[20.0, 20.0, 0.0, 0.0],
			"insets that fit keep their size"
		);
		assert_eq!(
			Trapezoid::new().left(60.0).right(40.0).fitted(50.0, 100.0),
			[30.0, 20.0, 0.0, 0.0],
			"overlapping insets scale down together along the horizontal axis"
		);
		assert_eq!(
			Trapezoid::vertical(40.0, 40.0).fitted(100.0, 60.0),
			[30.0, 0.0, 0.0, 30.0],
			"vertical trapezoids fit against the height"
		);
		assert_eq!(
			Trapezoid::new().left(f32::NAN).right(-10.0).fitted(100.0, 50.0),
			[0.0, 0.0, 10.0, 0.0]
		);

		// 45° on a 100x50 box pulls each top corner inward by height * tan(45°) = 50.
		let deg = Trapezoid::new().left_degrees(45.0).right_degrees(45.0).fitted(100.0, 50.0);
		assert!((deg[0] - 50.0).abs() < 0.001);
		assert!((deg[1] - 50.0).abs() < 0.001);
		assert_eq!((deg[2], deg[3]), (0.0, 0.0));

		// Parallelogram slanted 45° right on a 100x20 box: top-left +20, bottom-right +20.
		let slant = Trapezoid::slant_degrees(45.0).fitted(100.0, 20.0);
		assert!((slant[0] - 20.0).abs() < 0.001);
		assert_eq!(slant[1], 0.0);
		assert!((slant[2] - 20.0).abs() < 0.001);
		assert_eq!(slant[3], 0.0);
	}

	#[test]
	fn trapezoid_contains_matches_horizontal_vertical_slant_and_triangle() {
		// Top narrowed by 20 on each side in a 100x50 box: top spans [20, 80], bottom spans [0, 100].
		let tab = Trapezoid::new().left(20.0).right(20.0);
		assert!(tab.contains(50.0, 25.0, 100.0, 50.0));
		assert!(!tab.contains(5.0, 5.0, 100.0, 50.0));
		assert!(!tab.contains(95.0, 5.0, 100.0, 50.0));
		assert!(tab.contains(5.0, 45.0, 100.0, 50.0));
		assert!(tab.contains(95.0, 45.0, 100.0, 50.0));

		// Vertical trapezoid: right edge narrowed by 20 at top and bottom in a 50x100 box.
		let side_tab = Trapezoid::new().top(-20.0).bottom(-20.0);
		assert!(side_tab.contains(25.0, 50.0, 50.0, 100.0));
		assert!(side_tab.contains(5.0, 5.0, 50.0, 100.0));
		assert!(!side_tab.contains(45.0, 5.0, 50.0, 100.0));
		assert!(!side_tab.contains(45.0, 95.0, 50.0, 100.0));

		// Slanted parallelogram: top [20, 100], bottom [0, 80].
		let slant = Trapezoid::slant(20.0);
		assert!(!slant.contains(5.0, 5.0, 100.0, 50.0));
		assert!(slant.contains(95.0, 5.0, 100.0, 50.0));
		assert!(slant.contains(5.0, 45.0, 100.0, 50.0));
		assert!(!slant.contains(95.0, 45.0, 100.0, 50.0));

		// Degenerate top edge forms a 45° triangle with apex at (50, 0).
		let triangle = Trapezoid::new().left_degrees(45.0).right_degrees(45.0);
		assert!(triangle.contains(50.0, 25.0, 100.0, 50.0));
		assert!(!triangle.contains(20.0, 10.0, 100.0, 50.0));
		assert!(!triangle.contains(80.0, 10.0, 100.0, 50.0));
	}
}
