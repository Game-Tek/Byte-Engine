//! Box geometry and sizing values that elements are declared and laid out with.

pub(super) mod point;
pub mod scale;
pub mod transform;
pub(super) mod vector;
use crate::ui::flow::{Location3, Offset, Size};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Depth {
	Relative(i32),
	Absolute(i32),
}

/// Extra placement constraints for [`Position::Absolute`]: fallback places and keep-out box.
///
/// Boxed out of [`Position`] so the common flow and simple absolute cases stay compact and allocation-free.
#[derive(Debug, Clone, PartialEq)]
pub struct AbsoluteExtras {
	/// The places layout tries after `x` and `y`, filled from the front; see [`Position::or`].
	pub fallbacks: [Option<(Anchor, Anchor)>; 3],
	/// The box no place may overlap, in layout units from the viewport's top-left corner; see
	/// [`Position::clear_of`].
	pub keep_out: Option<Geometry>,
}

/// The `Position` enum lets a container leave its parent's flow and sit at a fixed spot in the parent's box, such as a
/// badge in a card's corner or a heads-up display pinned to the window's bottom-right corner.
///
/// Set it with `Properties::position`.
#[derive(Debug, Clone, PartialEq)]
pub enum Position {
	Flow,
	Absolute {
		x: Anchor,
		y: Anchor,
		/// Fallback places and keep-out box, allocated only when [`Position::or`] or [`Position::clear_of`] is used.
		extras: Option<Box<AbsoluteExtras>>,
	},
}

impl Position {
	pub fn flow() -> Self {
		Self::Flow
	}

	/// Places the container at an offset from its parent's top-left corner.
	pub fn absolute(x: impl Into<f64>, y: impl Into<f64>) -> Self {
		Self::anchored(Anchor::Start(x.into() as f32), Anchor::Start(y.into() as f32))
	}

	/// Places the container against its parent's box with one [`Anchor`] per axis, so it follows the parent's size.
	///
	/// Next, to keep the container from landing under the pointer, add other places with [`Self::or`] and the box to
	/// stay clear of with [`Self::clear_of`].
	pub fn anchored(x: Anchor, y: Anchor) -> Self {
		Self::Absolute { x, y, extras: None }
	}

	/// Adds a place layout tries when the ones before it would put the container over the box given to
	/// [`Self::clear_of`], such as the opposite corner for a notification. A position holds up to three; layout tries
	/// them in the order added. See [Fallbacks](/docs/reference/gui/layout#fallbacks).
	///
	/// Next, call [`Self::clear_of`]; without a box to stay clear of, layout never tries a fallback.
	pub fn or(mut self, x: Anchor, y: Anchor) -> Self {
		if let Self::Absolute { extras, .. } = &mut self {
			let extras = extras.get_or_insert_with(|| {
				Box::new(AbsoluteExtras {
					fallbacks: [None; 3],
					keep_out: None,
				})
			});
			let free = extras.fallbacks.iter_mut().find(|pair| pair.is_none());
			debug_assert!(
				free.is_some(),
				"A position was given a fourth fallback. The most likely cause is a list of places longer than a position holds. Keep the three most useful fallbacks."
			);
			if let Some(free) = free {
				*free = Some((x, y));
			}
		}
		self
	}

	/// Sets the box the container stays clear of, in layout units from the viewport's top-left corner: layout takes
	/// the first of this position's places, its own and then those added with [`Self::or`], that doesn't overlap it.
	///
	/// Pass a [`crate::ui::UiPoint`] to stay clear of one spot, such as the pointer position read once with
	/// [`crate::ui::EvaluationContext::pointer`] before the container is declared. The position keeps the box it was
	/// given, so the container doesn't move away when the pointer later moves onto it.
	///
	/// Next, read which place layout took with [`crate::ui::EvaluationContext::position_choice`].
	pub fn clear_of(mut self, keep_out: impl Into<Geometry>) -> Self {
		if let Self::Absolute { extras, .. } = &mut self {
			let extras = extras.get_or_insert_with(|| {
				Box::new(AbsoluteExtras {
					fallbacks: [None; 3],
					keep_out: None,
				})
			});
			extras.keep_out = Some(keep_out.into());
		}
		self
	}

	/// Resolves an absolute position for a container of size `child` in a parent box of size `parent` at `origin`,
	/// in layout units: the container's offset and the index of the place taken, 0 for the position's own. Returns
	/// `None` for a position in the flow.
	///
	/// A container's size doesn't depend on which place it takes, so every candidate is tested with the same `child`.
	#[inline]
	pub(crate) fn resolve(&self, origin: Offset, parent: Size, child: Size) -> Option<(Offset, u8)> {
		let Self::Absolute { x, y, extras } = self else {
			return None;
		};
		let at = |(x, y): (Anchor, Anchor)| {
			Offset::new(
				origin.x() + x.offset(parent.x(), child.x()),
				origin.y() + y.offset(parent.y(), child.y()),
			)
		};
		let own = at((*x, *y));
		let Some(extras) = extras.as_deref() else {
			return Some((own, 0));
		};
		let Some(keep_out) = extras.keep_out else {
			return Some((own, 0));
		};
		// Strict comparisons, so boxes that only touch don't overlap and a box without area overlaps when inside.
		let clear = |offset: Offset| {
			!(keep_out.x() < offset.x() + child.x()
				&& keep_out.right() > offset.x()
				&& keep_out.y() < offset.y() + child.y()
				&& keep_out.bottom() > offset.y())
		};
		if clear(own) {
			return Some((own, 0));
		}
		let fallback = extras
			.fallbacks
			.iter()
			.flatten()
			.enumerate()
			.map(|(index, &pair)| (at(pair), index as u8 + 1))
			.find(|&(offset, _)| clear(offset));
		// With no clear place, the container stays where it was asked to be.
		Some(fallback.unwrap_or((own, 0)))
	}
}

/// The `Anchor` enum picks which part of the parent's box an absolutely positioned container measures from on one
/// axis, so it can stay against an edge or centered however the parent resizes.
///
/// Each variant pairs a point of the parent's box with the same point of the container's box and holds a distance in
/// layout units. Use it with [`Position::anchored`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Anchor {
	/// From the parent's left or top edge to the container's; a positive distance moves right or down.
	Start(f32),
	/// From the parent's center to the container's; a positive distance moves right or down.
	Center(f32),
	/// From the parent's right or bottom edge to the container's; a positive distance moves left or up, into the parent.
	End(f32),
}

impl Anchor {
	/// Resolves this anchor to the container's offset from the parent's start edge on one axis.
	#[inline]
	pub(crate) fn offset(self, parent: f32, child: f32) -> f32 {
		let finite = |distance: f32| if distance.is_finite() { distance } else { 0.0 };
		match self {
			Self::Start(distance) => finite(distance),
			Self::Center(distance) => (parent - child) * 0.5 + finite(distance),
			Self::End(distance) => parent - child - finite(distance),
		}
	}
}

impl Default for Position {
	fn default() -> Self {
		Self::flow()
	}
}

impl From<(i32, i32)> for Position {
	fn from((x, y): (i32, i32)) -> Self {
		Self::absolute(x, y)
	}
}

impl From<(u32, u32)> for Position {
	fn from((x, y): (u32, u32)) -> Self {
		Self::absolute(x, y)
	}
}

impl From<(f32, f32)> for Position {
	fn from((x, y): (f32, f32)) -> Self {
		Self::absolute(x, y)
	}
}

impl From<point::UiPoint> for Geometry {
	/// A box without area at `point`, such as the pointer's position for [`Position::clear_of`].
	fn from(point: point::UiPoint) -> Self {
		Self::new(Location3::new(point.x, point.y, 0), Size::new(0, 0))
	}
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Geometry {
	pub position: Location3,
	pub size: Size,
}

impl Geometry {
	pub fn new(position: Location3, size: Size) -> Self {
		Self { position, size }
	}

	pub fn x(&self) -> f32 {
		self.position.x()
	}

	pub fn y(&self) -> f32 {
		self.position.y()
	}

	pub fn z(&self) -> u32 {
		self.position.z()
	}

	pub fn width(&self) -> f32 {
		self.size.x()
	}

	pub fn height(&self) -> f32 {
		self.size.y()
	}

	pub fn right(&self) -> f32 {
		self.x() + self.width()
	}

	pub fn bottom(&self) -> f32 {
		self.y() + self.height()
	}

	pub fn is_empty(&self) -> bool {
		self.width() <= 0.0 || self.height() <= 0.0
	}

	/// Returns the smallest rectangle containing both, keeping this depth.
	pub fn union(self, other: Self) -> Self {
		let left = self.x().min(other.x());
		let top = self.y().min(other.y());
		let right = self.right().max(other.right());
		let bottom = self.bottom().max(other.bottom());
		Self::new(Location3::new(left, top, self.z()), Size::new(right - left, bottom - top))
	}

	/// Moves the rectangle by `offset`, keeping its size and depth.
	pub fn translated(self, offset: crate::ui::Offset) -> Self {
		Self::new(
			Location3::new(self.x() + offset.x(), self.y() + offset.y(), self.z()),
			self.size,
		)
	}

	/// Grows every edge by `outset` layout units.
	pub fn expanded(self, outset: f32) -> Self {
		Self::new(
			Location3::new(self.x() - outset, self.y() - outset, self.z()),
			Size::new(self.width() + outset * 2.0, self.height() + outset * 2.0),
		)
	}

	pub fn intersect(self, other: Self) -> Option<Self> {
		let left = self.x().max(other.x());
		let top = self.y().max(other.y());
		let right = self.right().min(other.right());
		let bottom = self.bottom().min(other.bottom());

		if right <= left || bottom <= top {
			return None;
		}

		Some(Self::new(
			Location3::new(left, top, self.z()),
			Size::new(right - left, bottom - top),
		))
	}
}

impl Depth {
	pub fn relative(depth: i32) -> Self {
		Self::Relative(depth)
	}

	pub fn absolute(depth: i32) -> Self {
		Self::Absolute(depth)
	}
}

impl Default for Depth {
	fn default() -> Self {
		Self::relative(1)
	}
}

impl From<i16> for Depth {
	fn from(value: i16) -> Self {
		Self::relative(value.into())
	}
}

impl From<i32> for Depth {
	fn from(value: i32) -> Self {
		Self::relative(value)
	}
}

/// The `Sizing` enum says how one axis of an element's box is resolved during layout.
///
/// Pass it to `Properties::width` and
/// `Properties::height`, or to a container's display size through
/// `Properties::display_width`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sizing {
	/// A share of the space the parent offers: the numerator over the denominator.
	Relative(u16, u16),
	/// A fixed number of layout units.
	Absolute(f32),
	/// The extent of a container's flow children, for a panel or menu that should hug its content.
	///
	/// Only a container's logical width and height accept it. To animate a fit container's resize, pin its display
	/// size and follow `Context::extent_change`.
	Fit,
	/// An equal share of the space the parent flow's other children leave on its main axis, like a flexbox item that
	/// grows, such as a list between a header and a footer. Off the main axis, it counts as full.
	Fill,
}

impl Sizing {
	pub fn full() -> Self {
		Self::Relative(1, 1)
	}

	pub fn pixels(value: impl Into<f64>) -> Self {
		Self::Absolute(value.into() as f32)
	}

	/// Sizes a container's axis to its flow children; see [`Sizing::Fit`].
	pub fn fit() -> Self {
		Self::Fit
	}

	/// Sizes an axis to what the parent flow's other children leave; see [`Sizing::Fill`].
	pub fn fill() -> Self {
		Self::Fill
	}

	/// Resolves a relative or absolute sizing against `available` layout units.
	///
	/// Layout resolves [`Sizing::Fit`] from the children instead. Anywhere else, it counts as full. A parent offers a
	/// [`Sizing::Fill`] child its share as the available space, so fill resolves as full.
	pub fn calculate(&self, available: f32) -> f32 {
		let available = if available.is_finite() { available } else { 0.0 };
		match self {
			Sizing::Fill => available,
			Sizing::Fit => {
				debug_assert!(
					false,
					"Fit sizing was used where it isn't accepted. The most likely cause is setting `Sizing::fit` on an image, curve, path, or display size, which have no children to fit. Use `Sizing::full` or a pixel size there instead."
				);
				available
			}
			Sizing::Relative(num, denom) => {
				if *denom == 0 {
					return 0.0;
				}
				let result = available * *num as f32 / *denom as f32;
				if result.is_finite() { result } else { 0.0 }
			}
			Sizing::Absolute(value) => {
				if value.is_finite() {
					*value
				} else {
					0.0
				}
			}
		}
	}
}

impl Default for Sizing {
	fn default() -> Self {
		Self::full()
	}
}

impl From<u32> for Sizing {
	fn from(val: u32) -> Self {
		Sizing::Absolute(val as f32)
	}
}

impl From<f32> for Sizing {
	fn from(val: f32) -> Self {
		Sizing::Absolute(val)
	}
}

#[cfg(test)]
mod tests {
	use super::Sizing;

	#[test]
	fn sizing_guards_zero_denominator_and_non_finite_values() {
		assert_eq!(Sizing::Relative(1, 0).calculate(100.0), 0.0);
		assert_eq!(Sizing::Absolute(f32::NAN).calculate(100.0), 0.0);
		assert_eq!(Sizing::Absolute(f32::INFINITY).calculate(100.0), 0.0);
		assert_eq!(Sizing::Absolute(f32::NEG_INFINITY).calculate(100.0), 0.0);
		assert_eq!(Sizing::Fill.calculate(f32::NAN), 0.0);
		assert_eq!(Sizing::Relative(1, 2).calculate(100.0), 50.0);
	}
}
