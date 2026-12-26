use std::alloc::Allocator;

use crate::ui::geometry::Sizing;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurvePoint {
	pub x: f32,
	pub y: f32,
}

impl CurvePoint {
	pub fn new(x: f32, y: f32) -> Self {
		Self { x, y }
	}

	pub(crate) fn is_finite(self) -> bool {
		self.x.is_finite() && self.y.is_finite()
	}
}

impl From<(f32, f32)> for CurvePoint {
	fn from(value: (f32, f32)) -> Self {
		Self::new(value.0, value.1)
	}
}

#[derive(Debug, Clone, PartialEq)]
pub enum CurveSegment {
	Line {
		from: CurvePoint,
		to: CurvePoint,
	},
	Quadratic {
		from: CurvePoint,
		control: CurvePoint,
		to: CurvePoint,
	},
	Cubic {
		from: CurvePoint,
		control0: CurvePoint,
		control1: CurvePoint,
		to: CurvePoint,
	},
}

impl CurveSegment {
	/// Returns the farthest any point is from the same point of `other`, or `None` when that's another kind of segment.
	pub(crate) fn farthest(&self, other: &Self) -> Option<f32> {
		// Every kind's points, the last one repeated to fill the array.
		let points = |segment: &Self| match *segment {
			Self::Line { from, to } => [from, to, to, to],
			Self::Quadratic { from, control, to } => [from, control, to, to],
			Self::Cubic {
				from,
				control0,
				control1,
				to,
			} => [from, control0, control1, to],
		};
		(std::mem::discriminant(self) == std::mem::discriminant(other)).then(|| {
			std::iter::zip(points(self), points(other))
				.map(|(a, b)| (a.x - b.x).hypot(a.y - b.y))
				.fold(0.0, f32::max)
		})
	}

	/// Returns the segment with `map` applied to every point.
	pub(crate) fn map(&self, map: impl Fn(CurvePoint) -> CurvePoint) -> Self {
		match *self {
			CurveSegment::Line { from, to } => CurveSegment::Line {
				from: map(from),
				to: map(to),
			},
			CurveSegment::Quadratic { from, control, to } => CurveSegment::Quadratic {
				from: map(from),
				control: map(control),
				to: map(to),
			},
			CurveSegment::Cubic {
				from,
				control0,
				control1,
				to,
			} => CurveSegment::Cubic {
				from: map(from),
				control0: map(control0),
				control1: map(control1),
				to: map(to),
			},
		}
	}

	/// Appends the segment as a polyline, mapping each control point first and
	/// subdividing until the curve stays within `tolerance` of its spans.
	///
	/// Rendering maps points into pixels and hit testing into layout units, so
	/// both flatten the same way. Non-finite points are skipped.
	pub(crate) fn flatten<A: Allocator>(
		&self,
		map: impl Fn(CurvePoint) -> CurvePoint,
		tolerance: f32,
		points: &mut Vec<CurvePoint, A>,
	) {
		match *self {
			CurveSegment::Line { from, to } => {
				for point in [map(from), map(to)] {
					if point.is_finite() {
						points.push(point);
					}
				}
			}
			CurveSegment::Quadratic { from, control, to } => {
				let (from, control, to) = (map(from), map(control), map(to));
				if from.is_finite() && control.is_finite() && to.is_finite() {
					points.push(from);
					flatten_quadratic(from, control, to, tolerance, 0, points);
				}
			}
			CurveSegment::Cubic {
				from,
				control0,
				control1,
				to,
			} => {
				let (from, control0, control1, to) = (map(from), map(control0), map(control1), map(to));
				if from.is_finite() && control0.is_finite() && control1.is_finite() && to.is_finite() {
					points.push(from);
					flatten_cubic(from, control0, control1, to, tolerance, 0, points);
				}
			}
		}
	}
}

fn flatten_quadratic<A: Allocator>(
	from: CurvePoint,
	control: CurvePoint,
	to: CurvePoint,
	tolerance: f32,
	depth: u32,
	points: &mut Vec<CurvePoint, A>,
) {
	if depth >= 12 || point_line_distance(control, from, to) <= tolerance {
		points.push(to);
		return;
	}

	let from_control = midpoint(from, control);
	let control_to = midpoint(control, to);
	let mid = midpoint(from_control, control_to);
	flatten_quadratic(from, from_control, mid, tolerance, depth + 1, points);
	flatten_quadratic(mid, control_to, to, tolerance, depth + 1, points);
}

fn flatten_cubic<A: Allocator>(
	from: CurvePoint,
	control0: CurvePoint,
	control1: CurvePoint,
	to: CurvePoint,
	tolerance: f32,
	depth: u32,
	points: &mut Vec<CurvePoint, A>,
) {
	if depth >= 12 || point_line_distance(control0, from, to).max(point_line_distance(control1, from, to)) <= tolerance {
		points.push(to);
		return;
	}

	let p01 = midpoint(from, control0);
	let p12 = midpoint(control0, control1);
	let p23 = midpoint(control1, to);
	let p012 = midpoint(p01, p12);
	let p123 = midpoint(p12, p23);
	let mid = midpoint(p012, p123);
	flatten_cubic(from, p01, p012, mid, tolerance, depth + 1, points);
	flatten_cubic(mid, p123, p23, to, tolerance, depth + 1, points);
}

fn midpoint(a: CurvePoint, b: CurvePoint) -> CurvePoint {
	CurvePoint::new((a.x + b.x) * 0.5, (a.y + b.y) * 0.5)
}

/// Distance from `point` to the infinite line through `from` and `to`.
fn point_line_distance(point: CurvePoint, from: CurvePoint, to: CurvePoint) -> f32 {
	let dx = to.x - from.x;
	let dy = to.y - from.y;
	let length = dx.hypot(dy);
	if length <= 0.0001 {
		return (point.x - from.x).hypot(point.y - from.y);
	}
	((point.x - from.x) * dy - (point.y - from.y) * dx).abs() / length
}

/// The `CurvePath` struct holds the segments and the box of an outline built outside the engine, such as one parsed
/// from SVG path data.
///
/// Build it with [`Self::push_line`], [`Self::push_cubic`], and [`Self::push`], then hand it to a curve or path
/// element with [`crate::ui::Properties::outline`].
#[derive(Debug, Clone, PartialEq)]
pub struct CurvePath {
	pub(crate) segments: Vec<CurveSegment>,
	pub(crate) width: Sizing,
	pub(crate) height: Sizing,
}

impl CurvePath {
	pub fn new(width: Sizing, height: Sizing) -> Self {
		Self {
			segments: Vec::new(),
			width,
			height,
		}
	}

	pub fn push(&mut self, segment: CurveSegment) {
		self.segments.push(segment);
	}

	pub fn push_line(&mut self, from: impl Into<CurvePoint>, to: impl Into<CurvePoint>) {
		self.push(CurveSegment::Line {
			from: from.into(),
			to: to.into(),
		});
	}

	pub fn push_cubic(
		&mut self,
		from: impl Into<CurvePoint>,
		control0: impl Into<CurvePoint>,
		control1: impl Into<CurvePoint>,
		to: impl Into<CurvePoint>,
	) {
		self.push(CurveSegment::Cubic {
			from: from.into(),
			control0: control0.into(),
			control1: control1.into(),
			to: to.into(),
		});
	}

	pub fn segments(&self) -> &[CurveSegment] {
		&self.segments
	}
}

/// The `Curve` struct is the retained state of a stroked open outline, such as a wire between two nodes.
///
/// The engine owns every curve. Declare one with [`crate::ui::ElementSlot::curve`] and edit it with
/// [`crate::ui::EvaluationContext::update_curve`].
pub struct Curve {
	pub(crate) path: CurvePath,
	pub(crate) hit_width: Option<f32>,
}

impl Curve {
	/// Creates a full-size curve with no segments.
	pub(crate) fn new() -> Self {
		Self {
			path: CurvePath::new(Sizing::full(), Sizing::full()),
			hit_width: None,
		}
	}

	/// Curves repaint from their segments on every change, so there is nothing to record; see
	/// [`super::path::Path::outline_changed`], which a path needs to repack.
	pub(crate) fn outline_changed(&mut self) {}

	pub fn hit_width(&self) -> Option<f32> {
		self.hit_width
	}

	pub fn path(&self) -> &CurvePath {
		&self.path
	}
}

/// The `FlattenedCurve` struct keeps a hit-testable curve's polyline between layouts, so a curve that only moves is
/// not flattened again.
///
/// Hit testing keeps one per curve and refreshes it with [`Self::update`] before reading [`Self::points`].
#[derive(Default)]
pub(crate) struct FlattenedCurve {
	/// The element revision and scale the points were flattened for; `None` before the first flatten.
	key: Option<(u64, [f32; 2])>,
	pub(crate) points: Vec<CurvePoint>,
}

impl FlattenedCurve {
	/// Layout distance a flattened curve may stray from its true shape for hit testing.
	const TOLERANCE: f32 = 0.25;

	/// Returns the curve's flattened points placed at `origin`, flattening `segments` again first when the element's
	/// `revision` or `scale` changed since the last flatten.
	pub(crate) fn locations(
		&mut self,
		revision: u64,
		segments: &[CurveSegment],
		scale: [f32; 2],
		origin: (f32, f32),
	) -> impl Iterator<Item = crate::ui::Location> + '_ {
		self.update(revision, segments, scale);
		self.points
			.iter()
			.map(move |point| crate::ui::Location::new(origin.0 + point.x, origin.1 + point.y))
	}

	/// Flattens `segments` again only when the element's `revision` or its effective `scale` changed.
	///
	/// The revision advances on every edit of the element, so any segment change is caught without comparing them.
	pub(crate) fn update(&mut self, revision: u64, segments: &[CurveSegment], scale: [f32; 2]) {
		if self.key == Some((revision, scale)) {
			return;
		}
		self.key = Some((revision, scale));
		self.points.clear();
		for segment in segments {
			segment.flatten(
				|point| CurvePoint::new(point.x * scale[0], point.y * scale[1]),
				Self::TOLERANCE,
				&mut self.points,
			);
		}
	}
}
