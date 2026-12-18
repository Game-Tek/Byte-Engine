//! What a render's paint covers of whatever is drawn under it, as the
//! [render output reference](/docs/reference/gui/rendering#render-output) specifies.

use smallvec::SmallVec;

use super::super::{ClipMask, Geometry, RenderElement, flow::Location3, flow::Size};
use crate::ui::{
	components::container::fitted_radii,
	style::{Color, EdgeFeather, LayerKind, uniform_scale},
};

/// The most rectangles each of a render's coverage lists holds; see [`super::Render::opaque`] and
/// [`super::Render::blurred`].
pub const MAX_COVERAGE_RECTS: usize = 8;

/// The `CoverageRects` type holds one coverage list of a render. Its inline capacity is the list's bound, so filling it
/// never allocates.
pub(crate) type CoverageRects = SmallVec<[Geometry; MAX_COVERAGE_RECTS]>;

/// Refills `opaque` and `blurred` with what the containers in `elements` cover inside a `viewport`-sized frame.
///
/// Only containers contribute: curves, paths, images, and text never cover a rectangle whole.
pub(super) fn cover(elements: &[RenderElement], viewport: Size, opaque: &mut CoverageRects, blurred: &mut CoverageRects) {
	opaque.clear();
	blurred.clear();
	let frame = Geometry::new(Location3::new(0, 0, 0), viewport);
	for element in elements {
		let (solid, blur) = element_coverage(element);
		if let Some(rect) = solid.and_then(|rect| rect.intersect(frame)) {
			insert_opaque(opaque, rect);
		}
		if let Some(rect) = blur.and_then(|rect| rect.intersect(frame)) {
			insert_blurred(blurred, rect);
		}
	}
}

/// Returns the rectangle `element` covers opaquely and the one it covers with a backdrop blur, each `None` when it
/// covers none.
fn element_coverage(element: &RenderElement) -> (Option<Geometry>, Option<Geometry>) {
	let placement = &element.placement;
	// Motion blur averages a moving element over its path, and a faded one lets the backdrop through, so neither
	// covers anything whole.
	if placement.motion != 0 || placement.opacity < 1.0 {
		return (None, None);
	}
	let scale = placement.scale;
	let display = Geometry::new(placement.position, placement.size);
	// Only an unturned rectangle keeps an axis-aligned interior; a sector or trapezoid has none of the box's corners.
	let solid_shape = placement.rotation.is_none() && element.sector.is_none() && element.trapezoid.is_none();
	let mut corners: Option<[[f32; 2]; 4]> = None;
	let mut solid: Option<Geometry> = None;
	let mut blur = None;
	let mut blur_seen = false;
	for layer in element.style.layers() {
		if !matches!(layer.kind, LayerKind::Fill) {
			continue;
		}
		let feather = layer.feather.scaled(scale);
		// Every fill with a blur radius skips painting; the first one blurs, as the render pass draws it.
		if layer.backdrop_blur_radius > 0.0 {
			if !std::mem::replace(&mut blur_seen, true)
				&& layer.backdrop_blur_radius * uniform_scale(scale) > 0.0
				&& blur_at_full_strength(&layer.color)
			{
				blur = inset(display, feather)
					.and_then(|rect| clipped(rect, placement.clip))
					.map(|rect| {
						// A turned blur covers the bounds of its turned box, which over-covers its corners.
						placement.rotation.map_or(rect, |rotation| rotation.geometry(rect))
					});
			}
			continue;
		}
		if !solid_shape || !paints_opaque(&layer.color) {
			continue;
		}
		let corners = *corners.get_or_insert_with(|| {
			if element.corner_radii == [0.0; 4] {
				[[0.0; 2]; 4]
			} else {
				let scale = uniform_scale(scale);
				fitted_radii(
					element.corner_radii.map(|radius| radius * scale),
					display.width(),
					display.height(),
				)
				.map(|radius| [radius, radius])
			}
		});
		let candidate = opaque_interior(display, feather, corners, placement.clip, placement.clip_mask);
		if candidate.is_some_and(|candidate| solid.is_none_or(|solid| area(candidate) > area(solid))) {
			solid = candidate;
		}
	}
	(solid, blur)
}

/// Returns the largest rectangle inside the rounded `display` box, faded in by `feather`, that `clip` and `mask` leave
/// whole, or `None` when nothing is left.
fn opaque_interior(
	display: Geometry,
	feather: EdgeFeather,
	corners: [[f32; 2]; 4],
	clip: Option<Geometry>,
	mask: Option<ClipMask>,
) -> Option<Geometry> {
	let own = bands(display, feather, corners);
	let Some(mask) = mask else {
		return own
			.into_iter()
			.flatten()
			.filter_map(|band| clipped(band, clip))
			.max_by(|a, b| area(*a).total_cmp(&area(*b)));
	};
	let masked = bands(mask.geometry, mask.feather, mask.corners);
	own.into_iter()
		.flatten()
		.flat_map(|band| masked.into_iter().flatten().filter_map(move |limit| band.intersect(limit)))
		.filter_map(|rect| clipped(rect, clip))
		.max_by(|a, b| area(*a).total_cmp(&area(*b)))
}

/// Returns the two bands of `rect` that leave out its rounded corners, after insetting it by `feather`: one spans the
/// full width and the other the full height. `corners` holds each corner's reach (across, down), top left, top right,
/// bottom right, bottom left.
///
/// A corner's curve, of any exponent, stays inside the square of its reach, so every pixel of either band is fully
/// inside the rounded shape.
fn bands(rect: Geometry, feather: EdgeFeather, corners: [[f32; 2]; 4]) -> [Option<Geometry>; 2] {
	let Some(rect) = inset(rect, feather) else {
		return [None, None];
	};
	if corners == [[0.0; 2]; 4] {
		return [Some(rect), None];
	}
	let [top_left, top_right, bottom_right, bottom_left] = corners;
	let wide = from_edges(
		rect.x(),
		rect.y() + top_left[1].max(top_right[1]),
		rect.right(),
		rect.bottom() - bottom_left[1].max(bottom_right[1]),
	);
	let tall = from_edges(
		rect.x() + top_left[0].max(bottom_left[0]),
		rect.y(),
		rect.right() - top_right[0].max(bottom_right[0]),
		rect.bottom(),
	);
	[wide, tall]
}

/// Returns `rect` with each edge moved in by its `feather` width, or `None` when nothing is left.
fn inset(rect: Geometry, feather: EdgeFeather) -> Option<Geometry> {
	from_edges(
		rect.x() + feather.left,
		rect.y() + feather.top,
		rect.right() - feather.right,
		rect.bottom() - feather.bottom,
	)
}

/// Returns the part of `rect` inside `clip`, or `rect` itself without one.
fn clipped(rect: Geometry, clip: Option<Geometry>) -> Option<Geometry> {
	match clip {
		Some(clip) => rect.intersect(clip),
		None => Some(rect),
	}
}

/// Makes the rectangle between the given edges, or `None` when it is empty.
fn from_edges(left: f32, top: f32, right: f32, bottom: f32) -> Option<Geometry> {
	(right > left && bottom > top).then(|| Geometry::new(Location3::new(left, top, 0), Size::new(right - left, bottom - top)))
}

/// Reports whether a fill of `color` hides everything under it: a plain color or a gradient with alpha 1 at every
/// stop. A material's alpha is only known to its shader.
fn paints_opaque(color: &Color) -> bool {
	match color {
		Color::Value(rgba) => rgba.a >= 1.0,
		Color::Gradient(gradient) => gradient.start.a >= 1.0 && gradient.end.a >= 1.0,
		Color::Material(_) => false,
	}
}

/// Reports whether a backdrop blur layer of `color` replaces the backdrop whole: the render pass draws the blur with a
/// plain color's alpha, a gradient's start alpha, or full strength for a material.
fn blur_at_full_strength(color: &Color) -> bool {
	match color {
		Color::Value(rgba) => rgba.a >= 1.0,
		Color::Gradient(gradient) => gradient.start.a >= 1.0,
		Color::Material(_) => true,
	}
}

fn area(rect: Geometry) -> f32 {
	rect.width() * rect.height()
}

/// Reports whether `outer` holds all of `inner`.
fn contains(outer: Geometry, inner: Geometry) -> bool {
	outer.x() <= inner.x() && outer.y() <= inner.y() && outer.right() >= inner.right() && outer.bottom() >= inner.bottom()
}

/// Adds `rect` to the opaque list, which only ever under-reports: past [`MAX_COVERAGE_RECTS`], the smallest rectangle
/// is dropped, `rect` included.
fn insert_opaque(list: &mut CoverageRects, rect: Geometry) {
	if list.iter().any(|listed| contains(*listed, rect)) {
		return;
	}
	list.retain(|listed| !contains(rect, *listed));
	if list.len() < MAX_COVERAGE_RECTS {
		list.push(rect);
		return;
	}
	let (smallest, listed) = list
		.iter()
		.copied()
		.enumerate()
		.min_by(|(_, a), (_, b)| area(*a).total_cmp(&area(*b)))
		.expect("A full coverage list holds rectangles. The most likely cause is a zero coverage capacity.");
	if area(rect) > area(listed) {
		list[smallest] = rect;
	}
}

/// Adds `rect` to the blurred list, which may over-report: past [`MAX_COVERAGE_RECTS`], `rect` joins the listed
/// rectangle whose bounds grow least by taking it in.
fn insert_blurred(list: &mut CoverageRects, rect: Geometry) {
	if list.iter().any(|listed| contains(*listed, rect)) {
		return;
	}
	list.retain(|listed| !contains(rect, *listed));
	if list.len() < MAX_COVERAGE_RECTS {
		list.push(rect);
		return;
	}
	let growth = |listed: Geometry| area(listed.union(rect)) - area(listed);
	let nearest = list
		.iter()
		.copied()
		.enumerate()
		.min_by(|(_, a), (_, b)| growth(*a).total_cmp(&growth(*b)))
		.map(|(index, _)| index)
		.expect("A full coverage list holds rectangles. The most likely cause is a zero coverage capacity.");
	list[nearest] = list[nearest].union(rect);
}
