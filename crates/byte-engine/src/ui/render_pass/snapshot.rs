//! Adopting a layout engine's render snapshot into the draw list, reusing what surviving slots already own.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::{num::NonZeroU32, sync::Arc};

use super::*;
use crate::ui::style::uniform_scale;

/// Overwrites `slots[*count]` (or pushes a new entry), preserving the owned buffer selected by `buffer`, and advances `*count`.
fn reuse_slot<'a, T, B: Default>(
	slots: &'a mut Vec<T>,
	count: &mut usize,
	mut entry: T,
	buffer: impl Fn(&mut T) -> &mut B,
) -> &'a mut B {
	if let Some(previous) = slots.get_mut(*count) {
		*buffer(&mut entry) = std::mem::take(buffer(previous));
		*previous = entry;
	} else {
		slots.push(entry);
	}
	let slot = &mut slots[*count];
	*count += 1;
	buffer(slot)
}

// Keep the render snapshot conversion as one pass so all draw-list arrays share the same ordering and opacity rules.
#[allow(clippy::too_many_lines)]
/// Adopts a snapshot while retaining the owned text and curve buffers of surviving slots.
pub(super) fn update_from_render(render: &engine::Render, draw_list: &mut UiDrawList) {
	draw_list.layout_size = [render.viewport_size.x(), render.viewport_size.y()];
	draw_list.elements.clear();
	draw_list.blurs.clear();
	draw_list.images.clear();
	draw_list.materials.clear();
	draw_list.clip_masks.clear();
	draw_list.motions.clear();
	draw_list.motion_interval = render.motion_interval();
	let mut curve_count = 0;
	let mut text_count = 0;

	for element in render.elements() {
		let place = UiDrawPlace::of(
			&element.placement,
			placement_clip_mask(render, &element.placement, &mut draw_list.motions, &mut draw_list.clip_masks),
		);
		let size = element.placement.size;
		// The box already follows the inherited scale; every length the layers draw with follows it here.
		let scale = element.placement.scale;
		let uniform = uniform_scale(scale);
		let corner_radii = element.corner_radii.map(|radius| radius * uniform);
		let shape = element.shape.map(|shape| match shape {
			ContainerShape::Sector(sector) => ContainerShape::Sector(Sector {
				inset: sector.inset * uniform,
				..sector
			}),
			ContainerShape::Trapezoid(trapezoid) => ContainerShape::Trapezoid(trapezoid.scaled(scale)),
		});
		// The first fill with a blur radius blurs the backdrop instead of painting; it is listed after the layers.
		let mut backdrop = None;

		for layer in element.style.layers() {
			let kind = layer.kind.scaled(scale);
			if matches!(kind, LayerKind::Fill) && layer.backdrop_blur_radius > 0.0 {
				backdrop.get_or_insert(layer);
				continue;
			}
			let mut paint = UiPaint::resolve(&layer.color, element.placement.opacity, [size.x(), size.y()]);
			if let Color::Material(material) = &layer.color {
				// A material computes a fill's color, so it has no stroke or shadow to paint. The style setter warned when
				// the layer was set.
				if !matches!(kind, LayerKind::Fill) {
					continue;
				}
				draw_list.materials.push(UiMaterialFill {
					material: (**material).clone(),
					scale: element.placement.scale,
				});
				paint.material = NonZeroU32::new(draw_list.materials.len() as u32);
			}
			let kind = match kind {
				LayerKind::Stroke { .. } => match kind.stroke_widths() {
					Some(widths) => LayerKind::Stroke { widths },
					None => continue,
				},
				other => other,
			};
			// A sector or trapezoid has no closed-form blur, so its outer shadow is blurred offscreen; inset ones are not drawn.
			if let LayerKind::Shadow(shadow) = kind
				&& shape.is_some()
			{
				if !shadow.inset && paint.alpha() > 0.0 {
					draw_list.blurs.push(UiBlurDrawElement::shadow(
						place,
						paint.color,
						shape,
						None,
						UiShapeShadow {
							offset: shadow.offset,
							sigma: shadow.sigma,
						},
					));
				}
				continue;
			}

			draw_list.elements.push(UiDrawElement {
				place,
				paint,
				corner_radii,
				corner_exponent: element.corner_exponent,
				shape,
				layer_kind: kind,
				// A shadow's own softness is its sigma, and fading it at the box's edge would cut an outer shadow off.
				fade: match kind {
					LayerKind::Shadow(_) => EdgeFeather::none(),
					_ => layer.feather.scaled(scale),
				},
			});
		}

		if let Some(layer) = backdrop
			&& let radius = backdrop_blur_radius(layer.backdrop_blur_radius * uniform)
			&& radius > 0.0
		{
			// A blur nothing shows of would still run its whole chain every frame.
			if element.placement.opacity <= 0.0 {
				continue;
			}
			draw_list.blurs.push(
				UiBlurDrawElement::backdrop(
					place,
					[0.0, 0.0, 0.0, element.placement.opacity],
					radius,
					layer.feather.scaled(scale),
					shape,
					None,
				)
				.with_corners(corner_radii, element.corner_exponent),
			);
		}
	}

	for curve in render.curves() {
		let place = UiDrawPlace::of(
			&curve.placement,
			placement_clip_mask(render, &curve.placement, &mut draw_list.motions, &mut draw_list.clip_masks),
		);
		let size = curve.placement.size;
		// A zoomed subtree scales its points about the curve element's origin.
		let scaled = |segment: &CurveSegment| {
			let [sx, sy] = curve.placement.scale;
			segment.map(|point| CurvePoint::new(point.x * sx, point.y * sy))
		};
		let bends = render.motion(&curve.placement).is_some_and(|motion| motion.bend > 0.0);

		for layer in curve.style.layers() {
			// A curve has no material pipeline; the style setter warned when the layer was set.
			if matches!(layer.color, Color::Material(_)) {
				continue;
			}
			let stroke_width = stroke_width(layer.kind);
			if !matches!(layer.kind, LayerKind::Stroke { .. }) || stroke_width <= 0.0 {
				continue;
			}

			let paint = UiPaint::resolve(&layer.color, curve.placement.opacity, unscaled(size, curve.placement.scale));
			if paint.alpha() <= 0.0 {
				continue;
			}

			// A zoomed subtree scales its wires like its rectangles: points from the
			// element's origin, the gradient axis, and the stroke follow the inherited scale.
			// Reuse by output slot; filtered layers must not consume a retained buffer.
			let segments = reuse_slot(
				&mut draw_list.curves,
				&mut curve_count,
				UiCurveDrawElement {
					place,
					paint: paint.placed([0.0, 0.0], curve.placement.scale),
					stroke_width: stroke_width * curve.placement.scale[0].min(curve.placement.scale[1]),
					segments: Vec::new(),
					bends,
				},
				|entry| &mut entry.segments,
			);
			segments.clear();
			segments.extend(curve.segments.iter().map(scaled));
			if bends {
				segments.extend(curve.before.iter().map(scaled));
			}
		}
	}
	draw_list.curves.truncate(curve_count);

	draw_list.paths.clear();
	for path in render.paths() {
		let place = UiDrawPlace::of(
			&path.placement,
			placement_clip_mask(render, &path.placement, &mut draw_list.motions, &mut draw_list.clip_masks),
		);
		let size = path.placement.size;
		// A relative gradient spans the path's box in path units: its view box, or its own size without one.
		let path_box = path.view_box.unwrap_or_else(|| unscaled(size, path.placement.scale));
		let shape = UiPathShape {
			path_id: path.path_id,
			version: path.version,
			fill_rule: path.fill_rule,
			// A view box maps path units onto the element's box, which already carries the
			// inherited scale. Without one, points are layout units scaled like a curve's.
			scale: match path.view_box {
				Some([width, height]) => [
					if width > 0.0 { size.x() / width } else { 0.0 },
					if height > 0.0 { size.y() / height } else { 0.0 },
				],
				None => path.placement.scale,
			},
			segments: Arc::clone(&path.segments),
		};
		// Strokes on a path are not drawn yet. The first blurring fill blurs the backdrop under
		// the outline, like a container's does, and every other fill paints the outline.
		let mut blurred = false;
		for layer in path.style.layers() {
			// A path has no material pipeline; the style setter warned when the layer was set.
			if matches!(layer.color, Color::Material(_)) {
				continue;
			}
			// A path's outer shadow is blurred offscreen like a sector's; inset ones are not drawn.
			if let LayerKind::Shadow(shadow) = layer.kind.scaled(path.placement.scale) {
				let paint = UiPaint::resolve(&layer.color, path.placement.opacity, path_box);
				if !shadow.inset && paint.alpha() > 0.0 {
					draw_list.blurs.push(UiBlurDrawElement::shadow(
						place,
						paint.color,
						None,
						Some(shape.clone()),
						UiShapeShadow {
							offset: shadow.offset,
							sigma: shadow.sigma,
						},
					));
				}
				continue;
			}
			if !matches!(layer.kind, LayerKind::Fill) {
				continue;
			}
			let paint = UiPaint::resolve(&layer.color, path.placement.opacity, path_box);
			let radius = backdrop_blur_radius(layer.backdrop_blur_radius * uniform_scale(path.placement.scale));
			if radius > 0.0 {
				if !std::mem::replace(&mut blurred, true) && path.placement.opacity > 0.0 {
					draw_list.blurs.push(UiBlurDrawElement::backdrop(
						place,
						[0.0, 0.0, 0.0, path.placement.opacity],
						radius,
						EdgeFeather::none(),
						None,
						Some(shape.clone()),
					));
				}
			} else if paint.alpha() > 0.0 {
				draw_list.paths.push(UiPathDrawElement {
					place,
					paint,
					shape: shape.clone(),
				});
			}
		}
	}
	// Rectangle and path blurs were listed by element type; the merge reads each list in painter order.
	draw_list.blurs.sort_by_key(|blur| blur.place.order_key());

	for image in render.images() {
		draw_list.images.push(UiImageDrawElement {
			place: UiDrawPlace::of(
				&image.placement,
				placement_clip_mask(render, &image.placement, &mut draw_list.motions, &mut draw_list.clip_masks),
			),
			image_id: image.image_id,
			version: image.version,
			source_width: image.source_width,
			source_height: image.source_height,
			source: image.source.clone(),
			opacity: image.placement.opacity,
		});
	}

	for text in render.texts() {
		let clip_mask = placement_clip_mask(render, &text.placement, &mut draw_list.motions, &mut draw_list.clip_masks);
		let mut color = text.color;
		color.a *= text.placement.opacity;
		// Filter before touching retained strings so hidden text cannot discard reusable storage.
		if text.content.is_empty() || !(color.a > 0.0 && text.placement.size.x() > 0.0 && text.placement.size.y() > 0.0) {
			continue;
		}
		let content = reuse_slot(
			&mut draw_list.texts,
			&mut text_count,
			UiTextDrawElement {
				place: UiDrawPlace::of(&text.placement, clip_mask),
				color,
				font_size: text.font_size * text.placement.scale[0].min(text.placement.scale[1]),
				font: text.font,
				wrap: text.wrap,
				vertical: text.vertical,
				text: String::new(),
			},
			|entry| &mut entry.text,
		);
		content.clone_from(&text.content);
	}
	draw_list.texts.truncate(text_count);
}
