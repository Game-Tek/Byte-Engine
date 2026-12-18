//! Tests of the primitive record layout, gradients, layers, and image trimming.

use super::*;

#[test]
pub(super) fn ui_fragment_besl_vm_clip_mask_suppresses_outside_pixels() {
	let mask = UiClipMaskEntry {
		rect: [25.0, 25.0, 50.0, 50.0],
		edges: [5.0; 4],
		..UiClipMaskEntry::NONE
	};
	let outside = run_ui_rect_fragment_vm(UiRectFragment {
		pixel_position: [10.0, 10.0],
		mask: Some(mask),
		..Default::default()
	});
	let feathered = run_ui_rect_fragment_vm(UiRectFragment {
		pixel_position: [27.5, 50.0],
		mask: Some(mask),
		..Default::default()
	});
	let inside = run_ui_rect_fragment_vm(UiRectFragment {
		mask: Some(mask),
		..Default::default()
	});

	assert!(
		outside[3] < 0.001,
		"Expected feathered pixel alpha near zero, found {}",
		outside[3]
	);
	// Halfway through a five pixel feather is half coverage.
	assert!(
		(feathered[3] - 0.4).abs() < 0.001,
		"Expected half coverage, found {}",
		feathered[3]
	);
	// A record holds its color in half precision, as the layer it is drawn to does.
	assert_vec4_close(inside, half(UiRectFragment::default().color).map(|channel| channel as f32));
}

#[test]
pub(super) fn ui_fragment_besl_vm_gradient_blends_along_its_axis_and_clamps_past_its_ends() {
	let start = [1.0, 0.0, 0.0, 1.0];
	let end = [0.0, 0.0, 1.0, 0.0];
	// A horizontal axis from x = 20 to x = 60; the pixel's y must not matter.
	let sample = |x: f32| {
		run_ui_rect_fragment_vm(UiRectFragment {
			color: start,
			gradient: Some((end, [20.0, 10.0, 60.0, 10.0])),
			pixel_position: [x, 50.0],
			..Default::default()
		})
	};
	assert_vec4_close(sample(5.0), start);
	assert_vec4_close(sample(40.0), [0.5, 0.0, 0.5, 0.5]);
	assert_vec4_close(sample(90.0), end);
	// A zero length axis paints the start color everywhere.
	let flat = run_ui_rect_fragment_vm(UiRectFragment {
		color: start,
		gradient: Some((end, [30.0, 30.0, 30.0, 30.0])),
		..Default::default()
	});
	assert_vec4_close(flat, start);
}

/// Verifies a gradient layer's paint reaches the shader through the frame's paint table, placed from the element's
/// own origin, while a flat layer names no table entry.
#[test]
pub(super) fn a_built_gradient_layer_paints_along_its_placed_axis_and_a_flat_layer_names_no_paint() {
	let frame_allocator = bumpalo::Bump::new();
	let (start, end) = ([1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]);
	let list = elements_list(
		[100.0, 100.0],
		vec![
			UiDrawElement {
				place: UiDrawPlace {
					position: [10.0, 10.0],
					size: [40.0, 20.0],
					..draw_element(0.0, 2.0).place
				},
				// The axis is in layout units from the element's origin: across the element's width.
				paint: UiPaint {
					color: start,
					color_end: end,
					gradient: [0.0, 0.0, 40.0, 0.0],
					material: None,
				},
				..draw_element(0.0, 2.0)
			},
			UiDrawElement {
				place: UiDrawPlace {
					position: [10.0, 50.0],
					size: [40.0, 20.0],
					order: 1,
					..draw_element(0.0, 2.0).place
				},
				..draw_element(0.0, 2.0)
			},
		],
	);
	let (primitives, output, masks, paints) = build(&list, Extent::square(100), &frame_allocator);
	assert_ne!(primitives[0].paint(), 0);
	assert_eq!(primitives[1].paint(), 0);
	assert_eq!(paints.entries().len(), 2, "only the gradient takes an entry");

	let mut vm = UiFragmentVm::new(&output.primitives, masks.entries(), None).with_paints(&paints);
	let mut shade = |primitive: u32, x: f32, y: f32| {
		vm.run(
			UiVaryings {
				primitive,
				pixel_position: [x, y],
				..UiVaryings::default()
			},
			&mut [],
		)
	};
	// The records follow the frame's clear quad.
	assert_vec4_close(shade(1, 10.0, 20.0), start);
	assert_vec4_close(shade(1, 30.0, 20.0), [0.5, 0.0, 0.5, 1.0]);
	assert_vec4_close(shade(1, 50.0, 20.0), end);
	assert_vec4_close(shade(2, 30.0, 60.0), [1.0; 4]);
}

/// Verifies a rectangle's corner exponent survives the record: a pixel on the edge of a 3.5 superellipse corner is
/// half covered, where a circular corner would leave it uncovered.
#[test]
pub(super) fn a_superellipse_corner_draws_with_the_exponent_its_element_set() {
	let frame_allocator = bumpalo::Bump::new();
	let (radius, exponent) = (16.0f32, 3.5f32);
	let list = elements_list([100.0, 100.0], vec![draw_element(radius, exponent)]);
	let (_, output, masks, paints) = build(&list, Extent::square(100), &frame_allocator);
	let mut vm = UiFragmentVm::new(&output.primitives, masks.entries(), None).with_paints(&paints);
	// The corner's edge crosses its diagonal where both offsets from the corner's center are r * 2^(-1/n).
	let reach = radius * 2.0f32.powf(-1.0 / exponent);
	let edge = [radius - reach, radius - reach];
	let alpha = vm.run(
		UiVaryings {
			primitive: 1,
			pixel_position: edge,
			..UiVaryings::default()
		},
		&mut [],
	)[3];
	assert!((alpha - 0.5).abs() < 0.05, "the superellipse's edge is half covered: {alpha}");
	let circular = radius - radius * std::f32::consts::FRAC_1_SQRT_2;
	assert!(edge[0] < circular - 1.0, "a circular corner would leave the pixel outside");
}

#[test]
pub(super) fn draw_list_multiplies_effective_opacity_into_layers_and_text() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::new();

	engine.mount(async move |ctx| {
		let mut frame = ctx
			.element("frame")
			.container(|c| {
				c.opacity(0.5).style(
					ConcreteStyle::new()
						.layer(ConcreteLayer::default().color(RGBA::new(1.0, 0.0, 0.0, 0.8).into()))
						.layer(
							ConcreteLayer::default()
								.color(RGBA::new(0.0, 1.0, 0.0, 0.6).into())
								.stroke(2.0),
						),
				)
			})
			.await;
		frame
			.element("label")
			.text("Visible", |t| {
				t.style(ConcreteLayer::default().color(RGBA::new(1.0, 1.0, 1.0, 0.4).into()))
			})
			.await;
	});

	engine.evaluate(Size::new(100, 100), &frame_allocator);
	let render = engine.render();
	let mut draw_list = UiDrawList::default();
	update_from_render(render, &mut draw_list);

	assert_eq!(draw_list.elements[0].paint.color[3], 0.4);
	assert_eq!(draw_list.elements[1].paint.color[3], 0.3);
	assert_eq!(draw_list.texts[0].color, RGBA::new(1.0, 1.0, 1.0, 0.2));
}

/// A relative gradient spans the element's box: a container's display box, which a resize changes, and a curve's
/// own size, which an inherited scale then scales like its points.
#[test]
pub(super) fn a_relative_gradient_spans_the_element_box_and_follows_a_resize() {
	use crate::ui::{LinearGradient, Transform, UiPoint};

	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::with_context(40.0f32);
	let down = || LinearGradient::relative([0.0, 0.0], [0.0, 1.0], RGBA::white(), RGBA::black());
	engine.mount(async move |ctx| {
		let mut panel = ctx
			.element("panel")
			.container(|c| {
				c.width(80.into())
					.height(40.into())
					.style(ConcreteStyle::new().layer(ConcreteLayer::default().color(down().into())))
			})
			.await;
		ctx.element("zoom")
			.container(|c| c.transform(Transform::identity().origin(UiPoint::zero()).scale(2.0)))
			.await
			.element("wire")
			.curve(|c| {
				c.width(20.into())
					.height(10.into())
					.line((0.0, 0.0), (20.0, 10.0))
					.style(ConcreteLayer::default().color(down().into()).stroke(1.0))
			})
			.await;
		loop {
			let height = ctx.with(|height: &mut f32| *height).await;
			panel.update_container(|c| c.height(height.into())).await;
			ctx.render().await;
		}
	});

	let mut draw_list = UiDrawList::default();
	engine.evaluate(Size::new(200, 200), &frame_allocator);
	update_from_render(engine.render(), &mut draw_list);
	assert_eq!(draw_list.elements[0].paint.gradient, [0.0, 0.0, 0.0, 40.0]);
	assert_eq!(
		draw_list.curves[0].paint.gradient,
		[0.0, 0.0, 0.0, 20.0],
		"own size 10, scaled by 2"
	);

	*engine.ctx_mut() = 60.0;
	engine.evaluate(Size::new(200, 200), &frame_allocator);
	engine.evaluate(Size::new(200, 200), &frame_allocator);
	update_from_render(engine.render(), &mut draw_list);
	assert_eq!(draw_list.elements[0].paint.gradient, [0.0, 0.0, 0.0, 60.0]);
}

/// A container under a zoomed ancestor draws its corners, strokes, shadow, and feather at the inherited scale: an
/// axis's lengths follow that axis's scale, and a length with no axis the smaller scale.
#[test]
pub(super) fn a_zoomed_container_draws_its_lengths_at_the_inherited_scale() {
	use crate::ui::style::{EdgeFeather, LayerKind, Shadow};
	use crate::ui::{Transform, UiPoint};

	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::new();
	engine.mount(async move |ctx| {
		ctx.element("zoom")
			.container(|c| c.transform(Transform::identity().origin(UiPoint::zero()).scale_xy(2.0, 3.0)))
			.await
			.element("card")
			.container(|c| {
				c.size(40.into()).corner_radius(6.0).style(
					ConcreteStyle::new()
						.layer(ConcreteLayer::default().stroke_sides([1.0, 2.0, 3.0, 4.0]))
						.layer(ConcreteLayer::default().shadow(Shadow::new([1.0, 2.0], 1.0).spread(0.5)))
						.layer(ConcreteLayer::default().feather_edges(1.0, 2.0, 3.0, 4.0)),
				)
			})
			.await;
	});
	engine.evaluate(Size::new(400, 400), &frame_allocator);
	let mut draw_list = UiDrawList::default();
	update_from_render(engine.render(), &mut draw_list);

	let [stroke, shadow, fill] = &draw_list.elements[..] else {
		panic!("expected the card's three layers, found {}", draw_list.elements.len());
	};
	assert_eq!(stroke.corner_radii, [12.0; 4], "6 at the smaller scale, 2");
	assert_eq!(
		stroke.stroke_widths,
		[3.0, 4.0, 9.0, 8.0],
		"top and bottom by 3, the sides by 2"
	);
	assert_eq!(
		shadow.layer_kind,
		LayerKind::Shadow(Shadow {
			offset: [2.0, 6.0],
			sigma: 2.0,
			spread: 1.0,
			inset: false,
		})
	);
	assert_eq!(fill.fade, EdgeFeather::edges(3.0, 4.0, 9.0, 8.0));
}

/// A sector's outer shadow becomes an offscreen blur under the sector, and its inset shadow is not drawn.
#[test]
pub(super) fn draw_list_sends_sector_shadows_through_the_blur_list() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::new();

	engine.mount(async move |ctx| {
		let _ = ctx
			.element("ring")
			.container(|c| {
				c.sector(Sector {
					start: 0.0,
					sweep: 3.0,
					inner: 0.5,
					inset: 0.0,
				})
				.style(
					ConcreteStyle::new()
						.layer(
							ConcreteLayer::default()
								.color(RGBA::new(0.0, 0.0, 0.0, 0.5).into())
								.drop_shadow([1.0, 2.0], 3.0),
						)
						.layer(ConcreteLayer::default().color(RGBA::white().into()))
						.layer(
							ConcreteLayer::default()
								.color(RGBA::new(0.0, 0.0, 0.0, 0.5).into())
								.inset_shadow([0.0, 1.0], 1.0),
						),
				)
			})
			.await;
	});

	engine.evaluate(Size::new(100, 100), &frame_allocator);
	let render = engine.render();
	let mut draw_list = UiDrawList::default();
	update_from_render(render, &mut draw_list);

	assert_eq!(draw_list.elements.len(), 1);
	assert_eq!(draw_list.blurs.len(), 1);
	let shadow = draw_list.blurs[0]
		.shadow
		.expect("The sector's drop shadow should be a shadow blur");
	assert_eq!((shadow.offset, shadow.sigma), ([1.0, 2.0], 3.0));
	assert_eq!(draw_list.blurs[0].color, [0.0, 0.0, 0.0, 0.5]);
	assert_eq!(draw_list.blurs[0].radius, 0.0);
}

/// A trapezoid's outer shadow becomes an offscreen blur under the trapezoid, and its inset shadow is not drawn.
#[test]
pub(super) fn draw_list_sends_trapezoid_shadows_through_the_blur_list() {
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::new();

	engine.mount(async move |ctx| {
		let _ = ctx
			.element("tab")
			.container(|c| {
				c.trapezoid(Trapezoid::new().left(12.0).right(12.0)).style(
					ConcreteStyle::new()
						.layer(
							ConcreteLayer::default()
								.color(RGBA::new(0.0, 0.0, 0.0, 0.5).into())
								.drop_shadow([1.0, 2.0], 3.0),
						)
						.layer(ConcreteLayer::default().color(RGBA::white().into()))
						.layer(
							ConcreteLayer::default()
								.color(RGBA::new(0.0, 0.0, 0.0, 0.5).into())
								.inset_shadow([0.0, 1.0], 1.0),
						),
				)
			})
			.await;
	});

	engine.evaluate(Size::new(100, 100), &frame_allocator);
	let render = engine.render();
	let mut draw_list = UiDrawList::default();
	update_from_render(render, &mut draw_list);

	assert_eq!(draw_list.elements.len(), 1);
	assert_eq!(draw_list.blurs.len(), 1);
	let shadow = draw_list.blurs[0]
		.shadow
		.expect("The trapezoid's drop shadow should be a shadow blur");
	assert_eq!((shadow.offset, shadow.sigma), ([1.0, 2.0], 3.0));
	assert_eq!(
		draw_list.blurs[0].shape,
		Some(ContainerShape::Trapezoid(Trapezoid::new().left(12.0).right(12.0)))
	);
	assert_eq!(draw_list.blurs[0].color, [0.0, 0.0, 0.0, 0.5]);
	assert_eq!(draw_list.blurs[0].radius, 0.0);
}

#[test]
pub(super) fn image_trims_its_texture_rectangle_to_the_clip() {
	let frame_allocator = bumpalo::Bump::new();
	let draw_list = UiDrawList {
		layout_size: [100.0, 100.0],
		images: vec![UiImageDrawElement {
			place: UiDrawPlace {
				depth: 7,
				order: 0,
				position: [10.0, 20.0],
				size: [40.0, 20.0],
				clip: Some(DrawClip {
					position: [20.0, 25.0],
					size: [20.0, 10.0],
				}),
				clip_mask: None,
			},
			image_id: 1,
			version: 0,
			source_width: 10,
			source_height: 10,
			source: ImageSource::Pixels(image_pixels(10, 10).into()),
			opacity: 0.5,
		}],
		..UiDrawList::default()
	};

	let (primitives, output, ..) = build(&draw_list, Extent::rectangle(100, 100), &frame_allocator);

	assert_eq!(primitives.len(), 1);
	assert_eq!(primitives[0].kind(), UI_KIND_IMAGE);
	assert_eq!(primitives[0].bounds, [20.0, 25.0, 40.0, 35.0]);
	assert_vec4_close(primitives[0].a, [0.25, 0.25, 0.75, 0.75]);
	// The shader multiplies the texel's alpha by the color's.
	assert_eq!(primitives[0].color, [1.0, 1.0, 1.0, 0.5]);
	assert_eq!(output.images.as_slice(), [(1, 0)]);
}
