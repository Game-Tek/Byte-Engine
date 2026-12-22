//! Tests of how elements, clips, and curves become draw records.

use super::*;

#[test]
fn a_rectangle_is_one_record_trimmed_to_its_clip_with_corners_the_shader_can_draw() {
	let arena = bumpalo::Bump::new();
	let list = elements_list([100.0; 2], vec![UiDrawElement {
		place: UiDrawPlace { position: [10.0, 20.0], size: [30.0, 40.0], ..Default::default() },
		paint: UiPaint::flat([0.25, 0.5, 0.75, 1.0]),
		..draw_element(8.0, 2.0)
	}]);
	let (primitives, output, ..) = build(&list, Extent::rectangle(200, 100), &arena);
	assert_eq!(output.steps.as_slice(), [UiStep::Draw { first: 1, count: 1 }]);
	assert_eq!(primitives, [UiPrimitive {
		bounds: [20.0, 20.0, 80.0, 60.0],
		color: [0.25, 0.5, 0.75, 1.0],
		a: [20.0, 20.0, 60.0, 40.0],
		radii: [8.0; 4],
		sides: [0.0; 4],
		header: UI_KIND_RECT,
		data0: shape_bits(2.0, true, false),
	}]);

	let list = elements_list([100.0; 2], vec![UiDrawElement {
		place: UiDrawPlace {
			position: [10.0; 2],
			size: [40.0; 2],
			clip: Some(DrawClip { position: [20.0, 15.0], size: [10.0, 50.0] }),
			..Default::default()
		},
		..draw_element(8.0, 2.0)
	}]);
	let (primitives, _, masks, _) = build(&list, Extent::square(100), &arena);
	assert_eq!((primitives[0].bounds, primitives[0].a, primitives[0].mask(), masks.entries().len()), ([20.0, 15.0, 30.0, 50.0], [10.0, 10.0, 40.0, 40.0], 0, 1));

	let list = elements_list([100.0; 2], vec![
		draw_element(-4.0, 2.0),
		draw_element(8.0, 3.5),
		draw_element(8.0, f32::NAN),
		draw_element(8.0, 0.5),
		draw_element(8.0, 64.0),
		UiDrawElement { place: UiDrawPlace { size: [40.0, 20.0], ..Default::default() }, ..draw_element(64.0, 2.0) },
	]);
	let (primitives, ..) = build(&list, Extent::square(100), &arena);
	let shapes: Vec<_> = primitives.iter().map(|p| (p.radii[0], p.data0)).collect();
	assert_eq!(shapes, [
		(0.0, shape_bits(2.0, false, false)),
		(8.0, shape_bits(3.5, true, false)),
		(8.0, shape_bits(2.0, true, false)),
		(8.0, shape_bits(2.0, true, false)),
		(8.0, shape_bits(8.0, true, false)),
		(10.0, shape_bits(2.0, true, false)),
	]);
}

#[test]
fn blur_builds_an_adaptive_composite_primitive_at_display_scale() {
	let arena = bumpalo::Bump::new();
	let list = blurs_list([100.0; 2], vec![UiBlurDrawElement {
		place: UiDrawPlace { depth: 2, order: 7, position: [10.0, 20.0], size: [30.0, 40.0], ..Default::default() },
		color: [0.0, 0.0, 0.0, 0.45],
		corner_radii: [8.0; 4],
		..blur_draw_element([10.0, 20.0], [30.0, 40.0], 18.0)
	}]);
	let (primitives, output, ..) = build(&list, Extent::rectangle(200, 200), &arena);

	let expected_sigma = blur_sigma(36.0);
	let [UiStep::Draw { first: 1, count: 0 }, UiStep::Blur(blur), UiStep::Draw { first: 1, count: 1 }] = output.steps.as_slice() else {
		panic!("unexpected steps: {:?}", output.steps);
	};
	assert_eq!((blur.resolution_mix, blur.full_kernel, blur.half_kernel), (1.0, UiBlurKernel::gaussian(expected_sigma), UiBlurKernel::gaussian(blur_half_sigma(expected_sigma))));
	assert_eq!(blur.half_regions.filter.vertical, UiPixelRegion { origin: [8, 18], extent: Extent::rectangle(34, 44) });
	assert_eq!(primitives.len(), 1);
	assert_eq!((primitives[0].kind(), primitives[0].bounds, primitives[0].radii, primitives[0].data0, primitives[0].color), (UI_KIND_BLUR, [20.0, 40.0, 80.0, 120.0], [16.0; 4], shape_bits(2.0, true, false), [0.45, 0.0, 0.0, 1.0].map(|value| value as f16)));
}

#[test]
fn primitives_merge_every_element_type_in_painter_order() {
	let arena = bumpalo::Bump::new();
	let rect = |depth, order| UiDrawElement { place: UiDrawPlace { depth, order, size: [50.0; 2], ..Default::default() }, ..draw_element(0.0, 2.0) };
	let line = vec![CurveSegment::Line { from: CurvePoint::new(10.0, 10.0), to: CurvePoint::new(40.0, 10.0) }];
	let list = UiDrawList {
		layout_size: [100.0; 2],
		elements: vec![rect(0, 1), rect(1, 3), rect(1, 6), rect(2, 9)],
		blurs: vec![UiBlurDrawElement { place: UiDrawPlace { depth: 1, order: 3, size: [50.0; 2], ..Default::default() }, color: [0.0; 4], ..blur_draw_element([0.0; 2], [50.0; 2], 8.0) }],
		curves: vec![UiCurveDrawElement { place: UiDrawPlace { depth: 1, order: 5, size: [100.0; 2], ..Default::default() }, ..curve_element(line) }],
		images: vec![UiImageDrawElement {
			place: UiDrawPlace { depth: 1, order: 4, size: [10.0; 2], ..Default::default() },
			image_id: 1,
			version: 1,
			source_width: 1,
			source_height: 1,
			source: ImageSource::Pixels(image_pixels(1, 1).into()),
			opacity: 1.0,
		}],
		..Default::default()
	};
	let (primitives, output, ..) = build(&list, Extent::square(100), &arena);
	let kinds: Vec<_> = primitives.iter().map(|p| p.kind()).collect();
	assert_eq!(kinds, [UI_KIND_RECT, UI_KIND_BLUR, UI_KIND_RECT, UI_KIND_IMAGE, UI_KIND_CURVE, UI_KIND_RECT, UI_KIND_RECT]);
	assert!(matches!(output.steps.as_slice(), [UiStep::Draw { first: 1, count: 1 }, UiStep::Blur(_), UiStep::Draw { first: 2, count: 6 }]));
	assert_eq!(output.images.as_slice(), [(4, 0)]);
}

#[test]
fn clip_masks_scale_to_viewport_pixels_and_are_shared() {
	let arena = bumpalo::Bump::new();
	let mask = DrawClipMask {
		position: [10.0, 20.0],
		size: [30.0, 40.0],
		edges: [1.0, 2.0, 3.0, 4.0],
		corners: [[5.0, 5.0]; 4],
		corner_exponent: 3.0,
		rotation: Rotation { cos: 0.0, sin: 1.0, x: 7.0, y: 9.0 },
		motion: 0,
	};
	let mask_index = std::num::NonZeroU32::new(1);
	let with_mask = || UiDrawElement { place: UiDrawPlace { clip_mask: mask_index, size: [50.0; 2], ..Default::default() }, ..draw_element(0.0, 2.0) };
	let list = UiDrawList { clip_masks: vec![mask], ..elements_list([100.0; 2], vec![with_mask(), draw_element(0.0, 2.0), with_mask()]) };
	let (primitives, _, masks, _) = build(&list, Extent::rectangle(200, 300), &arena);

	assert_eq!(primitives.iter().map(|p| p.mask()).collect::<Vec<_>>(), [1, 0, 1]);
	assert_eq!(masks.entries().len(), 2);
	let e = masks.entries()[1];
	assert_eq!((e.rect, e.edges, e.corner), ([20.0, 60.0, 60.0, 120.0], [3.0, 4.0, 9.0, 8.0], [15.0, 3.0, 0.0, 0.0]));
	assert_eq!((e.corners_across, e.corners_down, e.rotation), ([10.0; 4], [15.0; 4], [0.0, 1.0, 14.0, 27.0]));
}

#[test]
fn elements_that_draw_nothing_take_no_capacity_and_a_full_buffer_reports_truncation() {
	let arena = bumpalo::Bump::new();
	let hidden = [
		UiDrawElement { paint: UiPaint::flat([1.0, 1.0, 1.0, 0.0]), ..draw_element(0.0, 2.0) },
		UiDrawElement { place: UiDrawPlace { size: [50.0; 2], clip: Some(DrawClip { position: [80.0; 2], size: [10.0; 2] }), ..Default::default() }, ..draw_element(0.0, 2.0) },
		UiDrawElement { layer_kind: LayerKind::Stroke { widths: [f32::NAN; 4] }, ..draw_element(0.0, 2.0) },
	];
	let mut elements: Vec<_> = hidden.iter().cycle().take(MAX_UI_PRIMITIVES + 3).copied().collect();
	elements.push(draw_element(0.0, 2.0));
	let (primitives, output, ..) = build(&elements_list([100.0; 2], elements), Extent::square(100), &arena);
	assert!(!output.truncated && primitives.len() == 1);

	let (_, output, ..) = build(&elements_list([1.0; 2], vec![draw_element(0.0, 2.0); MAX_UI_PRIMITIVES]), Extent::square(1), &arena);
	assert!(output.truncated && output.primitives.len() == MAX_UI_PRIMITIVES);
	assert_eq!(output.steps.as_slice(), [UiStep::Draw { first: 1, count: MAX_UI_PRIMITIVES as u32 - 1 }]);
}

fn cubic_wire() -> CurveSegment {
	CurveSegment::Cubic { from: CurvePoint::new(10.0, 20.0), control0: CurvePoint::new(50.0, 20.0), control1: CurvePoint::new(50.0, 80.0), to: CurvePoint::new(90.0, 80.0) }
}

fn curve_list(curve: UiCurveDrawElement) -> UiDrawList {
	UiDrawList { layout_size: [100.0; 2], curves: vec![curve], ..Default::default() }
}

#[test]
fn curve_segments_become_pieces_of_the_cubic_that_traces_them() {
	let arena = bumpalo::Bump::new();
	let (primitives, output, ..) = build(&curve_list(curve_element(vec![cubic_wire()])), Extent::square(200), &arena);
	let count = primitives.len() as u32;
	assert!((2..=16).contains(&count), "piece count {count}");
	assert_eq!(output.steps.as_slice(), [UiStep::Draw { first: 1, count }]);
	for (piece, p) in primitives.iter().enumerate() {
		assert_eq!((p.kind(), p.bounds, p.a, p.radii[0]), (UI_KIND_CURVE, [20.0, 40.0, 100.0, 40.0], [100.0, 160.0, 180.0, 160.0], 4.0));
		assert_eq!(p.data0, curve_bits(piece as u32, count, UI_CURVE_CAP_START | UI_CURVE_CAP_END));
	}

	let list = curve_list(curve_element(vec![
		CurveSegment::Line { from: CurvePoint::new(0.0, 0.0), to: CurvePoint::new(30.0, 60.0) },
		CurveSegment::Quadratic { from: CurvePoint::new(0.0, 0.0), control: CurvePoint::new(3.0, 6.0), to: CurvePoint::new(9.0, 0.0) },
	]));
	let (primitives, ..) = build(&list, Extent::square(100), &arena);
	assert_eq!(primitives.len(), 2);
	assert_eq!((primitives[0].bounds, primitives[0].a), ([0.0, 0.0, 10.0, 20.0], [20.0, 40.0, 30.0, 60.0]));
	assert_eq!((primitives[1].bounds, primitives[1].a), ([0.0, 0.0, 2.0, 4.0], [5.0, 4.0, 9.0, 0.0]));

	for (stroke_width, alpha) in [(0.0, 1.0), (-1.0, 1.0), (f32::NAN, 1.0), (4.0, 0.0)] {
		let list = curve_list(UiCurveDrawElement { stroke_width, paint: UiPaint::flat([1.0, 1.0, 1.0, alpha]), ..curve_element(vec![cubic_wire()]) });
		assert!(build(&list, Extent::square(100), &arena).0.is_empty());
	}
}

#[test]
fn curve_piece_count_follows_bend_and_fit_error() {
	let line = [[0.0, 0.0], [100.0, 0.0], [200.0, 0.0], [300.0, 0.0]];
	let gentle = [[0.0, 0.0], [100.0, 4.0], [200.0, 4.0], [300.0, 0.0]];
	let wire = [[0.0, 0.0], [150.0, 0.0], [150.0, 100.0], [300.0, 100.0]];
	let wild = [[0.0, 0.0], [90_000.0, 0.0], [-90_000.0, 100.0], [300.0, 100.0]];

	assert_eq!(curve_piece_count(&line), 1);
	assert!(curve_piece_count(&gentle) <= 2);
	assert!((4..=12).contains(&curve_piece_count(&wire)));
	assert_eq!(curve_piece_count(&wild), MAX_CURVE_PIECES);
	let zoomed = wire.map(|p| [p[0] * 4.0, p[1] * 4.0]);
	assert!(curve_piece_count(&zoomed) > curve_piece_count(&wire));
}

#[test]
fn curve_caps_round_path_ends_and_corners_but_not_smooth_joints() {
	let arena = bumpalo::Bump::new();
	let line = |from: [f32; 2], to: [f32; 2]| CurveSegment::Line { from: CurvePoint::new(from[0], from[1]), to: CurvePoint::new(to[0], to[1]) };
	let list = curve_list(curve_element(vec![
		line([10.0, 10.0], [30.0, 10.0]),
		line([30.0, 10.0], [50.0, 10.0]),
		line([50.0, 10.0], [50.0, 40.0]),
		line([50.0, 40.0], [50.0, 40.0]),
		line([70.0, 70.0], [90.0, 70.0]),
	]));
	let (primitives, ..) = build(&list, Extent::square(100), &arena);
	let caps: Vec<_> = primitives.iter().map(|p| p.data0 >> 16).collect();
	assert_eq!(caps, [UI_CURVE_CAP_START, 0, UI_CURVE_CAP_START | UI_CURVE_CAP_END, UI_CURVE_CAP_START | UI_CURVE_CAP_END]);
}
