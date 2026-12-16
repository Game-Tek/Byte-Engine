//! Tests of how elements, clips, and curves become draw records.

use super::*;

pub(super) fn draw_element(corner_radius: f32, corner_exponent: f32) -> UiDrawElement {
	UiDrawElement {
		place: UiDrawPlace {
			size: [50.0, 50.0],
			..Default::default()
		},
		paint: UiPaint::flat([1.0; 4]),
		corner_radii: [corner_radius; 4],
		corner_exponent,
		sector: None,
		trapezoid: None,
		fade: EdgeFeather::none(),
		layer_kind: LayerKind::Fill,
		stroke_widths: [0.0; 4],
	}
}

pub(super) fn image_pixels(width: u32, height: u32) -> Vec<u8> {
	vec![255; width as usize * height as usize * 4]
}

pub(super) fn curve_element(segments: Vec<CurveSegment>) -> UiCurveDrawElement {
	UiCurveDrawElement {
		place: UiDrawPlace {
			size: [100.0, 100.0],
			..Default::default()
		},
		paint: UiPaint::flat([1.0; 4]),
		stroke_width: 4.0,
		segments,
	}
}

pub(super) fn elements_list(layout_size: [f32; 2], elements: Vec<UiDrawElement>) -> UiDrawList {
	UiDrawList {
		layout_size,
		elements,
		..UiDrawList::default()
	}
}

/// Builds a frame's primitives without caches or text, and returns them after the clear quad, with the frame's
/// mask and paint tables.
pub(super) fn build<'a>(
	draw_list: &UiDrawList,
	viewport: Extent,
	arena: &'a bumpalo::Bump,
) -> (Vec<UiPrimitive>, UiPrimitives<'a>, UiMaskTable, UiPaintTable) {
	let mut masks = UiMaskTable::default();
	let mut paints = UiPaintTable::default();
	let output = build_ui_primitives_uncached(draw_list, viewport, arena, Vec::new(), &mut masks, &mut paints);
	assert_eq!(output.primitives[0], clear_primitive(viewport));
	(output.primitives[1..].to_vec(), output, masks, paints)
}

/// A rectangle is one record in one draw. Its quad shrinks to its clip while the shader still measures its shape from
/// the whole rectangle, and its corners resolve to what the shader can draw.
#[test]
pub(super) fn a_rectangle_is_one_record_trimmed_to_its_clip_with_corners_the_shader_can_draw() {
	let frame_allocator = bumpalo::Bump::new();
	let list = elements_list(
		[100.0, 100.0],
		vec![UiDrawElement {
			place: UiDrawPlace {
				position: [10.0, 20.0],
				size: [30.0, 40.0],
				..draw_element(8.0, 2.0).place
			},
			paint: UiPaint::flat([0.25, 0.5, 0.75, 1.0]),
			..draw_element(8.0, 2.0)
		}],
	);
	let (primitives, output, ..) = build(&list, Extent::rectangle(200, 100), &frame_allocator);

	// The first record is the clear quad, so draws start after it.
	assert_eq!(output.steps.as_slice(), [UiStep::Draw { first: 1, count: 1 }]);
	assert_eq!(
		primitives,
		[UiPrimitive {
			bounds: [20.0, 20.0, 80.0, 60.0],
			color: [0.25, 0.5, 0.75, 1.0],
			a: [20.0, 20.0, 60.0, 40.0],
			radii: [8.0; 4],
			sides: [0.0; 4],
			header: UI_KIND_RECT,
			data0: shape_bits(2.0, true, false),
		}]
	);

	let list = elements_list(
		[100.0, 100.0],
		vec![UiDrawElement {
			place: UiDrawPlace {
				position: [10.0, 10.0],
				size: [40.0, 40.0],
				clip: Some(DrawClip {
					position: [20.0, 15.0],
					size: [10.0, 50.0],
				}),
				..draw_element(8.0, 2.0).place
			},
			..draw_element(8.0, 2.0)
		}],
	);
	let (primitives, _, masks, _) = build(&list, Extent::square(100), &frame_allocator);

	// The quad shrinks to the clip while the shader still measures corners from the whole rectangle.
	assert_eq!(primitives[0].bounds, [20.0, 15.0, 30.0, 50.0]);
	assert_eq!(primitives[0].a, [10.0, 10.0, 40.0, 40.0]);
	// A quad the CPU trimmed needs no clip on the GPU.
	assert_eq!(primitives[0].mask(), 0);
	assert_eq!(masks.entries().len(), 1);

	let list = elements_list(
		[100.0, 100.0],
		vec![
			draw_element(-4.0, 2.0),
			draw_element(8.0, 3.5),
			draw_element(8.0, f32::NAN),
			draw_element(8.0, 0.5),
			draw_element(8.0, 64.0),
			// A radius clamps to half the shortest edge.
			UiDrawElement {
				place: UiDrawPlace {
					size: [40.0, 20.0],
					..draw_element(64.0, 2.0).place
				},
				..draw_element(64.0, 2.0)
			},
		],
	);
	let (primitives, ..) = build(&list, Extent::square(100), &frame_allocator);

	let shapes: Vec<_> = primitives
		.iter()
		.map(|primitive| (primitive.radii[0], primitive.data0))
		.collect();
	assert_eq!(
		shapes,
		[
			(0.0, shape_bits(2.0, false, false)),
			(8.0, shape_bits(3.5, true, false)),
			(8.0, shape_bits(2.0, true, false)),
			(8.0, shape_bits(2.0, true, false)),
			(8.0, shape_bits(8.0, true, false)),
			(10.0, shape_bits(2.0, true, false)),
		]
	);
}

#[test]
pub(super) fn blur_builds_an_adaptive_composite_primitive_at_display_scale() {
	let frame_allocator = bumpalo::Bump::new();
	let list = UiDrawList {
		layout_size: [100.0, 100.0],
		blurs: vec![UiBlurDrawElement {
			place: UiDrawPlace {
				depth: 2,
				order: 7,
				position: [10.0, 20.0],
				size: [30.0, 40.0],
				..Default::default()
			},
			color: [0.0, 0.0, 0.0, 0.45],
			corner_radii: [8.0; 4],
			corner_exponent: 2.0,
			sector: None,
			trapezoid: None,
			fade: EdgeFeather::none(),
			radius: 18.0,
			path: None,
			shadow: None,
		}],
		..UiDrawList::default()
	};
	let (primitives, output, ..) = build(&list, Extent::rectangle(200, 200), &frame_allocator);

	let expected_sigma = blur_sigma(36.0);
	// The empty first draw is the pass that clears the damage before the blur reads the layer.
	let [
		UiStep::Draw { first: 1, count: 0 },
		UiStep::Blur(blur),
		UiStep::Draw { first: 1, count: 1 },
	] = output.steps.as_slice()
	else {
		panic!("A blur must dispatch before the draw that holds its quad: {:?}", output.steps);
	};
	assert_eq!(blur.resolution_mix, 1.0);
	assert_eq!(blur.full_kernel, UiBlurKernel::gaussian(expected_sigma));
	assert_eq!(blur.half_kernel, UiBlurKernel::gaussian(blur_half_sigma(expected_sigma)));
	assert_eq!(
		blur.half_regions.filter.vertical,
		UiPixelRegion {
			origin: [8, 18],
			extent: Extent::rectangle(34, 44),
		}
	);
	assert_eq!(primitives.len(), 1);
	assert_eq!(primitives[0].kind(), UI_KIND_BLUR);
	assert_eq!(primitives[0].bounds, [20.0, 40.0, 80.0, 120.0]);
	assert_eq!(primitives[0].radii, [16.0; 4]);
	assert_eq!(primitives[0].data0, shape_bits(2.0, true, false));
	// A backdrop blur paints no color of its own, so its alpha carries the resolution mix.
	assert_eq!(primitives[0].color, [0.0, 0.0, 0.0, 1.0]);
}

#[test]
pub(super) fn primitives_merge_every_element_type_in_painter_order() {
	let frame_allocator = bumpalo::Bump::new();
	let rectangle = |depth: u32, order: u32| UiDrawElement {
		place: UiDrawPlace {
			depth,
			order,
			..draw_element(0.0, 2.0).place
		},
		..draw_element(0.0, 2.0)
	};
	let list = UiDrawList {
		layout_size: [100.0, 100.0],
		elements: vec![rectangle(0, 1), rectangle(1, 3), rectangle(1, 6), rectangle(2, 9)],
		blurs: vec![UiBlurDrawElement {
			place: UiDrawPlace {
				depth: 1,
				order: 3,
				size: [50.0, 50.0],
				..Default::default()
			},
			color: [0.0; 4],
			corner_radii: [0.0; 4],
			corner_exponent: 2.0,
			sector: None,
			trapezoid: None,
			fade: EdgeFeather::none(),
			radius: 8.0,
			path: None,
			shadow: None,
		}],
		paths: Vec::new(),
		curves: vec![UiCurveDrawElement {
			place: UiDrawPlace {
				depth: 1,
				order: 5,
				..curve_element(vec![CurveSegment::Line {
					from: CurvePoint::new(10.0, 10.0),
					to: CurvePoint::new(40.0, 10.0),
				}])
				.place
			},
			..curve_element(vec![CurveSegment::Line {
				from: CurvePoint::new(10.0, 10.0),
				to: CurvePoint::new(40.0, 10.0),
			}])
		}],
		images: vec![UiImageDrawElement {
			place: UiDrawPlace {
				depth: 1,
				order: 4,
				size: [10.0, 10.0],
				..Default::default()
			},
			image_id: 1,
			version: 1,
			source_width: 1,
			source_height: 1,
			source: ImageSource::Pixels(image_pixels(1, 1).into()),
			opacity: 1.0,
		}],
		texts: Vec::new(),
		..UiDrawList::default()
	};
	let (primitives, output, ..) = build(&list, Extent::square(100), &frame_allocator);

	// Depth orders first and the element second, across types. A blur goes under its own element's layers.
	let kinds: Vec<_> = primitives.iter().map(|primitive| primitive.kind()).collect();
	assert_eq!(
		kinds,
		[
			UI_KIND_RECT,
			UI_KIND_BLUR,
			UI_KIND_RECT,
			UI_KIND_IMAGE,
			UI_KIND_CURVE,
			UI_KIND_RECT,
			UI_KIND_RECT
		]
	);
	// Only the blur splits the frame: everything before it is one draw and everything from its quad on is another.
	assert!(matches!(
		output.steps.as_slice(),
		[
			UiStep::Draw { first: 1, count: 1 },
			UiStep::Blur(_),
			UiStep::Draw { first: 2, count: 6 }
		]
	));
	// The pass fills in the texture slot of the image primitive it is told about.
	assert_eq!(output.images.as_slice(), [(4, 0)]);
}

#[test]

pub(super) fn clip_masks_scale_to_viewport_pixels_and_are_shared() {
	let frame_allocator = bumpalo::Bump::new();
	let mask = Some(DrawClipMask {
		position: [10.0, 20.0],
		size: [30.0, 40.0],
		edges: [1.0, 2.0, 3.0, 4.0],
		corners: [[5.0, 5.0]; 4],
		corner_exponent: 3.0,
		rotation: Rotation {
			cos: 0.0,
			sin: 1.0,
			x: 7.0,
			y: 9.0,
		},
		motion: 0,
	});
	let list = elements_list(
		[100.0, 100.0],
		vec![
			UiDrawElement {
				place: UiDrawPlace {
					clip_mask: mask,
					..draw_element(0.0, 2.0).place
				},
				..draw_element(0.0, 2.0)
			},
			draw_element(0.0, 2.0),
			UiDrawElement {
				place: UiDrawPlace {
					clip_mask: mask,
					..draw_element(0.0, 2.0).place
				},
				..draw_element(0.0, 2.0)
			},
		],
	);
	let (primitives, _, masks, _) = build(&list, Extent::rectangle(200, 300), &frame_allocator);

	assert_eq!(
		primitives.iter().map(|primitive| primitive.mask()).collect::<Vec<_>>(),
		[1, 0, 1]
	);
	assert_eq!(masks.entries().len(), 2);
	let entry = masks.entries()[1];
	assert_eq!(entry.rect, [20.0, 60.0, 60.0, 120.0]);
	assert_eq!(entry.edges, [3.0, 4.0, 9.0, 8.0]);
	// The viewport stretches the mask two by three, so its corners become ellipses 10 pixels across and 15 down.
	assert_eq!(entry.corner, [15.0, 3.0, 0.0, 0.0]);
	assert_eq!((entry.corners_across, entry.corners_down), ([10.0; 4], [15.0; 4]));
	assert_eq!(entry.rotation, [0.0, 1.0, 14.0, 27.0]);
}

/// Elements that draw nothing are skipped before the capacity check, and a full primitive buffer reports truncation.
#[test]
pub(super) fn elements_that_draw_nothing_take_no_capacity_and_a_full_buffer_reports_truncation() {
	let frame_allocator = bumpalo::Bump::new();
	let hidden = [
		UiDrawElement {
			paint: UiPaint::flat([1.0, 1.0, 1.0, 0.0]),
			..draw_element(0.0, 2.0)
		},
		UiDrawElement {
			place: UiDrawPlace {
				clip: Some(DrawClip {
					position: [80.0, 80.0],
					size: [10.0, 10.0],
				}),
				..draw_element(0.0, 2.0).place
			},
			..draw_element(0.0, 2.0)
		},
		UiDrawElement {
			layer_kind: LayerKind::Stroke { widths: [f32::NAN; 4] },
			stroke_widths: [f32::NAN; 4],
			..draw_element(0.0, 2.0)
		},
	];
	let mut elements: Vec<_> = hidden.iter().cycle().take(MAX_UI_PRIMITIVES + 3).copied().collect();
	elements.push(draw_element(0.0, 2.0));
	let (primitives, output, ..) = build(
		&elements_list([100.0, 100.0], elements),
		Extent::square(100),
		&frame_allocator,
	);

	assert!(!output.truncated);
	assert_eq!(primitives.len(), 1);

	let list = elements_list([1.0, 1.0], vec![draw_element(0.0, 2.0); MAX_UI_PRIMITIVES]);
	let (_, output, ..) = build(&list, Extent::square(1), &frame_allocator);

	// The clear quad takes the first record.
	assert!(output.truncated);
	assert_eq!(output.primitives.len(), MAX_UI_PRIMITIVES);
	assert_eq!(
		output.steps.as_slice(),
		[UiStep::Draw {
			first: 1,
			count: MAX_UI_PRIMITIVES as u32 - 1
		}]
	);
}

pub(super) fn cubic_wire() -> CurveSegment {
	CurveSegment::Cubic {
		from: CurvePoint::new(10.0, 20.0),
		control0: CurvePoint::new(50.0, 20.0),
		control1: CurvePoint::new(50.0, 80.0),
		to: CurvePoint::new(90.0, 80.0),
	}
}

pub(super) fn curve_list(curve: UiCurveDrawElement) -> UiDrawList {
	UiDrawList {
		layout_size: [100.0, 100.0],
		curves: vec![curve],
		..UiDrawList::default()
	}
}

/// Every segment becomes pieces of the cubic that traces it, in viewport pixels, and a stroke that is invalid, not
/// positive, or transparent draws nothing.
#[test]
pub(super) fn curve_segments_become_pieces_of_the_cubic_that_traces_them() {
	let frame_allocator = bumpalo::Bump::new();
	let list = curve_list(curve_element(vec![cubic_wire()]));
	let (primitives, output, ..) = build(&list, Extent::square(200), &frame_allocator);

	// The CPU only picks a piece count; every piece carries the whole cubic in viewport pixels.
	let count = primitives.len() as u32;
	assert!((2..=16).contains(&count), "unexpected piece count {count}");
	assert_eq!(output.steps.as_slice(), [UiStep::Draw { first: 1, count }]);
	for (piece, primitive) in primitives.iter().enumerate() {
		assert_eq!(primitive.kind(), UI_KIND_CURVE);
		assert_eq!(primitive.bounds, [20.0, 40.0, 100.0, 40.0]);
		assert_eq!(primitive.a, [100.0, 160.0, 180.0, 160.0]);
		// Half of the four unit stroke, scaled by two.
		assert_eq!(primitive.radii[0], 4.0);
		// A lone segment rounds off both of its ends.
		assert_eq!(
			primitive.data0,
			curve_bits(piece as u32, count, UI_CURVE_CAP_START | UI_CURVE_CAP_END)
		);
	}

	let list = curve_list(curve_element(vec![
		CurveSegment::Line {
			from: CurvePoint::new(0.0, 0.0),
			to: CurvePoint::new(30.0, 60.0),
		},
		CurveSegment::Quadratic {
			from: CurvePoint::new(0.0, 0.0),
			control: CurvePoint::new(3.0, 6.0),
			to: CurvePoint::new(9.0, 0.0),
		},
	]));
	let (primitives, ..) = build(&list, Extent::square(100), &frame_allocator);

	// A straight line needs one piece however long it is.
	assert_eq!(primitives.len(), 2);
	assert_eq!(primitives[0].bounds, [0.0, 0.0, 10.0, 20.0]);
	assert_eq!(primitives[0].a, [20.0, 40.0, 30.0, 60.0]);
	assert_eq!(primitives[1].bounds, [0.0, 0.0, 2.0, 4.0]);
	assert_eq!(primitives[1].a, [5.0, 4.0, 9.0, 0.0]);

	for (stroke_width, alpha) in [(0.0, 1.0), (-1.0, 1.0), (f32::NAN, 1.0), (4.0, 0.0)] {
		let list = curve_list(UiCurveDrawElement {
			stroke_width,
			paint: UiPaint::flat([1.0, 1.0, 1.0, alpha]),
			..curve_element(vec![cubic_wire()])
		});
		let (primitives, ..) = build(&list, Extent::square(100), &frame_allocator);
		assert!(primitives.is_empty());
	}
}

#[test]
pub(super) fn curve_piece_count_follows_bend_and_fit_error() {
	let line = [[0.0, 0.0], [100.0, 0.0], [200.0, 0.0], [300.0, 0.0]];
	let gentle = [[0.0, 0.0], [100.0, 4.0], [200.0, 4.0], [300.0, 0.0]];
	let wire = [[0.0, 0.0], [150.0, 0.0], [150.0, 100.0], [300.0, 100.0]];
	let wild = [[0.0, 0.0], [90_000.0, 0.0], [-90_000.0, 100.0], [300.0, 100.0]];

	assert_eq!(curve_piece_count(&line), 1);
	assert!(curve_piece_count(&gentle) <= 2);
	assert!((4..=12).contains(&curve_piece_count(&wire)));
	assert_eq!(curve_piece_count(&wild), MAX_CURVE_PIECES);
	// Zooming in bends a curve further from its chords in pixels, so it takes more pieces.
	let zoomed = wire.map(|point| [point[0] * 4.0, point[1] * 4.0]);
	assert!(curve_piece_count(&zoomed) > curve_piece_count(&wire));
}

#[test]
pub(super) fn curve_caps_round_path_ends_and_corners_but_not_smooth_joints() {
	let frame_allocator = bumpalo::Bump::new();
	let line = |from: [f32; 2], to: [f32; 2]| CurveSegment::Line {
		from: CurvePoint::new(from[0], from[1]),
		to: CurvePoint::new(to[0], to[1]),
	};
	let list = curve_list(curve_element(vec![
		line([10.0, 10.0], [30.0, 10.0]),
		// Continues straight on: a smooth joint.
		line([30.0, 10.0], [50.0, 10.0]),
		// Turns: a corner, which the segment that starts at it rounds.
		line([50.0, 10.0], [50.0, 40.0]),
		// No length: it leaves no primitive and its neighbors still meet.
		line([50.0, 40.0], [50.0, 40.0]),
		// Starts somewhere else: a new path.
		line([70.0, 70.0], [90.0, 70.0]),
	]));
	let (primitives, ..) = build(&list, Extent::square(100), &frame_allocator);

	// The cap flags sit above the piece and the piece count; see `curve_bits`.
	let caps: Vec<_> = primitives.iter().map(|primitive| primitive.data0 >> 16).collect();
	assert_eq!(
		caps,
		[
			UI_CURVE_CAP_START,
			0,
			UI_CURVE_CAP_START | UI_CURVE_CAP_END,
			UI_CURVE_CAP_START | UI_CURVE_CAP_END
		]
	);
}

/// Brute-force Gaussian blur of a rounded rectangle's coverage at `pixel`, the reference the
/// shader's closed-form shadow is checked against.
pub(super) fn reference_shadow(rect: [f32; 4], corner_radii: [f32; 4], sigma: f32, pixel: [f32; 2]) -> f32 {
	let inside = |x: f32, y: f32| {
		let half = [rect[2] * 0.5, rect[3] * 0.5];
		// Each quadrant rounds by its own corner: top left, top right, bottom right, bottom left.
		let (left, top) = (x < rect[0] + half[0], y < rect[1] + half[1]);
		let corner = match (left, top) {
			(true, true) => 0,
			(false, true) => 1,
			(false, false) => 2,
			(true, false) => 3,
		};
		let radius = corner_radii[corner].clamp(0.0, half[0].min(half[1]));
		let dx = ((x - rect[0] - half[0]).abs() - (half[0] - radius)).max(0.0);
		let dy = ((y - rect[1] - half[1]).abs() - (half[1] - radius)).max(0.0);
		let within = (x - rect[0]).clamp(0.0, rect[2]) == x - rect[0] && (y - rect[1]).clamp(0.0, rect[3]) == y - rect[1];
		within && dx * dx + dy * dy <= radius * radius + 0.0001
	};
	let step = 0.125;
	let reach = (sigma * 5.0 / step).ceil() as i32;
	let mut total = 0.0;
	for i in -reach..=reach {
		for j in -reach..=reach {
			let (ox, oy) = ((i as f32 + 0.5) * step, (j as f32 + 0.5) * step);
			if inside(pixel[0] + ox, pixel[1] + oy) {
				total += (-(ox * ox + oy * oy) / (2.0 * sigma * sigma)).exp();
			}
		}
	}
	total * step * step / (2.0 * std::f32::consts::PI * sigma * sigma)
}
