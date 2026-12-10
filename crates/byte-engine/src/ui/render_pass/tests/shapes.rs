//! Tests of the UI shaders' shadows, textures, glyphs, curves, and shapes in the BESL VM.

use super::*;

/// Verifies an outer shadow matches a brute-force blur of its caster, the rounded rectangle the CPU moved and spread,
/// with one radius for every corner or one radius per corner.
#[test]
pub(super) fn ui_fragment_besl_vm_shades_an_outer_shadow_like_a_gaussian_blur() {
	let rect = [10.0, 10.0, 40.0, 30.0];
	// The corner radii, the blur, the spread, the offset, and the pixels to compare.
	for (radii, sigma, spread, offset, pixels) in [
		(
			[8.0; 4],
			4.0,
			2.0,
			[3.0f32, 5.0f32],
			&[
				[33.0, 30.0],
				[11.0, 30.0],
				[8.0, 30.0],
				[33.0, 49.0],
				[12.0, 14.0],
				[52.0, 52.0],
				[1.0, 1.0],
			][..],
		),
		(
			[12.0, 0.0, 6.0, 2.0],
			3.0,
			0.0,
			[0.0, 0.0],
			&[
				[11.0, 11.0],
				[49.0, 11.0],
				[48.0, 39.0],
				[12.0, 39.0],
				[30.0, 25.0],
				[8.0, 25.0],
			],
		),
	] {
		// The CPU moves and spreads the caster before it reaches the record, so the record holds the caster itself.
		let caster = [
			rect[0] + offset[0] - spread,
			rect[1] + offset[1] - spread,
			rect[2] + spread * 2.0,
			rect[3] + spread * 2.0,
		];
		let caster_radii = radii.map(|radius| radius + spread);
		let shadow = UiPrimitive {
			bounds: [0.0, 0.0, 80.0, 80.0],
			color: [0.0, 0.0, 0.0, 1.0],
			a: caster,
			radii: half(caster_radii),
			sides: half([sigma, 0.0, 0.0, 0.0]),
			header: UI_KIND_SHADOW,
			data0: shape_bits(2.0, true, false),
		};
		let mut vm = UiFragmentVm::new(&[shadow], &[UiClipMaskEntry::NONE], None);
		for &pixel in pixels {
			let alpha = vm.at(0, pixel)[3];
			let expected = reference_shadow(caster, caster_radii, sigma, pixel);
			assert!(
				(alpha - expected).abs() < 0.02,
				"At {pixel:?} expected {expected}, found {alpha}"
			);
		}
	}
}

/// Verifies an inset shadow darkens the element's edges around a blurred hole and leaves its middle clear.
#[test]
pub(super) fn ui_fragment_besl_vm_shades_an_inset_shadow_around_its_hole() {
	let (rect, sigma, spread, offset) = ([0.0, 0.0, 40.0, 40.0], 3.0, 2.0, [0.0f32, 4.0f32]);
	let shadow = UiPrimitive {
		bounds: [0.0, 0.0, 40.0, 40.0],
		color: [0.0, 0.0, 0.0, 1.0],
		a: rect,
		sides: half([sigma, spread, offset[0], offset[1]]),
		header: UI_KIND_INSET_SHADOW,
		data0: shape_bits(2.0, false, false),
		..UiPrimitive::default()
	};
	let hole = [
		offset[0] + spread,
		offset[1] + spread,
		rect[2] - spread * 2.0,
		rect[3] - spread * 2.0,
	];
	let mut vm = UiFragmentVm::new(&[shadow], &[UiClipMaskEntry::NONE], None);
	for pixel in [[20.0, 20.0], [20.0, 0.5], [20.0, 39.5], [0.5, 20.0], [3.0, 8.0]] {
		let alpha = vm.at(0, pixel)[3];
		let expected = 1.0 - reference_shadow(hole, [0.0; 4], sigma, pixel);
		assert!(
			(alpha - expected).abs() < 0.02,
			"At {pixel:?} expected {expected}, found {alpha}"
		);
	}
}

/// Verifies a sharp inset shadow offset straight down, as a highlight along a top edge is drawn, paints that edge
/// and nothing along the sides, where its hole's edge lies on the element's.
#[test]
pub(super) fn ui_fragment_besl_vm_a_sharp_inset_shadow_leaves_the_edges_its_offset_keeps() {
	let card = UiPrimitive {
		bounds: [10.0, 10.0, 50.0, 30.0],
		color: [1.0, 1.0, 1.0, 1.0],
		a: [10.0, 10.0, 40.0, 20.0],
		radii: half([6.0; 4]),
		// No sigma, and an offset of one pixel down.
		sides: half([0.0, 0.0, 0.0, 1.0]),
		header: UI_KIND_INSET_SHADOW,
		// A squircle's corners, which the Gaussian path would draw circular.
		data0: shape_bits(4.0, true, false),
	};
	let mut vm = UiFragmentVm::new(&[card], &[UiClipMaskEntry::NONE], None);
	let mut alpha = |pixel: [f32; 2]| vm.at(0, pixel)[3];
	assert!(alpha([30.0, 10.5]) > 0.9, "the top edge shows the highlight");
	// Pixels across each side's edge, half and fully covered, and one inside the bottom corner's curve.
	for side in [[10.0, 20.0], [10.5, 20.0], [50.0, 20.0], [49.5, 20.0], [11.0, 28.0]] {
		let leak = alpha(side);
		assert!(leak < 0.01, "the side at {side:?} stays clear: {leak}");
	}
}

/// Verifies the textured kinds read their texture where the record says: an atlas glyph scales its alpha by the
/// atlas coverage, a sampled shadow paints its color with the blurred caster's alpha, and an image samples its own
/// texture slot and applies its opacity.
#[test]
pub(super) fn ui_fragment_besl_vm_textured_kinds_read_their_texture() {
	let quad = |kind: u32, color: [f16; 4], data0: u32| UiPrimitive {
		bounds: [0.0, 0.0, 4.0, 4.0],
		color,
		a: [0.0, 0.0, 1.0, 1.0],
		header: kind,
		data0,
		..UiPrimitive::default()
	};
	let shade = |primitive: UiPrimitive, textures: &mut [(&str, u32, &mut Texture)]| {
		let varyings = UiVaryings {
			pixel_position: [1.5, 1.5],
			uv: [0.5, 0.5],
			..UiVaryings::default()
		};
		UiFragmentVm::new(&[primitive], &[UiClipMaskEntry::NONE], None).run(varyings, textures)
	};

	// The atlas is the first element of the texture array.
	let mut atlas = Texture::from_texels(2, 2, &[[0.5, 0.0, 0.0, 1.0]; 4]);
	let glyph = shade(
		quad(UI_KIND_ATLAS_GLYPH, [0.2, 0.4, 0.6, 0.8], 0),
		&mut [("textures", UI_ATLAS_TEXTURE_SLOT, &mut atlas)],
	);
	assert_vec4_close(glyph, [0.2, 0.4, 0.6, 0.4]);

	let (mut full, mut half) = (
		Texture::from_texels(4, 4, &[[0.25; 4]; 16]),
		Texture::from_texels(2, 2, &[[0.0; 4]; 4]),
	);
	let shadow = shade(
		quad(UI_KIND_SAMPLED_SHADOW, [0.1, 0.2, 0.3, 0.8], 0),
		&mut [("full_blurred_texture", 0, &mut full), ("half_blurred_texture", 0, &mut half)],
	);
	assert_vec4_close(shadow, [0.1, 0.2, 0.3, 0.2]);

	let mut texture = Texture::from_texels(1, 1, &[[0.1, 0.2, 0.3, 0.8]]);
	let image = shade(
		quad(UI_KIND_IMAGE, [1.0, 1.0, 1.0, 0.5], 7),
		&mut [("textures", 7, &mut texture)],
	);
	assert_vec4_close(image, [0.1, 0.2, 0.3, 0.4]);
}

/// Runs the production shaders at every pixel center of a label's glyph quads.
///
/// Returns each covered pixel with the alpha the shader wrote, which is the glyph coverage for an opaque white label.
pub(super) fn slug_label_coverage(content: &str, position: [f32; 2], font_size: f32, extent: u32) -> Vec<([u32; 2], f32)> {
	let mut text_system = TextSystem::new();
	let mut glyphs = UiGlyphCurves::new(UI_SLUG_CURVE_CAPACITY, UI_SLUG_BAND_CAPACITY);
	let mut masks = UiMaskTable::default();
	let arena = bumpalo::Bump::new();
	let draw_list = UiDrawList {
		layout_size: [extent as f32; 2],
		texts: vec![UiTextDrawElement {
			place: UiDrawPlace {
				position,
				size: [extent as f32; 2],
				..Default::default()
			},
			color: RGBA::white(),
			font_size,
			font: None,
			wrap: None,
			text: content.to_string(),
		}],
		..UiDrawList::default()
	};
	let geometry = build_ui_slug_geometry(
		&draw_list,
		Extent::square(extent),
		&mut text_system,
		&mut glyphs,
		&mut masks,
		&arena,
		None,
	);

	let mut vertex = UiVertexVm::new(&geometry.primitives, masks.entries(), [extent as f32; 2]);
	let mut fragment = UiFragmentVm::new(&geometry.primitives, masks.entries(), Some(&glyphs));
	let mut pixels = Vec::new();
	for glyph in 0..geometry.primitives.len() as u32 {
		rasterize_primitive(&mut vertex, &mut fragment, glyph, |[x, y], color| {
			pixels.push(([x as u32, y as u32], color[3]));
		});
	}
	pixels
}

/// Verifies that packed outlines evaluated by the Slug shader cover the same pixels as the CPU rasterizer.
#[test]
pub(super) fn ui_fragment_besl_vm_slug_glyphs_match_rasterized_coverage() {
	let mut fonts = TextSystem::new();
	if !fonts.has_font() {
		return;
	}
	for (character, font_size) in [('@', 32.0f32), ('g', 24.0), ('B', 16.0), ('W', 12.0), ('8', 48.0)] {
		// A whole-pixel pen and baseline put the shader's samples on the rasterizer's pixel grid.
		let position = [8.0f32, 4.0];
		let line = fonts.line_metrics(0, font_size).unwrap();
		let baseline = (position[1] + line.ascent.max(font_size * 0.8f32)).round();
		let glyph = fonts
			.glyph_by_key(crate::ui::font::GlyphKey::new(character, font_size))
			.unwrap()
			.clone();
		let left = position[0] as i32 + glyph.xmin;
		let top = baseline as i32 - glyph.ymin - glyph.height as i32;

		let pixels = slug_label_coverage(&character.to_string(), position, font_size, 96);
		// The quad spans the whole bitmap, so no rasterized coverage goes unsampled.
		assert!(pixels.len() >= (glyph.width * glyph.height) as usize);
		let (mut total, mut worst) = (0.0f32, 0.0f32);
		for ([x, y], coverage) in &pixels {
			let (column, row) = (*x as i32 - left, *y as i32 - top);
			let inside = column >= 0 && row >= 0 && column < glyph.width as i32 && row < glyph.height as i32;
			let expected = if inside {
				glyph.bitmap[(row as u32 * glyph.width + column as u32) as usize] as f32 / 255.0
			} else {
				0.0
			};
			total += (coverage - expected).abs();
			worst = worst.max((coverage - expected).abs());
		}
		// Two rays per pixel estimate the exact area the rasterizer integrates, so single edge
		// pixels may differ while the glyph as a whole must agree closely.
		let mean = total / pixels.len() as f32;
		assert!(
			mean < 0.03,
			"'{character}' at {font_size} px differs by {mean} per pixel on average"
		);
		assert!(
			worst < 0.35,
			"'{character}' at {font_size} px differs by {worst} at one pixel"
		);
	}
}

/// Verifies the vertex shader pulls a quad's corners, texture rectangle, and record index without vertex buffers.
#[test]
pub(super) fn ui_vertex_besl_vm_pulls_quads_from_primitive_records() {
	let primitives = [
		UiPrimitive::default(),
		UiPrimitive {
			bounds: [20.0, 20.0, 80.0, 60.0],
			a: [0.25, 0.5, 0.75, 1.0],
			header: UI_KIND_IMAGE,
			..UiPrimitive::default()
		},
		masked(
			UiPrimitive {
				bounds: [20.0, 20.0, 80.0, 60.0],
				..UiPrimitive::default()
			},
			1,
		),
	];
	// A quarter turn clockwise around the quad's top left corner.
	let masks = [
		UiClipMaskEntry::NONE,
		UiClipMaskEntry {
			rotation: [0.0, 1.0, 40.0, 0.0],
			..UiClipMaskEntry::NONE
		},
	];
	let mut vertex = UiVertexVm::new(&primitives, &masks, [200.0, 100.0]);

	// Six vertices per record, so a draw that starts at record one reaches it with its first vertex.
	let corners: Vec<_> = (0..6).map(|index| vertex.run(1, index)).collect();
	let pixels: Vec<_> = corners.iter().map(|(_, varyings)| varyings.pixel_position).collect();
	assert_eq!(
		pixels,
		[
			[20.0, 20.0],
			[80.0, 20.0],
			[80.0, 60.0],
			[80.0, 60.0],
			[20.0, 60.0],
			[20.0, 20.0]
		]
	);
	assert_vec4_close(corners[0].0, [-0.8, 0.6, 0.0, 1.0]);
	assert_vec4_close(corners[2].0, [-0.2, -0.2, 0.0, 1.0]);
	assert_vec2_close(corners[0].1.uv, [0.25, 0.5]);
	assert_vec2_close(corners[2].1.uv, [0.75, 1.0]);
	assert!(corners.iter().all(|(_, varyings)| varyings.primitive == 1));
	// The next six vertices of the same draw belong to the next record.
	assert_eq!(vertex.run(0, 6).1.primitive, 1);
	// A turned quad moves on screen while its fragments keep shading where it was laid out. It
	// also grows by a pixel, which the fragment stage fades its edges across.
	let (position, turned) = vertex.run(2, 1);
	assert_vec2_close(turned.pixel_position, [81.0, 19.0]);
	assert_vec2_close(turned.backdrop_position.unwrap(), [21.0, 81.0]);
	assert_vec4_close(position, [-0.79, -0.62, 0.0, 1.0]);
}

/// The distance from a point to a cubic, by dense sampling.
pub(super) fn distance_to_cubic(cubic: &[[f32; 2]; 4], point: [f32; 2]) -> f32 {
	let samples = 4000;
	let at = |t: f32| {
		let s = 1.0 - t;
		[0, 1].map(|axis| {
			s * s * s * cubic[0][axis]
				+ 3.0 * s * s * t * cubic[1][axis]
				+ 3.0 * s * t * t * cubic[2][axis]
				+ t * t * t * cubic[3][axis]
		})
	};
	(0..samples)
		.map(|index| {
			let (from, to) = (at(index as f32 / samples as f32), at((index + 1) as f32 / samples as f32));
			let (dx, dy) = (to[0] - from[0], to[1] - from[1]);
			let t = (((point[0] - from[0]) * dx + (point[1] - from[1]) * dy) / (dx * dx + dy * dy).max(1e-12)).clamp(0.0, 1.0);
			(point[0] - from[0] - dx * t).hypot(point[1] - from[1] - dy * t)
		})
		.fold(f32::INFINITY, f32::min)
}

/// Verifies that the pieces of an analytic curve tile its stroke: every pixel matches the exact
/// distance to the curve, no pixel is shaded by two pieces, and no stroke pixel falls outside the quads.
#[test]
pub(super) fn ui_shaders_besl_vm_draw_an_analytic_curve_without_seams() {
	let frame_allocator = bumpalo::Bump::new();
	let extent = 64u32;
	for (segment, stroke_width) in [
		(
			CurveSegment::Cubic {
				from: CurvePoint::new(6.5, 10.25),
				control0: CurvePoint::new(34.0, 10.25),
				control1: CurvePoint::new(30.0, 52.0),
				to: CurvePoint::new(57.0, 52.75),
			},
			3.0,
		),
		(
			CurveSegment::Quadratic {
				from: CurvePoint::new(8.0, 50.0),
				control: CurvePoint::new(30.0, 4.0),
				to: CurvePoint::new(56.0, 44.0),
			},
			1.5,
		),
		(
			CurveSegment::Line {
				from: CurvePoint::new(9.0, 9.5),
				to: CurvePoint::new(52.25, 40.0),
			},
			2.0,
		),
	] {
		let cubic = match segment {
			CurveSegment::Cubic {
				from,
				control0,
				control1,
				to,
			} => [from, control0, control1, to].map(|point| [point.x, point.y]),
			CurveSegment::Quadratic { from, control, to } => {
				let third = |a: CurvePoint, b: CurvePoint| [a.x + (b.x - a.x) * 2.0 / 3.0, a.y + (b.y - a.y) * 2.0 / 3.0];
				[[from.x, from.y], third(from, control), third(to, control), [to.x, to.y]]
			}
			CurveSegment::Line { from, to } => [[from.x, from.y], [from.x, from.y], [to.x, to.y], [to.x, to.y]],
		};
		let list = UiDrawList {
			layout_size: [extent as f32; 2],
			curves: vec![UiCurveDrawElement {
				stroke_width,
				..curve_element(vec![segment.clone()])
			}],
			..UiDrawList::default()
		};
		let (primitives, _, masks, _) = build(&list, Extent::square(extent), &frame_allocator);
		let mut vertex = UiVertexVm::new(&primitives, masks.entries(), [extent as f32; 2]);
		let mut fragment = UiFragmentVm::new(&primitives, &[UiClipMaskEntry::NONE], None);

		// Alpha per pixel, and how many pieces shaded it at all.
		let mut coverage = vec![(0.0f32, 0u32); (extent * extent) as usize];
		for piece in 0..primitives.len() as u32 {
			rasterize_primitive(&mut vertex, &mut fragment, piece, |[x, y], color| {
				if x < 0 || y < 0 || x >= extent as i32 || y >= extent as i32 || color[3] <= 0.0 {
					return;
				}
				let pixel = &mut coverage[(y as u32 * extent + x as u32) as usize];
				// Alpha blending accumulates coverage the way the layer does.
				pixel.0 = pixel.0 + color[3] * (1.0 - pixel.0);
				pixel.1 += 1;
			});
		}

		// Only a cubic is approximated, by quadratics that stay within the fit tolerance of it.
		let tolerance = if matches!(segment, CurveSegment::Cubic { .. }) {
			CURVE_QUADRATIC_TOLERANCE_PIXELS + 0.01
		} else {
			0.001
		};
		for y in 0..extent {
			for x in 0..extent {
				let (alpha, pieces) = coverage[(y * extent + x) as usize];
				let distance = distance_to_cubic(&cubic, [x as f32 + 0.5, y as f32 + 0.5]);
				let expected = (0.5 - (distance - stroke_width * 0.5)).clamp(0.0, 1.0);
				assert!(
					(alpha - expected).abs() < tolerance,
					"{segment:?}: pixel ({x}, {y}) has coverage {alpha}, expected {expected}"
				);
				assert!(pieces <= 1, "{segment:?}: pixel ({x}, {y}) is shaded by {pieces} pieces");
			}
		}
	}
}

/// Verifies that a curve's hard clip reaches the fragment shader through its mask entry.
#[test]
pub(super) fn ui_fragment_besl_vm_clips_curves_per_pixel() {
	let frame_allocator = bumpalo::Bump::new();
	let list = UiDrawList {
		layout_size: [64.0, 64.0],
		curves: vec![UiCurveDrawElement {
			place: UiDrawPlace {
				clip: Some(DrawClip {
					position: [0.0, 0.0],
					size: [32.0, 64.0],
				}),
				..curve_element(vec![CurveSegment::Line {
					from: CurvePoint::new(8.0, 20.5),
					to: CurvePoint::new(56.0, 20.5),
				}])
				.place
			},
			..curve_element(vec![CurveSegment::Line {
				from: CurvePoint::new(8.0, 20.5),
				to: CurvePoint::new(56.0, 20.5),
			}])
		}],
		..UiDrawList::default()
	};
	let (primitives, _, masks, _) = build(&list, Extent::square(64), &frame_allocator);
	let mut vertex = UiVertexVm::new(&primitives, masks.entries(), [64.0; 2]);
	let mut fragment = UiFragmentVm::new(&primitives, masks.entries(), None);

	let (mut inside, mut outside) = (0.0f32, 0.0f32);
	rasterize_primitive(&mut vertex, &mut fragment, 0, |[x, _], color| {
		if x < 32 {
			inside += color[3];
		} else {
			outside += color[3];
		}
	});
	assert!(inside > 50.0, "the visible half of the line must be drawn, found {inside}");
	assert_eq!(outside, 0.0);
}

/// The `UiRectFragment` struct describes one fragment of a rectangle layer for the BESL VM tests.
pub(super) struct UiRectFragment {
	pub(super) color: [f32; 4],
	/// The paint's end color and pixel axis; `None` paints `color` flat.
	pub(super) gradient: Option<([f32; 4], [f32; 4])>,
	pub(super) pixel_position: [f32; 2],
	pub(super) rect: [f32; 4],
	pub(super) corner_radius: f32,
	pub(super) corner_exponent: f32,
	pub(super) stroke_width: f32,
	/// Radii per corner, top left, top right, bottom right, bottom left, in place of `corner_radius` on all four.
	pub(super) corner_radii: Option<[f32; 4]>,
	/// Widths per side, top, right, bottom, left, in place of `stroke_width` on all four.
	pub(super) stroke_sides: Option<[f32; 4]>,
	pub(super) mask: Option<UiClipMaskEntry>,
}

impl Default for UiRectFragment {
	/// Provides a centered fill invocation whose output should preserve the input color.
	fn default() -> Self {
		Self {
			color: [0.2, 0.4, 0.6, 0.8],
			gradient: None,
			pixel_position: [50.0, 50.0],
			rect: [0.0, 0.0, 100.0, 100.0],
			corner_radius: 12.0,
			corner_exponent: 2.0,
			stroke_width: 0.0,
			corner_radii: None,
			stroke_sides: None,
			mask: None,
		}
	}
}

/// Executes the production UI fragment shader for one fragment of a rectangle layer.
pub(super) fn run_ui_rect_fragment_vm(values: UiRectFragment) -> [f32; 4] {
	let radii = values.corner_radii.unwrap_or([values.corner_radius; 4]);
	let sides = values.stroke_sides.unwrap_or([values.stroke_width; 4]);
	let mut paints = UiPaintTable::default();
	let mut rectangle = UiPrimitive {
		bounds: [
			values.rect[0],
			values.rect[1],
			values.rect[0] + values.rect[2],
			values.rect[1] + values.rect[3],
		],
		color: half(values.color),
		a: values.rect,
		radii: half(radii),
		sides: half(sides),
		header: UI_KIND_RECT,
		data0: shape_bits(values.corner_exponent, largest(radii) >= 0.0001, largest(sides) > 0.0),
	};
	rectangle.set_mask(values.mask.is_some() as u32);
	if let Some((color_end, axis)) = values.gradient {
		rectangle.set_paint(paints.push(UiPaintEntry {
			axis,
			color_end: half(color_end),
			..UiPaintEntry::default()
		}));
	}
	let masks = [UiClipMaskEntry::NONE, values.mask.unwrap_or(UiClipMaskEntry::NONE)];
	UiFragmentVm::new(&[rectangle], &masks, None)
		.with_paints(&paints)
		.at(0, values.pixel_position)
}

/// Executes the production UI fragment shader for one fragment of a trapezoid layer.
pub(super) fn run_ui_trapezoid_fragment_vm(
	rect: [f32; 4],
	trapezoid: Trapezoid,
	stroke_widths: [f32; 4],
	pixel_position: [f32; 2],
) -> f32 {
	let insets = trapezoid.fitted(rect[2], rect[3]);
	let stroked = stroke_widths.iter().any(|&w| w > 0.0);
	let primitive = UiPrimitive {
		bounds: [rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]],
		color: [1.0, 1.0, 1.0, 1.0],
		a: rect,
		radii: half(insets),
		sides: half(stroke_widths),
		header: UI_KIND_TRAPEZOID,
		data0: if trapezoid.vertical { TRAPEZOID_VERTICAL } else { 0 }
			| if stroked { SHAPE_STROKED } else { 0 },
	};
	UiFragmentVm::new(&[primitive], &[UiClipMaskEntry::NONE], None).at(0, pixel_position)[3]
}

/// Executes the production UI fragment shader for one fragment of a sector layer.
pub(super) fn run_ui_sector_fragment_vm(rect: [f32; 4], sector: Sector, stroke_width: f32, pixel_position: [f32; 2]) -> f32 {
	let primitive = UiPrimitive {
		bounds: [rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]],
		color: [1.0, 1.0, 1.0, 1.0],
		a: rect,
		radii: half([sector.inset, 0.0, 0.0, 0.0]),
		sides: half([sector.inner, sector.start, sector.sweep, stroke_width]),
		header: UI_KIND_SECTOR,
		data0: if sector.sweep >= Sector::FULL_TURN {
			SECTOR_FULL_TURN
		} else {
			0
		},
	};
	UiFragmentVm::new(&[primitive], &[UiClipMaskEntry::NONE], None).at(0, pixel_position)[3]
}

/// Verifies a container layer's feather fades that layer's own fill from its edges inward, and leaves its shadow whole.
#[test]
pub(super) fn layer_feather_fades_its_own_fill_from_the_edges() {
	let mut engine = Engine::new();
	engine.mount(async move |ctx| {
		ctx.element("panel")
			.container(|c| {
				c.absolute_position(10, 10).size(80.into()).style(ConcreteStyle::from_layers([
					ConcreteLayer::default()
						.shadow(crate::ui::Shadow::new([0.0, 0.0], 0.0).spread(4.0))
						.feather(EdgeFeather::all(10.0)),
					ConcreteLayer::default().feather(EdgeFeather::edges(10.0, 0.0, 0.0, 20.0)),
				]))
			})
			.await;
	});
	let arena = bumpalo::Bump::new();
	engine.evaluate(Size::new(100, 100), &arena);
	let mut draw_list = UiDrawList::default();
	update_from_render(engine.render(), &mut draw_list);
	let mut masks = UiMaskTable::default();
	let mut paints = UiPaintTable::default();
	let geometry = build_ui_primitives_uncached(&draw_list, Extent::square(100), &arena, Vec::new(), &mut masks, &mut paints);
	let mut fragment = UiFragmentVm::new(&geometry.primitives, masks.entries(), None);
	// The frame's clear quad comes first and is a rectangle too, so the layers are found from the end.
	let index = |kind: u32| {
		geometry
			.primitives
			.iter()
			.rposition(|primitive| primitive.kind() == kind)
			.expect("expected the panel's layer") as u32
	};
	let mut alpha = |kind: u32, pixel_position: [f32; 2]| fragment.at(index(kind), pixel_position)[3];

	// The fill spans 10 to 90; its left edge fades over 20 units and its top over 10.
	assert!((alpha(UI_KIND_RECT, [50.0, 50.0]) - 1.0).abs() < 0.001);
	assert!((alpha(UI_KIND_RECT, [20.0, 50.0]) - 0.5).abs() < 0.001);
	assert!((alpha(UI_KIND_RECT, [50.0, 15.0]) - 0.5).abs() < 0.001);
	assert!(alpha(UI_KIND_RECT, [11.0, 50.0]) < 0.05);
	// Edges without a width stay whole.
	assert!((alpha(UI_KIND_RECT, [89.5, 50.0]) - 1.0).abs() < 0.001);
	assert!((alpha(UI_KIND_SHADOW, [8.0, 50.0]) - 1.0).abs() < 0.05);
}

/// Verifies the trapezoid field covers only the slanted quad and strokes each side by its own width.
#[test]
pub(super) fn ui_fragment_besl_vm_covers_only_the_trapezoid() {
	let rect = [0.0, 0.0, 100.0, 50.0];
	// Horizontal trapezoid: top spans [20, 80], bottom spans [0, 100].
	let tab = Trapezoid::new().left(20.0).right(20.0);
	let coverage = |x: f32, y: f32| run_ui_trapezoid_fragment_vm(rect, tab, [0.0; 4], [x, y]);
	assert!(coverage(50.0, 25.0) > 0.99);
	assert!(coverage(5.0, 45.0) > 0.99);
	assert!(coverage(95.0, 45.0) > 0.99);
	assert!(coverage(5.0, 5.0) < 0.01);
	assert!(coverage(95.0, 5.0) < 0.01);
	// On the left slanted edge from (20, 0) to (0, 50), midpoint (10, 25) sits at half coverage.
	assert!((coverage(10.0, 25.0) - 0.5).abs() < 0.05);

	// Vertical trapezoid: left stays [0, 100], right narrows to [20, 80] in a 50x100 box.
	let vertical_rect = [0.0, 0.0, 50.0, 100.0];
	let side = Trapezoid::new().top(-20.0).bottom(-20.0);
	assert!(run_ui_trapezoid_fragment_vm(vertical_rect, side, [0.0; 4], [25.0, 50.0]) > 0.99);
	assert!(run_ui_trapezoid_fragment_vm(vertical_rect, side, [0.0; 4], [5.0, 5.0]) > 0.99);
	assert!(run_ui_trapezoid_fragment_vm(vertical_rect, side, [0.0; 4], [45.0, 5.0]) < 0.01);
	assert!(run_ui_trapezoid_fragment_vm(vertical_rect, side, [0.0; 4], [45.0, 95.0]) < 0.01);

	// Degenerate top edge forms a 45° triangle with apex at (50, 0).
	let triangle = Trapezoid::new().left_degrees(45.0).right_degrees(45.0);
	assert!(run_ui_trapezoid_fragment_vm(rect, triangle, [0.0; 4], [50.0, 25.0]) > 0.99);
	assert!(run_ui_trapezoid_fragment_vm(rect, triangle, [0.0; 4], [15.0, 10.0]) < 0.01);
	assert!(run_ui_trapezoid_fragment_vm(rect, triangle, [0.0; 4], [85.0, 10.0]) < 0.01);

	// Uniform stroke covers the slanted edges and drops the interior.
	let stroked = |x: f32, y: f32| run_ui_trapezoid_fragment_vm(rect, tab, [4.0; 4], [x, y]);
	assert!(stroked(50.0, 25.0) < 0.01);
	assert!(stroked(50.0, 2.0) > 0.99);
	assert!(stroked(12.0, 25.0) > 0.99);

	// Per-side stroke: only the right slanted edge is stroked; top, bottom, and left stay clear.
	let right_only = |x: f32, y: f32| run_ui_trapezoid_fragment_vm(rect, tab, [0.0, 4.0, 0.0, 0.0], [x, y]);
	assert!(right_only(88.0, 25.0) > 0.99);
	assert!(right_only(12.0, 25.0) < 0.01);
	assert!(right_only(50.0, 2.0) < 0.01);
	assert!(right_only(50.0, 48.0) < 0.01);
}

/// Verifies the sector field covers the ring inside its sweep and nothing else.
#[test]
pub(super) fn ui_fragment_besl_vm_covers_only_the_sector() {
	let rect = [0.0, 0.0, 200.0, 200.0];
	// A quarter ring from straight down to the left, spanning half the radius outward.
	let sector = Sector::new(std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2, 0.5);
	let coverage = |x: f32, y: f32| run_ui_sector_fragment_vm(rect, sector, 0.0, [x, y]);

	// Inside the ring, in the swept quadrant, which is down-left on screen.
	assert!(coverage(100.0 - 50.0, 100.0 + 50.0) > 0.99);
	// The same radius in the three other quadrants is outside the sweep.
	assert!(coverage(100.0 + 50.0, 100.0 + 50.0) < 0.01);
	assert!(coverage(100.0 - 50.0, 100.0 - 50.0) < 0.01);
	assert!(coverage(100.0 + 50.0, 100.0 - 50.0) < 0.01);
	// Inside the hole and past the outer radius.
	assert!(coverage(100.0 - 20.0, 100.0 + 20.0) < 0.01);
	assert!(coverage(100.0 - 90.0, 100.0 + 90.0) < 0.01);

	// An inset clears a constant band along each straight edge. The start edge points straight down,
	// so pixels left of it by less than the inset are out while those further left are in.
	let inset = sector.inset(6.0);
	assert!(run_ui_sector_fragment_vm(rect, inset, 0.0, [100.0 - 3.0, 100.0 + 70.0]) < 0.01);
	assert!(run_ui_sector_fragment_vm(rect, inset, 0.0, [100.0 - 10.0, 100.0 + 70.0]) > 0.99);

	// A full turn ignores the start angle and covers the whole ring.
	let ring = Sector::new(3.0, Sector::FULL_TURN, 0.5);
	assert!(run_ui_sector_fragment_vm(rect, ring, 0.0, [100.0 + 50.0, 100.0 - 50.0]) > 0.99);

	// A stroke keeps the boundary and drops the interior.
	let stroked = |x: f32, y: f32| run_ui_sector_fragment_vm(rect, sector, 4.0, [x, y]);
	assert!(stroked(100.0 - 50.0, 100.0 + 50.0) < 0.01);
	// Two pixels inside the outer edge, along the middle of the sweep.
	assert!(
		stroked(
			100.0 - 98.0 * std::f32::consts::FRAC_1_SQRT_2,
			100.0 + 98.0 * std::f32::consts::FRAC_1_SQRT_2
		) > 0.9
	);
	// Inside the inner edge as well, where the stroke also runs.
	assert!(
		stroked(
			100.0 - 52.0 * std::f32::consts::FRAC_1_SQRT_2,
			100.0 + 52.0 * std::f32::consts::FRAC_1_SQRT_2
		) > 0.9
	);
}

/// Verifies a stroke leaves its hollow center out, each corner rounds by its own radius, and each side strokes by its
/// own width, which leaves an elliptical inner corner where adjacent widths differ.
#[test]
pub(super) fn ui_fragment_besl_vm_shapes_rectangles_by_corner_and_side() {
	let at = |corner_radius: f32, corner_radii, stroke_sides, pixel_position| {
		run_ui_rect_fragment_vm(UiRectFragment {
			corner_radius,
			corner_radii,
			stroke_sides,
			pixel_position,
			..Default::default()
		})[3]
	};
	let solid = |alpha: f32| (alpha - 0.8).abs() < 0.001;
	for corner_radius in [12.0, 0.0] {
		let stroke = Some([3.0; 4]);
		assert!(
			at(corner_radius, None, stroke, [50.0, 50.0]) < 0.001,
			"the stroke's center is hollow"
		);
		assert!(
			solid(at(corner_radius, None, stroke, [1.5, 50.0])),
			"the stroke's edge is solid"
		);
	}

	let corners = Some([20.0, 0.0, 10.0, 0.0]);
	assert!(
		at(0.0, corners, None, [2.0, 2.0]) < 0.001,
		"the rounded top left leaves its tip out"
	);
	assert!(
		solid(at(0.0, corners, None, [98.0, 2.0])),
		"the square top right covers its tip"
	);
	assert!(
		at(0.0, corners, None, [98.0, 98.0]) < 0.001,
		"the rounded bottom right leaves its tip out"
	);
	assert!(
		solid(at(0.0, corners, None, [95.5, 95.5])),
		"but covers what's inside its smaller curve"
	);

	let rule = Some([0.0, 0.0, 4.0, 0.0]);
	assert!(solid(at(0.0, None, rule, [50.0, 98.0])), "the bottom side draws");
	assert!(at(0.0, None, rule, [50.0, 1.5]) < 0.001, "the top side doesn't");
	assert!(at(0.0, None, rule, [1.5, 50.0]) < 0.001, "nor the left");
	// Corners of radius 20 under sides 2 down and 10 across leave inner corners 10 across and 18 down.
	let uneven = Some([2.0, 10.0, 2.0, 10.0]);
	assert!(
		(at(20.0, None, uneven, [12.0, 6.0]) - 0.8).abs() < 0.01,
		"outside the inner ellipse is border"
	);
	assert!(at(20.0, None, uneven, [16.0, 12.0]) < 0.01, "inside it is the hole");
	assert!(at(20.0, None, uneven, [50.0, 50.0]) < 0.001, "and so is the middle");
}

/// A draw motion in layout units that maps every current point `x` to `linear * x + offset`.
pub(super) fn draw_motion(linear: [f32; 4], offset: [f32; 2], position: [f32; 2], size: [f32; 2]) -> UiDrawMotion {
	UiDrawMotion {
		linear,
		offset,
		clip_offset: [0.0; 4],
		position,
		size,
		clip: None,
	}
}
