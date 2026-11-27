//! Tests of motion-blurred UI draws.

use super::*;

/// Resolves `motion` into a mask table at one pixel per layout unit and returns the moving primitive's mask index.
pub(super) fn moving_mask(table: &mut UiMaskTable, motion: UiDrawMotion, blur: UiMotionBlur) -> u32 {
	table.set_motions(&[motion], blur);
	table.index(None, draw_clip_mask_from_layout(None, None, 1), 1.0, 1.0)
}

pub(super) const FULL_SHUTTER: UiMotionBlur = UiMotionBlur {
	shutter_fraction: 1.0,
	max_radius: 32.0,
	taps: 32,
};

/// Verifies a moving square shades each pixel with its coverage averaged over the shutter.
#[test]
pub(super) fn ui_fragment_besl_vm_averages_a_moving_square_over_the_shutter() {
	// The square was drawn 16 pixels to the right when the shutter opened.
	let rect = [40.0, 40.0, 20.0, 20.0];
	let mut table = UiMaskTable::default();
	let mask = moving_mask(
		&mut table,
		draw_motion([1.0, 0.0, 0.0, 1.0], [16.0, 0.0], [40.0, 40.0], [20.0, 20.0]),
		FULL_SHUTTER,
	);
	let square = masked(
		UiPrimitive {
			bounds: [40.0, 40.0, 60.0, 60.0],
			color: [0.2, 0.4, 0.6, 1.0],
			a: rect,
			data0: shape_bits(2.0, false, false),
			header: UI_KIND_RECT,
			..UiPrimitive::default()
		},
		mask,
	);
	let mut vm = UiFragmentVm::moving(&[square], table.entries(), None);
	// The reference integrates the square's pixel-area coverage finely over the shutter.
	let reference = |x: f32| {
		let steps = 4096;
		(0..steps)
			.map(|step| {
				let left = rect[0] + 16.0 * (step as f32 + 0.5) / steps as f32;
				(x.min(left + rect[2]) - (x - 1.0).max(left)).clamp(0.0, 1.0)
			})
			.sum::<f32>()
			/ steps as f32
	};
	for x in [35.5, 41.5, 50.5, 58.5, 62.5, 70.5, 75.5, 80.5] {
		let shaded = vm.at(0, [x, 50.0]);
		let expected = reference(x + 0.5);
		assert!(
			(shaded[3] - expected).abs() < 0.02,
			"coverage at {x}: shaded {} expected {expected}",
			shaded[3]
		);
		if shaded[3] > 0.0 {
			assert!(
				(shaded[0] - 0.2).abs() < 0.001 && (shaded[2] - 0.6).abs() < 0.001,
				"color at {x}: {shaded:?}"
			);
		}
	}
}

/// Verifies a square that grew about its middle fades its outer ring, which it covered only late in the shutter.
#[test]
pub(super) fn ui_fragment_besl_vm_blurs_a_square_that_grew() {
	// The square was half as large, about the same middle, when the shutter opened.
	let rect = [40.0, 40.0, 20.0, 20.0];
	let mut table = UiMaskTable::default();
	let mask = moving_mask(
		&mut table,
		draw_motion([0.5, 0.0, 0.0, 0.5], [25.0, 25.0], [40.0, 40.0], [20.0, 20.0]),
		FULL_SHUTTER,
	);
	let square = masked(
		UiPrimitive {
			bounds: [40.0, 40.0, 60.0, 60.0],
			color: [0.2, 0.4, 0.6, 1.0],
			a: rect,
			data0: shape_bits(2.0, false, false),
			header: UI_KIND_RECT,
			..UiPrimitive::default()
		},
		mask,
	);
	let mut vm = UiFragmentVm::moving(&[square], table.entries(), None);
	let alpha = |vm: &mut UiFragmentVm, x: f32| vm.at(0, [x, 50.0])[3];
	// The left edge sat at 45 when the shutter opened, so the pixel at 41 was covered for the last fifth of it.
	let ring = alpha(&mut vm, 41.5);
	assert!(ring > 0.05 && ring < 0.4, "the outer ring fades: {ring}");
	assert!(alpha(&mut vm, 50.5) > 0.99, "the middle stays covered");
}

/// Averages a still fragment shader's alpha over `steps` points of a straight shutter path, the reference the
/// single-sample motion paths are checked against.
pub(super) fn still_average(vm: &mut UiFragmentVm, primitive: u32, pixel: [f32; 2], translation: [f32; 2], steps: u32) -> f32 {
	(0..steps)
		.map(|step| {
			let t = (step as f32 + 0.5) / steps as f32;
			vm.at(primitive, [pixel[0] - translation[0] * t, pixel[1] - translation[1] * t])[3]
		})
		.sum::<f32>()
		/ steps as f32
}

/// Verifies a translating rounded card matches the average of still cards along its path, inside and at its edges.
#[test]
pub(super) fn ui_fragment_besl_vm_a_translating_rounded_card_matches_still_cards_along_its_path() {
	let rect = [30.0, 30.0, 40.0, 30.0];
	let card = UiPrimitive {
		bounds: [30.0, 30.0, 70.0, 60.0],
		color: [0.9, 0.5, 0.1, 1.0],
		a: rect,
		data0: shape_bits(2.0, true, false),
		radii: [8.0; 4],
		header: UI_KIND_RECT,
		..UiPrimitive::default()
	};
	let mut table = UiMaskTable::default();
	let mask = moving_mask(
		&mut table,
		draw_motion([1.0, 0.0, 0.0, 1.0], [6.0, 12.0], [30.0, 30.0], [40.0, 30.0]),
		FULL_SHUTTER,
	);
	let record = table.motion_of(mask).unwrap();
	let mut moving = UiFragmentVm::moving(&[masked(card, mask)], table.entries(), None);
	let mut still = UiFragmentVm::new(&[card], &[UiClipMaskEntry::NONE], None);
	let mut worst = 0.0f32;
	for y in (24..76).step_by(3) {
		for x in (24..80).step_by(3) {
			let pixel = [x as f32 + 0.5, y as f32 + 0.5];
			let shaded = moving.at(0, pixel)[3];
			let expected = still_average(&mut still, 0, pixel, record.translation, 64);
			worst = worst.max((shaded - expected).abs());
		}
	}
	// Edge pixels take one sample per pixel of travel, so they may step by about one sample's share.
	assert!(worst < 0.08, "a pixel differs by {worst}");
}

/// Verifies a moving glyph matches the average of still glyphs along its path.
#[test]
pub(super) fn ui_fragment_besl_vm_a_moving_glyph_matches_still_glyphs_along_its_path() {
	let mut fonts = TextSystem::new();
	if !fonts.has_font() {
		return;
	}
	for translation in [[0.0f32, 9.0], [-7.0, 0.0]] {
		let build = |motion: Option<UiDrawMotion>| {
			let mut text_system = TextSystem::new();
			let mut glyphs = UiGlyphCurves::new(UI_SLUG_CURVE_CAPACITY, UI_SLUG_BAND_CAPACITY);
			let mut masks = UiMaskTable::default();
			masks.set_motions(motion.as_slice(), FULL_SHUTTER);
			let arena = bumpalo::Bump::new();
			let draw_list = UiDrawList {
				layout_size: [64.0; 2],
				texts: vec![UiTextDrawElement {
					place: UiDrawPlace {
						position: [16.0, 16.0],
						size: [48.0; 2],
						clip_mask: draw_clip_mask_from_layout(None, None, motion.is_some() as u32),
						..Default::default()
					},
					color: RGBA::white(),
					font_size: 24.0,
					font: None,
					wrap: None,
					text: "B".to_string(),
				}],
				..UiDrawList::default()
			};
			let geometry = build_ui_slug_geometry(
				&draw_list,
				Extent::square(64),
				&mut text_system,
				&mut glyphs,
				&mut masks,
				&arena,
				None,
			);
			let primitives = geometry.primitives.clone();
			let vm = match motion {
				Some(_) => UiFragmentVm::moving(&primitives, masks.entries(), Some(&glyphs)),
				None => UiFragmentVm::new(&primitives, masks.entries(), Some(&glyphs)),
			};
			(vm, primitives.len() as u32)
		};
		let motion = draw_motion([1.0, 0.0, 0.0, 1.0], translation, [16.0, 16.0], [48.0, 48.0]);
		let (mut moving, count) = build(Some(motion));
		let (mut still, _) = build(None);
		let (mut total, mut worst, mut pixels) = (0.0f32, 0.0f32, 0);
		for primitive in 0..count {
			for y in 8..56 {
				for x in 8..56 {
					let pixel = [x as f32 + 0.5, y as f32 + 0.5];
					let shaded = moving.at(primitive, pixel)[3];
					let expected = still_average(&mut still, primitive, pixel, translation, 32);
					total += (shaded - expected).abs();
					worst = worst.max((shaded - expected).abs());
					pixels += 1;
				}
			}
		}
		let mean = total / pixels as f32;
		// The shader takes one sample per pixel of travel where the reference takes 32, so single edge pixels
		// may step by about one sample's share while the glyph as a whole agrees closely.
		assert!(mean < 0.01, "moving {translation:?}: mean difference {mean}");
		assert!(worst < 0.15, "moving {translation:?}: worst difference {worst}");
	}
}

/// Verifies a moving square's quad reaches where its corners were when the shutter opened.
#[test]
pub(super) fn ui_vertex_besl_vm_grows_a_moving_quad_over_its_path() {
	let mut table = UiMaskTable::default();
	let mask = moving_mask(
		&mut table,
		draw_motion([1.0, 0.0, 0.0, 1.0], [16.0, -8.0], [40.0, 40.0], [20.0, 20.0]),
		FULL_SHUTTER,
	);
	let square = masked(
		UiPrimitive {
			bounds: [40.0, 40.0, 60.0, 60.0],
			a: [40.0, 40.0, 20.0, 20.0],
			header: UI_KIND_RECT,
			..UiPrimitive::default()
		},
		mask,
	);
	let mut vm = UiVertexVm::new(&[square], table.entries(), [100.0, 100.0]);
	let corners: Vec<[f32; 2]> = (0..6).map(|vertex| vm.run(0, vertex).1.pixel_position).collect();
	let min_x = corners.iter().map(|corner| corner[0]).fold(f32::INFINITY, f32::min);
	let max_x = corners.iter().map(|corner| corner[0]).fold(f32::NEG_INFINITY, f32::max);
	let min_y = corners.iter().map(|corner| corner[1]).fold(f32::INFINITY, f32::min);
	let max_y = corners.iter().map(|corner| corner[1]).fold(f32::NEG_INFINITY, f32::max);
	assert!(min_x <= 40.0 && max_x >= 76.0, "x reach {min_x}..{max_x}");
	assert!(min_y <= 32.0 && max_y >= 60.0, "y reach {min_y}..{max_y}");
	// A one pixel margin and nothing past the path, so a moving quad shades no more than it must.
	assert!(
		min_x >= 38.0 && max_x <= 78.0 && min_y >= 30.0 && max_y <= 62.0,
		"{corners:?}"
	);
}

/// Verifies a draw splits into still, moving, and material runs in record order, covering every record once.
#[test]
pub(super) fn draws_split_into_still_and_moving_runs_in_record_order() {
	use super::super::UiRun::{Material, Moving, Still};

	let special = [(3, 5, Moving), (7, 8, Material(0)), (8, 10, Material(1)), (12, 20, Moving)];
	let runs: Vec<_> = super::super::draw_runs(2, 12, &special).collect();
	assert_eq!(
		runs,
		[
			(2, 1, Still),
			(3, 2, Moving),
			(5, 2, Still),
			(7, 1, Material(0)),
			(8, 2, Material(1)),
			(10, 2, Still),
			(12, 2, Moving)
		]
	);
	assert_eq!(super::super::draw_runs(0, 3, &[]).collect::<Vec<_>>(), [(0, 3, Still)]);
	assert_eq!(super::super::draw_runs(14, 0, &special).count(), 0);
}

/// Verifies motion records keep the shutter's share of a motion, shortened to the maximum blur radius, and leave
/// out motion that wouldn't show.
#[test]
pub(super) fn motion_records_shorten_long_motions_to_the_maximum_radius() {
	let motion = draw_motion([1.0, 0.0, 0.0, 1.0], [100.0, 0.0], [0.0, 0.0], [10.0, 10.0]);
	let mut table = UiMaskTable::default();
	let mask = moving_mask(&mut table, motion, FULL_SHUTTER);
	let record = table.motion_of(mask).expect("a long motion blurs");
	assert!((record.sweep - 32.0).abs() < 0.01, "{record:?}");
	assert!(
		(record.translation[0] - 32.0).abs() < 0.01 && record.translation[1].abs() < 0.001,
		"{record:?}"
	);

	let half = UiMotionBlur {
		shutter_fraction: 0.25,
		..FULL_SHUTTER
	};
	let mask = moving_mask(
		&mut table,
		draw_motion([1.0, 0.0, 0.0, 1.0], [40.0, 0.0], [0.0, 0.0], [10.0, 10.0]),
		half,
	);
	let record = table.motion_of(mask).expect("a quarter shutter still blurs");
	assert!((record.translation[0] - 10.0).abs() < 0.01, "{record:?}");

	// Motion too small to see, and a sample count of one, draw the element still.
	let tiny = moving_mask(
		&mut table,
		draw_motion([1.0, 0.0, 0.0, 1.0], [0.01, 0.0], [0.0, 0.0], [10.0, 10.0]),
		FULL_SHUTTER,
	);
	assert!(table.motion_of(tiny).is_none());
	let single = UiMotionBlur { taps: 1, ..FULL_SHUTTER };
	let still = moving_mask(
		&mut table,
		draw_motion([1.0, 0.0, 0.0, 1.0], [20.0, 0.0], [0.0, 0.0], [10.0, 10.0]),
		single,
	);
	assert!(table.motion_of(still).is_none());
}

/// Verifies a turn sweeps points along arcs about the motion's fixed point.
#[test]
pub(super) fn motion_records_turn_about_the_fixed_point() {
	let (sin, cos) = 0.2f32.sin_cos();
	let pivot = [50.0, 30.0];
	let offset = [
		pivot[0] - (cos * pivot[0] - sin * pivot[1]),
		pivot[1] - (sin * pivot[0] + cos * pivot[1]),
	];
	let mut table = UiMaskTable::default();
	let mask = moving_mask(
		&mut table,
		draw_motion([cos, -sin, sin, cos], offset, [40.0, 20.0], [20.0, 20.0]),
		FULL_SHUTTER,
	);
	let record = table.motion_of(mask).expect("a turn blurs");
	assert!(
		(record.center[0] - pivot[0]).abs() < 0.01 && (record.center[1] - pivot[1]).abs() < 0.01,
		"{record:?}"
	);
	assert!((record.angle - 0.2).abs() < 0.0001, "{record:?}");
	// Halfway through the shutter a corner is halfway along its arc, at its full distance from the pivot.
	let corner = [60.0, 40.0];
	let halfway = record.at(0.5, corner);
	let radius = |point: [f32; 2]| (point[0] - pivot[0]).hypot(point[1] - pivot[1]);
	assert!((radius(halfway) - radius(corner)).abs() < 0.001, "{halfway:?}");
}

/// Verifies a turned square fill fades across its edge, which an unrotated one leaves to the rasterizer.
#[test]
pub(super) fn ui_fragment_besl_vm_fades_the_edges_of_a_turned_square_fill() {
	let turned = UiClipMaskEntry {
		rotation: [0.8, 0.6, 0.0, 0.0],
		..UiClipMaskEntry::NONE
	};
	let alpha = |x: f32, mask: Option<UiClipMaskEntry>| {
		run_ui_rect_fragment_vm(UiRectFragment {
			pixel_position: [x, 50.0],
			corner_radius: 0.0,
			mask,
			..Default::default()
		})[3]
	};
	let inside = alpha(50.0, Some(turned));
	let default_left = UiRectFragment::default().rect[0];
	// On the edge half the pixel is covered, a pixel inside all of it, and a pixel outside none.
	assert!((alpha(default_left, Some(turned)) - inside * 0.5).abs() < 0.001);
	assert!((alpha(default_left + 1.0, Some(turned)) - inside).abs() < 0.001);
	assert!(alpha(default_left - 1.0, Some(turned)).abs() < 0.001);
	assert!((alpha(default_left, None) - inside).abs() < 0.001);
}

/// The record the render pass uploads is the record the shaders declare: the same members at the same bytes.
#[test]
pub(super) fn ui_primitive_record_matches_the_layout_the_shaders_declare() {
	let builtins = besl::Builtins::new();
	// Every member holds its own values, so a moved, resized, or missing member changes the bytes.
	let primitive = UiPrimitive {
		bounds: [1.0, 2.0, 3.0, 4.0],
		a: [5.0, 6.0, 7.0, 8.0],
		color: [13.0, 14.0, 15.0, 16.0],
		header: 17,
		data0: 19,
		radii: [29.0, 30.0, 31.0, 32.0],
		sides: [33.0, 34.0, 35.0, 36.0],
	};
	let executable = compile_shader_vm(&link_program(&builtins, UI_FRAGMENT_BESL, "UI fragment shader"));
	// Two records also pin the stride between them.
	let records = [primitive, primitive];
	let buffer = vm_primitives(&executable, &records);
	assert_eq!(buffer.bytes(), bytemuck::bytes_of(&records));
	assert_eq!(size_of::<UiPrimitive>(), 64);

	// The paint table's entries match the shaders' too.
	let paint = UiPaintEntry {
		axis: [1.0, 2.0, 3.0, 4.0],
		color_end: [5.0, 6.0, 7.0, 8.0],
		unused: [9.0, 10.0, 11.0, 12.0],
	};
	let paints = [paint, paint];
	let buffer = vm_paints(&executable, &paints);
	assert_eq!(buffer.bytes(), bytemuck::bytes_of(&paints));
}
