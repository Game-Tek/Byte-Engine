//! Tests of motion-blurred UI draws.

use super::*;

fn draw_motion(linear: [f32; 4], offset: [f32; 2], position: [f32; 2], size: [f32; 2]) -> UiDrawMotion {
	UiDrawMotion {
		linear,
		offset,
		clip_offset: [0.0; 4],
		position,
		size,
		clip: None,
		bend: 0.0,
	}
}

fn moving_mask(table: &mut UiMaskTable, motion: UiDrawMotion, blur: UiMotionBlur) -> u32 {
	table.set_motions(&[motion], blur);
	table.index(None, draw_clip_mask_from_layout(None, None, 1), 1.0, 1.0)
}

const FULL_SHUTTER: UiMotionBlur = UiMotionBlur { shutter_fraction: 1.0, max_radius: 32.0, taps: 32 };

fn moving_square(motion: UiDrawMotion) -> UiFragmentVm {
	let mut table = UiMaskTable::default();
	let mask = moving_mask(&mut table, motion, FULL_SHUTTER);
	let square = masked(
		UiPrimitive {
			bounds: [40.0, 40.0, 60.0, 60.0],
			color: [0.2, 0.4, 0.6, 1.0],
			a: [40.0, 40.0, 20.0, 20.0],
			data0: shape_bits(2.0, false, false),
			header: UI_KIND_RECT,
			..Default::default()
		},
		mask,
	);
	UiFragmentVm::moving(&[square], table.entries(), None)
}

#[test]
fn ui_fragment_besl_vm_averages_a_moving_square_over_the_shutter() {
	let mut vm = moving_square(draw_motion([1.0, 0.0, 0.0, 1.0], [16.0, 0.0], [40.0; 2], [20.0; 2]));
	let reference = |x: f32| {
		let steps = 4096;
		(0..steps)
			.map(|s| {
				let left = 40.0 + 16.0 * (s as f32 + 0.5) / steps as f32;
				(x.min(left + 20.0) - (x - 1.0).max(left)).clamp(0.0, 1.0)
			})
			.sum::<f32>()
			/ steps as f32
	};
	for x in [35.5, 41.5, 50.5, 58.5, 62.5, 70.5, 75.5, 80.5] {
		let shaded = vm.at(0, [x, 50.0]);
		assert!((shaded[3] - reference(x + 0.5)).abs() < 0.02, "at {x}: {}", shaded[3]);
		if shaded[3] > 0.0 {
			assert!((shaded[0] - 0.2).abs() < 0.001 && (shaded[2] - 0.6).abs() < 0.001, "at {x}: {shaded:?}");
		}
	}
}

#[test]
fn ui_fragment_besl_vm_blurs_a_square_that_grew() {
	let mut vm = moving_square(draw_motion([0.5, 0.0, 0.0, 0.5], [25.0; 2], [40.0; 2], [20.0; 2]));
	let ring = vm.at(0, [41.5, 50.0])[3];
	assert!(ring > 0.05 && ring < 0.4, "ring={ring}");
	assert!(vm.at(0, [50.5, 50.0])[3] > 0.99);
}

fn still_average(vm: &mut UiFragmentVm, primitive: u32, pixel: [f32; 2], translation: [f32; 2], steps: u32) -> f32 {
	(0..steps)
		.map(|s| {
			let t = (s as f32 + 0.5) / steps as f32;
			vm.at(primitive, [pixel[0] - translation[0] * t, pixel[1] - translation[1] * t])[3]
		})
		.sum::<f32>()
		/ steps as f32
}

#[test]
fn ui_fragment_besl_vm_a_translating_rounded_card_matches_still_cards_along_its_path() {
	let card = UiPrimitive {
		bounds: [30.0, 30.0, 70.0, 60.0],
		color: [0.9, 0.5, 0.1, 1.0],
		a: [30.0, 30.0, 40.0, 30.0],
		data0: shape_bits(2.0, true, false),
		radii: [8.0; 4],
		header: UI_KIND_RECT,
		..Default::default()
	};
	let mut table = UiMaskTable::default();
	let mask = moving_mask(&mut table, draw_motion([1.0, 0.0, 0.0, 1.0], [6.0, 12.0], [30.0; 2], [40.0, 30.0]), FULL_SHUTTER);
	let record = table.motion_of(mask).unwrap();
	let mut moving = UiFragmentVm::moving(&[masked(card, mask)], table.entries(), None);
	let mut still = UiFragmentVm::new(&[card], &[UiClipMaskEntry::NONE], None);
	let mut worst = 0.0f32;
	for y in (24..76).step_by(3) {
		for x in (24..80).step_by(3) {
			let p = [x as f32 + 0.5, y as f32 + 0.5];
			worst = worst.max((moving.at(0, p)[3] - still_average(&mut still, 0, p, record.translation, 64)).abs());
		}
	}
	assert!(worst < 0.08, "worst={worst}");
}

#[test]
fn ui_fragment_besl_vm_a_moving_stroked_panel_matches_still_along_its_path_and_skips_interior() {
	let stroked = UiPrimitive {
		bounds: [20.0, 20.0, 120.0, 100.0],
		color: [0.8, 0.8, 0.9, 1.0],
		a: [20.0, 20.0, 100.0, 80.0],
		data0: shape_bits(4.0, true, true),
		radii: [12.0; 4],
		sides: [1.0; 4],
		header: UI_KIND_RECT,
	};
	let mut table = UiMaskTable::default();
	let mask = moving_mask(
		&mut table,
		draw_motion([1.0, 0.0, 0.0, 1.0], [10.0, 0.0], [20.0; 2], [100.0, 80.0]),
		FULL_SHUTTER,
	);
	let record = table.motion_of(mask).unwrap();
	let mut moving = UiFragmentVm::moving(&[masked(stroked, mask)], table.entries(), None);
	let mut still = UiFragmentVm::new(&[stroked], &[UiClipMaskEntry::NONE], None);
	// Deep interior stays completely transparent across the shutter.
	assert_eq!(moving.at(0, [70.5, 60.5])[3], 0.0);
	let mut worst = 0.0f32;
	for y in (18..102).step_by(4) {
		for x in (18..134).step_by(4) {
			let p = [x as f32 + 0.5, y as f32 + 0.5];
			worst = worst.max((moving.at(0, p)[3] - still_average(&mut still, 0, p, record.translation, 64)).abs());
		}
	}
	assert!(worst < 0.08, "worst={worst}");
}

#[test]
fn ui_fragment_besl_vm_a_moving_glyph_matches_still_glyphs_along_its_path() {
	if !TextSystem::new().has_font() {
		return;
	}
	for translation in [[0.0f32, 9.0], [-7.0, 0.0]] {
		let build_glyph = |motion: Option<UiDrawMotion>| {
			let mut text_system = TextSystem::new();
			let mut glyphs = UiGlyphCurves::new(UI_SLUG_CURVE_CAPACITY, UI_SLUG_BAND_CAPACITY);
			let mut masks = UiMaskTable::default();
			masks.set_motions(motion.as_slice(), FULL_SHUTTER);
			let arena = bumpalo::Bump::new();
			let clip_masks: Vec<_> = draw_clip_mask_from_layout(None, None, motion.is_some() as u32)
				.into_iter()
				.collect();
			let draw_list = UiDrawList {
				layout_size: [64.0; 2],
				texts: vec![UiTextDrawElement {
					place: UiDrawPlace {
						position: [16.0; 2],
						size: [48.0; 2],
						clip_mask: std::num::NonZeroU32::new(clip_masks.len() as u32),
						..Default::default()
					},
					color: RGBA::white(),
					font_size: 24.0,
					font: None,
					wrap: None,
					vertical: false,
					text: "B".to_string(),
				}],
				clip_masks,
				..Default::default()
			};
			let geometry = build_ui_slug_geometry(&draw_list, Extent::square(64), &mut text_system, &mut glyphs, &mut masks, &arena, None);
			let vm = match motion {
				Some(_) => UiFragmentVm::moving(&geometry.primitives, masks.entries(), Some(&glyphs)),
				None => UiFragmentVm::new(&geometry.primitives, masks.entries(), Some(&glyphs)),
			};
			(vm, geometry.primitives.len() as u32)
		};
		let (mut moving, count) = build_glyph(Some(draw_motion([1.0, 0.0, 0.0, 1.0], translation, [16.0; 2], [48.0; 2])));
		let (mut still, _) = build_glyph(None);
		let (mut total, mut worst, mut pixels) = (0.0f32, 0.0f32, 0);
		for prim in 0..count {
			for y in 8..56 {
				for x in 8..56 {
					let p = [x as f32 + 0.5, y as f32 + 0.5];
					let diff = (moving.at(prim, p)[3] - still_average(&mut still, prim, p, translation, 32)).abs();
					total += diff;
					worst = worst.max(diff);
					pixels += 1;
				}
			}
		}
		assert!(total / (pixels as f32) < 0.01 && worst < 0.15, "{translation:?}: mean={}, worst={worst}", total / pixels as f32);
	}
}

#[test]
fn a_curve_with_new_points_blurs_like_still_curves_along_their_way() {
	// A corner whose upright side slides right, as a pane's outline does while the pane widens, and whose left end stays.
	let corner = |x: f32| {
		let at = CurvePoint::new;
		vec![
			CurveSegment::Line {
				from: at(8.0, 12.0),
				to: at(x - 6.0, 12.0),
			},
			CurveSegment::Cubic {
				from: at(x - 6.0, 12.0),
				control0: at(x - 2.0, 12.0),
				control1: at(x, 14.0),
				to: at(x, 18.0),
			},
			CurveSegment::Line {
				from: at(x, 18.0),
				to: at(x, 56.0),
			},
		]
	};
	let (now, before) = (46.0, 30.0);
	let arena = bumpalo::Bump::new();
	let paint = |curve: UiCurveDrawElement, bend: f32| {
		let bent = bend > 0.0;
		let list = UiDrawList {
			layout_size: [64.0; 2],
			clip_masks: draw_clip_mask_from_layout(None, None, bent as u32).into_iter().collect(),
			curves: vec![curve],
			..Default::default()
		};
		let mut masks = UiMaskTable::default();
		let still = draw_motion([1.0, 0.0, 0.0, 1.0], [0.0; 2], [0.0; 2], [64.0; 2]);
		masks.set_motions(&[UiDrawMotion { bend, ..still }], FULL_SHUTTER);
		let (mut output, mut paints) = (UiBuilt::default(), UiPaintTable::default());
		super::super::geometry::build_ui_primitives(
			&list,
			Extent::square(64),
			&arena,
			&mut output,
			None,
			&mut masks,
			&mut paints,
			None,
			None,
			None,
		);
		let mut vertex = UiVertexVm::new(&output.primitives, masks.entries(), [64.0; 2]);
		let mut fragment = match bent {
			true => UiFragmentVm::moving(&output.primitives, masks.entries(), None),
			false => UiFragmentVm::new(&output.primitives, masks.entries(), None),
		};
		let mut alpha = vec![0.0f32; 64 * 64];
		for piece in 0..output.primitives.len() as u32 {
			rasterize_primitive(&mut vertex, &mut fragment, piece, |[x, y], color| {
				if (0..64).contains(&x) && (0..64).contains(&y) {
					alpha[(y * 64 + x) as usize] += color[3];
				}
			});
		}
		alpha
	};
	let place = UiDrawPlace {
		size: [64.0; 2],
		..Default::default()
	};
	let moving = UiCurveDrawElement {
		place: UiDrawPlace {
			clip_mask: std::num::NonZeroU32::new(1),
			..place
		},
		bends: true,
		..curve_element([corner(now), corner(before)].concat())
	};
	let blurred = paint(moving, now - before);
	let steps = 32;
	let mut expected = vec![0.0f32; 64 * 64];
	for step in 0..steps {
		let x = now + (before - now) * (step as f32 + 0.5) / steps as f32;
		let still = paint(
			UiCurveDrawElement {
				place,
				..curve_element(corner(x))
			},
			0.0,
		);
		expected
			.iter_mut()
			.zip(still)
			.for_each(|(sum, alpha)| *sum += alpha / steps as f32);
	}
	let worst = blurred.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
	assert!(worst < 0.08, "worst={worst}");
	assert!(blurred[30 * 64 + 38] > 0.1, "the upright side is smeared over its way");
	assert!(blurred[12 * 64 + 12] > 0.99, "the end that stays is sharp");
}

#[test]
fn ui_vertex_besl_vm_grows_a_moving_quad_over_its_path() {
	let mut table = UiMaskTable::default();
	let mask = moving_mask(&mut table, draw_motion([1.0, 0.0, 0.0, 1.0], [16.0, -8.0], [40.0; 2], [20.0; 2]), FULL_SHUTTER);
	let square = masked(UiPrimitive { bounds: [40.0, 40.0, 60.0, 60.0], a: [40.0, 40.0, 20.0, 20.0], header: UI_KIND_RECT, ..Default::default() }, mask);
	let mut vm = UiVertexVm::new(&[square], table.entries(), [100.0; 2]);
	let corners: Vec<_> = (0..6).map(|v| vm.run(0, v).1.pixel_position).collect();
	let [min_x, min_y] = [0, 1].map(|a| corners.iter().map(|c| c[a]).fold(f32::INFINITY, f32::min));
	let [max_x, max_y] = [0, 1].map(|a| corners.iter().map(|c| c[a]).fold(f32::NEG_INFINITY, f32::max));
	assert!((38.0..=40.0).contains(&min_x) && (76.0..=78.0).contains(&max_x), "x {min_x}..{max_x}");
	assert!((30.0..=32.0).contains(&min_y) && (60.0..=62.0).contains(&max_y), "y {min_y}..{max_y}");
}

#[test]
fn draws_split_into_still_and_moving_runs_in_record_order() {
	use super::super::UiRun::{Material, Moving, Still};

	let special = [(3, 5, Moving), (7, 8, Material(0)), (8, 10, Material(1)), (12, 20, Moving)];
	let runs: Vec<_> = super::super::draw_runs(2, 12, &special).collect();
	assert_eq!(runs, [(2, 1, Still), (3, 2, Moving), (5, 2, Still), (7, 1, Material(0)), (8, 2, Material(1)), (10, 2, Still), (12, 2, Moving)]);
	assert_eq!(super::super::draw_runs(0, 3, &[]).collect::<Vec<_>>(), [(0, 3, Still)]);
	assert_eq!(super::super::draw_runs(14, 0, &special).count(), 0);
}

#[test]
fn motion_records_shorten_long_motions_to_the_maximum_radius() {
	let mut table = UiMaskTable::default();
	let record = |table: &mut UiMaskTable, dx: f32, blur: UiMotionBlur| {
		let mask = moving_mask(table, draw_motion([1.0, 0.0, 0.0, 1.0], [dx, 0.0], [0.0; 2], [10.0; 2]), blur);
		table.motion_of(mask)
	};
	let long = record(&mut table, 100.0, FULL_SHUTTER).unwrap();
	assert!((long.sweep - 32.0).abs() < 0.01 && (long.translation[0] - 32.0).abs() < 0.01 && long.translation[1].abs() < 0.001);
	let quarter = record(&mut table, 40.0, UiMotionBlur { shutter_fraction: 0.25, ..FULL_SHUTTER }).unwrap();
	assert!((quarter.translation[0] - 10.0).abs() < 0.01);
	assert!(record(&mut table, 0.01, FULL_SHUTTER).is_none());
	assert!(record(&mut table, 20.0, UiMotionBlur { taps: 1, ..FULL_SHUTTER }).is_none());
}

#[test]
fn motion_records_turn_about_the_fixed_point() {
	let (sin, cos) = 0.2f32.sin_cos();
	let pivot = [50.0, 30.0];
	let offset = [pivot[0] - (cos * pivot[0] - sin * pivot[1]), pivot[1] - (sin * pivot[0] + cos * pivot[1])];
	let mut table = UiMaskTable::default();
	let mask = moving_mask(&mut table, draw_motion([cos, -sin, sin, cos], offset, [40.0, 20.0], [20.0; 2]), FULL_SHUTTER);
	let record = table.motion_of(mask).unwrap();
	assert!((record.center[0] - pivot[0]).abs() < 0.01 && (record.center[1] - pivot[1]).abs() < 0.01 && (record.angle - 0.2).abs() < 0.0001);
	let corner = [60.0, 40.0];
	let radius = |p: [f32; 2]| (p[0] - pivot[0]).hypot(p[1] - pivot[1]);
	assert!((radius(record.at(0.5, corner)) - radius(corner)).abs() < 0.001);
}

#[test]
fn ui_fragment_besl_vm_fades_the_edges_of_a_turned_square_fill() {
	let turned = UiClipMaskEntry { rotation: [0.8, 0.6, 0.0, 0.0], ..UiClipMaskEntry::NONE };
	let alpha = |x: f32, mask| run_ui_rect_fragment_vm(UiRectFragment { pixel_position: [x, 50.0], corner_radius: 0.0, mask, ..Default::default() })[3];
	let inside = alpha(50.0, Some(turned));
	let left = UiRectFragment::default().rect[0];
	assert!((alpha(left, Some(turned)) - inside * 0.5).abs() < 0.001);
	assert!((alpha(left + 1.0, Some(turned)) - inside).abs() < 0.001);
	assert!(alpha(left - 1.0, Some(turned)).abs() < 0.001);
	assert!((alpha(left, None) - inside).abs() < 0.001);
}

#[test]
fn ui_primitive_record_matches_the_layout_the_shaders_declare() {
	let builtins = besl::Builtins::new();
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
	let records = [primitive, primitive];
	assert_eq!(vm_primitives(&executable, &records).bytes(), bytemuck::bytes_of(&records));
	assert_eq!(size_of::<UiPrimitive>(), 64);

	let paint = UiPaintEntry { axis: [1.0, 2.0, 3.0, 4.0], color_end: [5.0, 6.0, 7.0, 8.0], unused: [9.0, 10.0, 11.0, 12.0] };
	let paints = [paint, paint];
	assert_eq!(vm_paints(&executable, &paints).bytes(), bytemuck::bytes_of(&paints));
}
