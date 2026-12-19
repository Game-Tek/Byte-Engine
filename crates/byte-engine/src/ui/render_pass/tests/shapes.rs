//! Tests of the UI shaders' shadows, textures, glyphs, curves, and shapes in the BESL VM.

use super::*;

fn unmasked_vm(primitive: UiPrimitive) -> UiFragmentVm {
	UiFragmentVm::new(&[primitive], &[UiClipMaskEntry::NONE], None)
}

fn rect_bounds(rect: [f32; 4]) -> [f32; 4] {
	[rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]]
}

fn reference_shadow(rect: [f32; 4], corner_radii: [f32; 4], sigma: f32, pixel: [f32; 2]) -> f32 {
	let inside = |x: f32, y: f32| {
		let half = [rect[2] * 0.5, rect[3] * 0.5];
		let corner = match (x < rect[0] + half[0], y < rect[1] + half[1]) {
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

fn assert_shadow_pixels(shadow: UiPrimitive, pixels: &[[f32; 2]], expected: impl Fn([f32; 2]) -> f32) {
	let mut vm = unmasked_vm(shadow);
	for &pixel in pixels {
		let (alpha, target) = (vm.at(0, pixel)[3], expected(pixel));
		assert!((alpha - target).abs() < 0.02, "at {pixel:?}: expected {target}, found {alpha}");
	}
}

fn assert_coverage(sample: impl Fn([f32; 2]) -> f32, covered: &[[f32; 2]], clear: &[[f32; 2]]) {
	for &p in covered {
		assert!(sample(p) > 0.99, "expected covered at {p:?}");
	}
	for &p in clear {
		assert!(sample(p) < 0.01, "expected clear at {p:?}");
	}
}

#[test]
fn ui_fragment_besl_vm_shades_an_outer_shadow_like_a_gaussian_blur() {
	let rect = [10.0, 10.0, 40.0, 30.0];
	for (radii, sigma, spread, offset, pixels) in [
		([8.0; 4], 4.0, 2.0, [3.0f32, 5.0], &[[33.0, 30.0], [11.0, 30.0], [8.0, 30.0], [33.0, 49.0], [12.0, 14.0], [52.0, 52.0], [1.0, 1.0]][..]),
		([12.0, 0.0, 6.0, 2.0], 3.0, 0.0, [0.0, 0.0], &[[11.0, 11.0], [49.0, 11.0], [48.0, 39.0], [12.0, 39.0], [30.0, 25.0], [8.0, 25.0]]),
	] {
		let caster = [rect[0] + offset[0] - spread, rect[1] + offset[1] - spread, rect[2] + spread * 2.0, rect[3] + spread * 2.0];
		let caster_radii = radii.map(|r| r + spread);
		let shadow = UiPrimitive {
			bounds: [0.0, 0.0, 80.0, 80.0],
			color: [0.0, 0.0, 0.0, 1.0],
			a: caster,
			radii: half(caster_radii),
			sides: half([sigma, 0.0, 0.0, 0.0]),
			header: UI_KIND_SHADOW,
			data0: shape_bits(2.0, true, false),
		};
		assert_shadow_pixels(shadow, pixels, |p| reference_shadow(caster, caster_radii, sigma, p));
	}
}

#[test]
fn ui_fragment_besl_vm_shades_an_inset_shadow_around_its_hole() {
	let (rect, sigma, spread, offset) = ([0.0, 0.0, 40.0, 40.0], 3.0, 2.0, [0.0f32, 4.0]);
	let shadow = UiPrimitive {
		bounds: rect,
		color: [0.0, 0.0, 0.0, 1.0],
		a: rect,
		sides: half([sigma, spread, offset[0], offset[1]]),
		header: UI_KIND_INSET_SHADOW,
		data0: shape_bits(2.0, false, false),
		..UiPrimitive::default()
	};
	let hole = [offset[0] + spread, offset[1] + spread, rect[2] - spread * 2.0, rect[3] - spread * 2.0];
	let pixels = [[20.0, 20.0], [20.0, 0.5], [20.0, 39.5], [0.5, 20.0], [3.0, 8.0]];
	assert_shadow_pixels(shadow, &pixels, |p| 1.0 - reference_shadow(hole, [0.0; 4], sigma, p));
}

#[test]
fn ui_fragment_besl_vm_a_sharp_inset_shadow_leaves_the_edges_its_offset_keeps() {
	let card = UiPrimitive {
		bounds: [10.0, 10.0, 50.0, 30.0],
		color: [1.0; 4],
		a: [10.0, 10.0, 40.0, 20.0],
		radii: half([6.0; 4]),
		sides: half([0.0, 0.0, 0.0, 1.0]),
		header: UI_KIND_INSET_SHADOW,
		data0: shape_bits(4.0, true, false),
	};
	let mut vm = unmasked_vm(card);
	assert!(vm.at(0, [30.0, 10.5])[3] > 0.9);
	for side in [[10.0, 20.0], [10.5, 20.0], [50.0, 20.0], [49.5, 20.0], [11.0, 28.0]] {
		assert!(vm.at(0, side)[3] < 0.01, "leak at {side:?}");
	}
}

#[test]
fn ui_fragment_besl_vm_textured_kinds_read_their_texture() {
	let quad = |header: u32, color: [f16; 4], data0: u32| UiPrimitive {
		bounds: [0.0, 0.0, 4.0, 4.0],
		color,
		a: [0.0, 0.0, 1.0, 1.0],
		header,
		data0,
		..UiPrimitive::default()
	};
	let shade = |prim: UiPrimitive, textures: &mut [(&str, u32, &mut Texture)]| {
		unmasked_vm(prim).run(UiVaryings { pixel_position: [1.5, 1.5], uv: [0.5, 0.5], ..Default::default() }, textures)
	};

	let (mut full, mut half) = (Texture::from_texels(4, 4, &[[0.25; 4]; 16]), Texture::from_texels(2, 2, &[[0.0; 4]; 4]));
	let shadow = shade(quad(UI_KIND_SAMPLED_SHADOW, [0.1, 0.2, 0.3, 0.8], 0), &mut [("full_blurred_texture", 0, &mut full), ("half_blurred_texture", 0, &mut half)]);
	assert_vec4_close(shadow, [0.1, 0.2, 0.3, 0.2]);

	let mut texture = Texture::from_texels(1, 1, &[[0.1, 0.2, 0.3, 0.8]]);
	let image = shade(quad(UI_KIND_IMAGE, [1.0, 1.0, 1.0, 0.5], 7), &mut [("textures", 7, &mut texture)]);
	assert_vec4_close(image, [0.1, 0.2, 0.3, 0.4]);
}

#[test]
fn ui_vertex_besl_vm_pulls_quads_from_primitive_records() {
	let primitives = [
		UiPrimitive::default(),
		UiPrimitive { bounds: [20.0, 20.0, 80.0, 60.0], a: [0.25, 0.5, 0.75, 1.0], header: UI_KIND_IMAGE, ..Default::default() },
		masked(UiPrimitive { bounds: [20.0, 20.0, 80.0, 60.0], ..Default::default() }, 1),
	];
	let masks = [UiClipMaskEntry::NONE, UiClipMaskEntry { rotation: [0.0, 1.0, 40.0, 0.0], ..UiClipMaskEntry::NONE }];
	let mut vertex = UiVertexVm::new(&primitives, &masks, [200.0, 100.0]);

	let corners: Vec<_> = (0..6).map(|i| vertex.run(1, i)).collect();
	let pixels: Vec<_> = corners.iter().map(|(_, v)| v.pixel_position).collect();
	assert_eq!(pixels, [[20.0, 20.0], [80.0, 20.0], [80.0, 60.0], [80.0, 60.0], [20.0, 60.0], [20.0, 20.0]]);
	assert_vec4_close(corners[0].0, [-0.8, 0.6, 0.0, 1.0]);
	assert_vec4_close(corners[2].0, [-0.2, -0.2, 0.0, 1.0]);
	assert_vec2_close(corners[0].1.uv, [0.25, 0.5]);
	assert_vec2_close(corners[2].1.uv, [0.75, 1.0]);
	assert!(corners.iter().all(|(_, v)| v.primitive == 1));
	assert_eq!(vertex.run(0, 6).1.primitive, 1);

	let (pos, turned) = vertex.run(2, 1);
	assert_vec2_close(turned.pixel_position, [81.0, 19.0]);
	assert_vec2_close(turned.backdrop_position.unwrap(), [21.0, 81.0]);
	assert_vec4_close(pos, [-0.79, -0.62, 0.0, 1.0]);
}

fn distance_to_cubic(cubic: &[[f32; 2]; 4], point: [f32; 2]) -> f32 {
	let samples = 4000;
	let at = |t: f32| {
		let s = 1.0 - t;
		[0, 1].map(|a| s * s * s * cubic[0][a] + 3.0 * s * s * t * cubic[1][a] + 3.0 * s * t * t * cubic[2][a] + t * t * t * cubic[3][a])
	};
	(0..samples)
		.map(|i| {
			let (from, to) = (at(i as f32 / samples as f32), at((i + 1) as f32 / samples as f32));
			let (dx, dy) = (to[0] - from[0], to[1] - from[1]);
			let t = (((point[0] - from[0]) * dx + (point[1] - from[1]) * dy) / (dx * dx + dy * dy).max(1e-12)).clamp(0.0, 1.0);
			(point[0] - from[0] - dx * t).hypot(point[1] - from[1] - dy * t)
		})
		.fold(f32::INFINITY, f32::min)
}

#[test]
fn ui_shaders_besl_vm_draw_an_analytic_curve_without_seams() {
	let arena = bumpalo::Bump::new();
	let extent = 64u32;
	for (segment, stroke_width) in [
		(CurveSegment::Cubic { from: CurvePoint::new(6.5, 10.25), control0: CurvePoint::new(34.0, 10.25), control1: CurvePoint::new(30.0, 52.0), to: CurvePoint::new(57.0, 52.75) }, 3.0),
		(CurveSegment::Quadratic { from: CurvePoint::new(8.0, 50.0), control: CurvePoint::new(30.0, 4.0), to: CurvePoint::new(56.0, 44.0) }, 1.5),
		(CurveSegment::Line { from: CurvePoint::new(9.0, 9.5), to: CurvePoint::new(52.25, 40.0) }, 2.0),
	] {
		let cubic = match segment {
			CurveSegment::Cubic { from, control0, control1, to } => [from, control0, control1, to].map(|p| [p.x, p.y]),
			CurveSegment::Quadratic { from, control, to } => {
				let third = |a: CurvePoint, b: CurvePoint| [a.x + (b.x - a.x) * 2.0 / 3.0, a.y + (b.y - a.y) * 2.0 / 3.0];
				[[from.x, from.y], third(from, control), third(to, control), [to.x, to.y]]
			}
			CurveSegment::Line { from, to } => [[from.x, from.y], [from.x, from.y], [to.x, to.y], [to.x, to.y]],
		};
		let list = UiDrawList {
			layout_size: [extent as f32; 2],
			curves: vec![UiCurveDrawElement { stroke_width, ..curve_element(vec![segment.clone()]) }],
			..Default::default()
		};
		let (primitives, _, masks, _) = build(&list, Extent::square(extent), &arena);
		let mut vertex = UiVertexVm::new(&primitives, masks.entries(), [extent as f32; 2]);
		let mut fragment = UiFragmentVm::new(&primitives, &[UiClipMaskEntry::NONE], None);

		let mut coverage = vec![(0.0f32, 0u32); (extent * extent) as usize];
		for piece in 0..primitives.len() as u32 {
			rasterize_primitive(&mut vertex, &mut fragment, piece, |[x, y], color| {
				if x >= 0 && y >= 0 && x < extent as i32 && y < extent as i32 && color[3] > 0.0 {
					let pixel = &mut coverage[(y as u32 * extent + x as u32) as usize];
					pixel.0 += color[3] * (1.0 - pixel.0);
					pixel.1 += 1;
				}
			});
		}

		let tol = if matches!(segment, CurveSegment::Cubic { .. }) { CURVE_QUADRATIC_TOLERANCE_PIXELS + 0.01 } else { 0.001 };
		for y in 0..extent {
			for x in 0..extent {
				let (alpha, pieces) = coverage[(y * extent + x) as usize];
				let expected = (0.5 - (distance_to_cubic(&cubic, [x as f32 + 0.5, y as f32 + 0.5]) - stroke_width * 0.5)).clamp(0.0, 1.0);
				assert!((alpha - expected).abs() < tol, "{segment:?} ({x}, {y}): {alpha} vs {expected}");
				assert!(pieces <= 1, "{segment:?} ({x}, {y}): {pieces} pieces");
			}
		}
	}
}

#[test]
fn ui_fragment_besl_vm_clips_curves_per_pixel() {
	let arena = bumpalo::Bump::new();
	let mut curve = curve_element(vec![CurveSegment::Line { from: CurvePoint::new(8.0, 20.5), to: CurvePoint::new(56.0, 20.5) }]);
	curve.place.clip = Some(DrawClip { position: [0.0, 0.0], size: [32.0, 64.0] });
	let list = UiDrawList { layout_size: [64.0; 2], curves: vec![curve], ..Default::default() };
	let (primitives, _, masks, _) = build(&list, Extent::square(64), &arena);
	let mut vertex = UiVertexVm::new(&primitives, masks.entries(), [64.0; 2]);
	let mut fragment = UiFragmentVm::new(&primitives, masks.entries(), None);

	let (mut inside, mut outside) = (0.0f32, 0.0f32);
	rasterize_primitive(&mut vertex, &mut fragment, 0, |[x, _], color| {
		if x < 32 { inside += color[3]; } else { outside += color[3]; }
	});
	assert!(inside > 50.0 && outside == 0.0, "inside={inside}, outside={outside}");
}

fn run_ui_trapezoid_fragment_vm(rect: [f32; 4], trapezoid: Trapezoid, stroke_widths: [f32; 4], pixel: [f32; 2]) -> f32 {
	let stroked = stroke_widths.iter().any(|&w| w > 0.0);
	unmasked_vm(UiPrimitive {
		bounds: rect_bounds(rect),
		color: [1.0; 4],
		a: rect,
		radii: half(trapezoid.fitted(rect[2], rect[3])),
		sides: half(stroke_widths),
		header: UI_KIND_TRAPEZOID,
		data0: if trapezoid.vertical { TRAPEZOID_VERTICAL } else { 0 } | if stroked { SHAPE_STROKED } else { 0 },
	}).at(0, pixel)[3]
}

fn run_ui_sector_fragment_vm(rect: [f32; 4], sector: Sector, stroke_width: f32, pixel: [f32; 2]) -> f32 {
	unmasked_vm(UiPrimitive {
		bounds: rect_bounds(rect),
		color: [1.0; 4],
		a: rect,
		radii: half([sector.inset, 0.0, 0.0, 0.0]),
		sides: half([sector.inner, sector.start, sector.sweep, stroke_width]),
		header: UI_KIND_SECTOR,
		data0: if sector.sweep >= Sector::FULL_TURN { SECTOR_FULL_TURN } else { 0 },
	}).at(0, pixel)[3]
}

#[test]
fn layer_feather_fades_its_own_fill_from_the_edges() {
	let draw_list = render_draw_list(Size::new(100, 100), async move |ctx| {
		ctx.element("panel").container(|c| {
			c.absolute_position(10, 10).size(80.into()).style(ConcreteStyle::from_layers([
				ConcreteLayer::default().shadow(crate::ui::Shadow::new([0.0, 0.0], 0.0).spread(4.0)).feather(EdgeFeather::all(10.0)),
				ConcreteLayer::default().feather(EdgeFeather::edges(10.0, 0.0, 0.0, 20.0)),
			]))
		}).await;
	});
	let arena = bumpalo::Bump::new();
	let (_, geometry, masks, _) = build(&draw_list, Extent::square(100), &arena);
	let mut fragment = UiFragmentVm::new(&geometry.primitives, masks.entries(), None);
	let index = |kind: u32| geometry.primitives.iter().rposition(|p| p.kind() == kind).unwrap() as u32;
	let mut alpha = |kind: u32, pos: [f32; 2]| fragment.at(index(kind), pos)[3];

	assert!((alpha(UI_KIND_RECT, [50.0, 50.0]) - 1.0).abs() < 0.001);
	assert!((alpha(UI_KIND_RECT, [20.0, 50.0]) - 0.5).abs() < 0.001);
	assert!((alpha(UI_KIND_RECT, [50.0, 15.0]) - 0.5).abs() < 0.001);
	assert!(alpha(UI_KIND_RECT, [11.0, 50.0]) < 0.05);
	assert!((alpha(UI_KIND_RECT, [89.5, 50.0]) - 1.0).abs() < 0.001);
	assert!((alpha(UI_KIND_SHADOW, [8.0, 50.0]) - 1.0).abs() < 0.05);
}

#[test]
fn ui_fragment_besl_vm_covers_only_the_trapezoid() {
	let rect = [0.0, 0.0, 100.0, 50.0];
	let tab = Trapezoid::new().left(20.0).right(20.0);
	assert_coverage(|p| run_ui_trapezoid_fragment_vm(rect, tab, [0.0; 4], p), &[[50.0, 25.0], [5.0, 45.0], [95.0, 45.0]], &[[5.0, 5.0], [95.0, 5.0]]);
	assert!((run_ui_trapezoid_fragment_vm(rect, tab, [0.0; 4], [10.0, 25.0]) - 0.5).abs() < 0.05);

	let side = Trapezoid::new().top(-20.0).bottom(-20.0);
	assert_coverage(|p| run_ui_trapezoid_fragment_vm([0.0, 0.0, 50.0, 100.0], side, [0.0; 4], p), &[[25.0, 50.0], [5.0, 5.0]], &[[45.0, 5.0], [45.0, 95.0]]);

	let triangle = Trapezoid::new().left_degrees(45.0).right_degrees(45.0);
	assert_coverage(|p| run_ui_trapezoid_fragment_vm(rect, triangle, [0.0; 4], p), &[[50.0, 25.0]], &[[15.0, 10.0], [85.0, 10.0]]);

	assert_coverage(|p| run_ui_trapezoid_fragment_vm(rect, tab, [4.0; 4], p), &[[50.0, 2.0], [12.0, 25.0]], &[[50.0, 25.0]]);
	assert_coverage(|p| run_ui_trapezoid_fragment_vm(rect, tab, [0.0, 4.0, 0.0, 0.0], p), &[[88.0, 25.0]], &[[12.0, 25.0], [50.0, 2.0], [50.0, 48.0]]);
}

#[test]
fn ui_fragment_besl_vm_covers_only_the_sector() {
	let rect = [0.0, 0.0, 200.0, 200.0];
	let sector = Sector::new(std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2, 0.5);
	assert_coverage(|p| run_ui_sector_fragment_vm(rect, sector, 0.0, p), &[[50.0, 150.0]], &[[150.0, 150.0], [50.0, 50.0], [150.0, 50.0], [80.0, 120.0], [10.0, 190.0]]);
	assert_coverage(|p| run_ui_sector_fragment_vm(rect, sector.inset(6.0), 0.0, p), &[[90.0, 170.0]], &[[97.0, 170.0]]);
	assert!(run_ui_sector_fragment_vm(rect, Sector::new(3.0, Sector::FULL_TURN, 0.5), 0.0, [150.0, 50.0]) > 0.99);

	let stroked = |x: f32, y: f32| run_ui_sector_fragment_vm(rect, sector, 4.0, [x, y]);
	assert!(stroked(50.0, 150.0) < 0.01);
	for radius in [98.0f32, 52.0] {
		let offset = radius * std::f32::consts::FRAC_1_SQRT_2;
		assert!(stroked(100.0 - offset, 100.0 + offset) > 0.9);
	}
}

#[test]
fn ui_fragment_besl_vm_shapes_rectangles_by_corner_and_side() {
	let at = |corner_radius, corner_radii, stroke_sides, pixel_position| {
		run_ui_rect_fragment_vm(UiRectFragment { corner_radius, corner_radii, stroke_sides, pixel_position, ..Default::default() })[3]
	};
	let solid = |a: f32| (a - 0.8).abs() < 0.001;
	for r in [12.0, 0.0] {
		assert!(at(r, None, Some([3.0; 4]), [50.0, 50.0]) < 0.001);
		assert!(solid(at(r, None, Some([3.0; 4]), [1.5, 50.0])));
	}
	let corners = Some([20.0, 0.0, 10.0, 0.0]);
	assert!(at(0.0, corners, None, [2.0, 2.0]) < 0.001);
	assert!(solid(at(0.0, corners, None, [98.0, 2.0])));
	assert!(at(0.0, corners, None, [98.0, 98.0]) < 0.001);
	assert!(solid(at(0.0, corners, None, [95.5, 95.5])));

	let rule = Some([0.0, 0.0, 4.0, 0.0]);
	assert!(solid(at(0.0, None, rule, [50.0, 98.0])));
	assert!(at(0.0, None, rule, [50.0, 1.5]) < 0.001 && at(0.0, None, rule, [1.5, 50.0]) < 0.001);

	let uneven = Some([2.0, 10.0, 2.0, 10.0]);
	assert!((at(20.0, None, uneven, [12.0, 6.0]) - 0.8).abs() < 0.01);
	assert!(at(20.0, None, uneven, [16.0, 12.0]) < 0.01 && at(20.0, None, uneven, [50.0, 50.0]) < 0.001);
}
