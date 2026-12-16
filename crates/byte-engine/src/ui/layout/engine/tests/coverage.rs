//! Tests of the opaque and blurred coverage a render reports for the scene under it.

use super::*;

/// Mounts `children` under an unclipped root, evaluates a 200 by 200 frame, and returns the opaque and blurred
/// rectangles as `[left, top, right, bottom]`.
fn coverage<F>(children: F) -> (Vec<[f32; 4]>, Vec<[f32; 4]>)
where
	F: AsyncFnOnce(&mut EvaluationContext) + 'static,
{
	let frame_allocator = bumpalo::Bump::new();
	let mut engine = Engine::new();
	engine.mount(async move |ctx| {
		let mut root = ctx.element("root").container(|c| c.clip(false)).await;
		children(&mut root).await;
	});
	engine.evaluate(Size::new(200, 200), &frame_allocator);
	let render = engine.render();
	let edges = |rects: &[Geometry]| {
		rects
			.iter()
			.map(|rect| [rect.x(), rect.y(), rect.right(), rect.bottom()])
			.collect::<Vec<_>>()
	};
	(edges(render.opaque()), edges(render.blurred()))
}

fn opaque_fill() -> ConcreteLayer {
	ConcreteLayer::default().color(RGBA::new(0.2, 0.3, 0.4, 1.0).into())
}

/// An unrounded panel with an opaque fill covers its whole display box, and nothing is blurred.
#[test]
fn an_opaque_panel_covers_its_box() {
	let (opaque, blurred) = coverage(async |root| {
		root.element("panel")
			.container(|c| {
				c.width(80.into())
					.height(50.into())
					.absolute_position(10, 20)
					.style(opaque_fill())
			})
			.await;
	});
	assert_eq!(opaque, [[10.0, 20.0, 90.0, 70.0]]);
	assert!(blurred.is_empty(), "{blurred:?}");
}

/// A see-through color, a faded element, a turned panel, a material, and a stroke all leave the scene visible.
#[test]
fn translucent_turned_and_stroked_panels_cover_nothing() {
	let (opaque, blurred) = coverage(async |root| {
		/// Gives each panel a 30 unit square of its own along the top.
		fn place(c: Properties<'_, Container>, slot: i32) -> Properties<'_, Container> {
			c.size(30.into()).absolute_position(slot * 35, 0)
		}
		root.element("translucent")
			.container(move |c| place(c, 0).style(ConcreteLayer::default().color(RGBA::new(1.0, 1.0, 1.0, 0.5).into())))
			.await;
		root.element("faded")
			.container(move |c| place(c, 1).opacity(0.5).style(opaque_fill()))
			.await;
		root.element("turned")
			.container(move |c| place(c, 2).transform(Transform::identity().rotate(0.3)).style(opaque_fill()))
			.await;
		root.element("material")
			.container(move |c| place(c, 3).style(ConcreteLayer::default().color(crate::ui::Material::new("grid.bema").into())))
			.await;
		root.element("stroked")
			.container(move |c| place(c, 4).style(opaque_fill().stroke(4.0)))
			.await;
	});
	assert!(opaque.is_empty(), "{opaque:?}");
	assert!(blurred.is_empty(), "{blurred:?}");
}

/// A rounded panel covers the larger of the two bands that leave out its corners: here the full-height one.
#[test]
fn a_rounded_panel_covers_its_inner_band() {
	let (opaque, _) = coverage(async |root| {
		root.element("panel")
			.container(|c| {
				c.width(100.into())
					.height(60.into())
					.absolute_position(0, 0)
					.corner_radii([10.0, 4.0, 10.0, 6.0])
					.style(opaque_fill())
			})
			.await;
	});
	// The tall band, 10 in from the left and right, beats the wide one, 10 in from the top and bottom.
	assert_eq!(opaque, [[10.0, 0.0, 90.0, 60.0]]);

	let (opaque, _) = coverage(async |root| {
		root.element("feathered")
			.container(|c| {
				c.width(100.into())
					.height(60.into())
					.absolute_position(0, 0)
					.style(opaque_fill().feather(EdgeFeather::all(5.0)))
			})
			.await;
	});
	assert_eq!(
		opaque,
		[[5.0, 5.0, 95.0, 55.0]],
		"A feather fades the paint in from every edge."
	);
}

/// A child that overflows its clipping parent covers only the clip, and a rounded clip leaves out its corners.
#[test]
fn a_clipped_child_covers_its_clip() {
	let (opaque, _) = coverage(async |root| {
		let mut frame = root
			.element("frame")
			.container(|c| c.width(50.into()).height(40.into()).absolute_position(20, 30))
			.await;
		frame
			.element("child")
			.container(|c| c.size(80.into()).style(opaque_fill()))
			.await;
	});
	assert_eq!(opaque, [[20.0, 30.0, 70.0, 70.0]]);

	let (opaque, _) = coverage(async |root| {
		let mut frame = root
			.element("frame")
			.container(|c| {
				c.width(50.into())
					.height(40.into())
					.absolute_position(20, 30)
					.corner_radius(8.0)
			})
			.await;
		frame
			.element("child")
			.container(|c| c.size(80.into()).style(opaque_fill()))
			.await;
	});
	// The mask's tall band, 34 by 40, beats its wide band, 50 by 24: 1360 against 1200.
	assert_eq!(opaque, [[28.0, 30.0, 62.0, 70.0]]);
}

/// A backdrop blur layer covers its box with blur and paints nothing, so it adds no opaque coverage.
#[test]
fn a_backdrop_blur_panel_covers_its_box_with_blur() {
	let (opaque, blurred) = coverage(async |root| {
		root.element("glass")
			.container(|c| {
				c.width(60.into())
					.height(30.into())
					.absolute_position(40, 50)
					.corner_radius(6.0)
					.style(ConcreteLayer::default().backdrop_blur(16.0))
			})
			.await;
		root.element("faint")
			.container(|c| {
				c.size(20.into()).absolute_position(150, 150).style(
					ConcreteLayer::default()
						.color(RGBA::new(1.0, 1.0, 1.0, 0.5).into())
						.backdrop_blur(16.0),
				)
			})
			.await;
	});
	assert!(opaque.is_empty(), "{opaque:?}");
	// Rounded corners count as blurred, and a half-strength blur lets the sharp scene through, so it is left out.
	assert_eq!(blurred, [[40.0, 50.0, 100.0, 80.0]]);
}

/// Past the capacity, the smallest opaque rectangles are dropped and blurred rectangles merge, so every blur stays
/// covered.
#[test]
fn coverage_past_capacity_drops_small_opaque_and_merges_blurred_rectangles() {
	let count = MAX_COVERAGE_RECTS + 2;
	let (opaque, _) = coverage(async move |root| {
		for slot in 0..count {
			let side = 4 + slot as u32;
			root.element(("solid", slot))
				.container(move |c| {
					c.size(side.into())
						.absolute_position(slot as i32 * 20, 0)
						.style(opaque_fill())
				})
				.await;
		}
	});
	assert_eq!(opaque.len(), MAX_COVERAGE_RECTS);
	// The two smallest, at slots 0 and 1, are the ones dropped.
	assert!(opaque.iter().all(|rect| rect[0] >= 40.0), "{opaque:?}");

	let (_, blurred) = coverage(async move |root| {
		for slot in 0..count {
			root.element(("glass", slot))
				.container(move |c| {
					c.size(10.into())
						.absolute_position(slot as i32 * 15, slot as i32 * 15)
						.style(ConcreteLayer::default().backdrop_blur(8.0))
				})
				.await;
		}
	});
	assert_eq!(blurred.len(), MAX_COVERAGE_RECTS);
	for slot in 0..count {
		let start = slot as f32 * 15.0;
		assert!(
			blurred
				.iter()
				.any(|rect| rect[0] <= start && rect[1] <= start && rect[2] >= start + 10.0 && rect[3] >= start + 10.0),
			"blur {slot} is covered: {blurred:?}"
		);
	}
}
