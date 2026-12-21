//! UI engine frame-loop benchmarks (`cargo bench -p byte-engine --bench ui`).
//! Each workload runs full cyclic application ticks (queue input -> evaluate -> render) outside cold setup.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::cell::Cell;

use byte_engine::{
	ui::{
		ConcreteLayer, ConcreteStyle, Container, Depth, ElementKey, Engine, EvaluationContext, Id, Key, LayoutExtent,
		Properties, Render, RenderRevision, Size, Sizing, Text, Transform, UiPoint, UiVector, flow, primitive::Events,
	},
	utils::{RGBA, r#async::select_biased},
};
use divan::{Bencher, counter::ItemsCount};

// ALLOW: A global allocator must be a `static`: Rust installs it by its fixed address, so no owner can hold it.
#[global_allocator]
static ALLOC: divan::AllocProfiler = divan::AllocProfiler::system();

fn main() {
	divan::main();
}

const WIDTH: f32 = 1920.0;
const HEIGHT: f32 = 1080.0;

struct Window<C: 'static> {
	engine: Engine<C>,
	frame_allocator: bumpalo::Bump,
	size: Size,
	published: Option<RenderRevision>,
}

impl<C: 'static> Window<C> {
	fn new<F: AsyncFnOnce(&mut EvaluationContext<C>) + 'static>(model: C, root: F) -> Self {
		let mut engine = Engine::with_context(model);
		engine.mount(root);
		let mut window = Self {
			engine,
			frame_allocator: bumpalo::Bump::new(),
			size: Size::new(WIDTH, HEIGHT),
			published: None,
		};
		assert!(window.tick(), "first UI frame published nothing");
		window
	}

	fn model(&self) -> &C {
		self.engine.ctx()
	}

	fn tick(&mut self) -> bool {
		self.frame_allocator.reset();
		let _ = self.engine.evaluate(self.size, &self.frame_allocator);
		let render = self.engine.render();
		if self.published == Some(render.revision()) {
			return false;
		}
		self.published = Some(render.revision());
		divan::black_box::<Render>(render.clone());
		true
	}

	fn ticks(&mut self, count: usize) {
		for _ in 0..count {
			self.tick();
		}
	}

	fn normalized(&self, p: UiPoint) -> UiPoint {
		UiPoint::new(p.x / self.size.x() * 2.0 - 1.0, 1.0 - p.y / self.size.y() * 2.0)
	}

	fn center(&self, id: Id) -> UiPoint {
		let b = self.engine.geometry(id).map(|g| g.logical).expect("target not on screen");
		UiPoint::new(b.x() + b.width() * 0.5, b.y() + b.height() * 0.5)
	}

	fn point_at(&mut self, point: UiPoint) {
		self.engine.pointer_moved(self.normalized(point));
	}

	fn click_at(&mut self, point: UiPoint) {
		let p = self.normalized(point);
		self.engine.pointer_pressed(p);
		self.engine.pointer_released(p);
	}

	fn click(&mut self, id: Id) {
		self.click_at(self.center(id));
	}
}

fn fill(r: f32, g: f32, b: f32, a: f32) -> ConcreteLayer {
	ConcreteLayer::default().color(RGBA::new(r, g, b, a).into())
}

fn panel(r: f32, g: f32, b: f32) -> [ConcreteLayer; 2] {
	[fill(r, g, b, 1.0), fill(1.0, 1.0, 1.0, 0.12).stroke(1.0)]
}

fn text_color() -> ConcreteLayer {
	fill(0.92, 0.94, 0.97, 1.0)
}

fn muted_color() -> ConcreteLayer {
	fill(0.55, 0.6, 0.68, 1.0)
}

fn bg_color() -> ConcreteLayer {
	fill(0.05, 0.06, 0.08, 1.0)
}

fn row_text(text: Properties<'_, Text>) -> Properties<'_, Text> {
	text.font_size(16.0).style(text_color())
}

fn emphasized_out(t: f32) -> f32 {
	1.0 - (1.0 - t.clamp(0.0, 1.0)).powi(5)
}

async fn root_bg<C: 'static>(
	ctx: &mut EvaluationContext<C>,
	layout: impl flow::FlowFunction + 'static,
) -> EvaluationContext<C> {
	ctx.element("root").container(|c| c.flow(layout).style(bg_color())).await
}

async fn cell<C: 'static>(
	parent: &mut EvaluationContext<C>,
	key: impl Into<ElementKey>,
	w: f32,
	h: f32,
	content: impl std::fmt::Display,
	text: impl for<'s> FnOnce(Properties<'s, Text>) -> Properties<'s, Text>,
) -> EvaluationContext<C> {
	parent
		.element(key)
		.container(|c| c.width(w.into()).height(h.into()).flow(flow::centered_row))
		.await
		.text(content, text)
		.await
}

async fn label_cell<C: 'static>(
	parent: &mut EvaluationContext<C>,
	key: impl Into<ElementKey>,
	w: f32,
	h: f32,
	content: impl std::fmt::Display,
	size: f32,
	color: ConcreteLayer,
) -> EvaluationContext<C> {
	cell(parent, key, w, h, content, |t| t.font_size(size).style(color)).await
}

async fn panel_box<C: 'static>(
	parent: &mut EvaluationContext<C>,
	key: impl Into<ElementKey>,
	(w, h): (f32, f32),
	radius: f32,
	layout: impl flow::FlowFunction + 'static,
	style: impl IntoIterator<Item = ConcreteLayer>,
) -> EvaluationContext<C> {
	parent
		.element(key)
		.container(|c| c.width(w.into()).height(h.into()).corner_radius(radius).flow(layout).style(style))
		.await
}

async fn anchored<C: 'static>(
	parent: &mut EvaluationContext<C>,
	key: impl Into<ElementKey>,
	(x, y): (f32, f32),
	(w, h): (f32, f32),
	radius: f32,
	layout: impl flow::FlowFunction + 'static,
	style: impl IntoIterator<Item = ConcreteLayer>,
) -> EvaluationContext<C> {
	parent
		.element(key)
		.container(|c| {
			c.absolute_position(x, y).width(w.into()).height(h.into()).corner_radius(radius).flow(layout).style(style)
		})
		.await
}

async fn action_button<C: 'static>(
	parent: &mut EvaluationContext<C>,
	key: impl Into<ElementKey>,
	(w, h): (f32, f32),
	radius: f32,
	label: &'static str,
	font_size: f32,
	style: [ConcreteLayer; 2],
) -> EvaluationContext<C> {
	let mut button = parent
		.element(key)
		.container(|c| {
			c.width(w.into()).height(h.into()).corner_radius(radius).flow(flow::center).hit_testable(true).style(style)
		})
		.await;
	button.element("label").text(label, |t| t.font_size(font_size).style(text_color())).await;
	button
}

/// Settings menu: category sidebar, clipped option list with toggles, and confirmation dialog.
mod settings {
	use super::*;

	const CATEGORIES: [&str; 8] = [
		"Gameplay", "Controls", "Key Bindings", "Audio", "Display", "Graphics", "Accessibility", "Network",
	];
	const OPTIONS: [&str; 40] = [
		"Window Mode", "Resolution", "Refresh Rate", "V-Sync", "Frame Rate Limit", "Field of View", "Brightness", "HDR",
		"Render Scale", "Upscaling", "Sharpening", "Anti-Aliasing", "Texture Quality", "Texture Filtering",
		"Shadow Quality", "Shadow Distance", "Ambient Occlusion", "Global Illumination", "Reflections",
		"Screen Space Reflections", "Volumetric Fog", "Motion Blur", "Depth of Field", "Bloom", "Lens Flare",
		"Film Grain", "Chromatic Aberration", "Vignette", "Foliage Density", "Grass Distance", "Level of Detail",
		"Particle Quality", "Water Quality", "Cloud Quality", "Crowd Density", "Decal Quality", "Tessellation",
		"Ray Traced Shadows", "Show FPS Counter", "Reduce Input Latency",
	];
	const ROW_HEIGHT: f32 = 56.0;
	const LIST_HEIGHT: f32 = 800.0;
	const ENTER_FRAMES: usize = 12;
	const EXIT_FRAMES: usize = 6;

	#[derive(Default)]
	struct Model {
		category: Cell<usize>,
		categories: Cell<[Option<Id>; CATEGORIES.len()]>,
		toggle: Cell<Option<Id>>,
		list: Cell<Option<Id>>,
		reset: Cell<Option<Id>>,
		cancel: Cell<Option<Id>>,
		dialog_open: Cell<bool>,
	}

	fn window() -> Window<Model> {
		Window::new(Model::default(), async move |ctx| screen(ctx).await)
	}

	async fn screen(ctx: &mut EvaluationContext<Model>) {
		let mut root = root_bg(ctx, flow::row).await;
		let mut sidebar = root
			.element("sidebar")
			.container(|c| c.width(280.0.into()).flow(flow::column_with_gap(4)).style(panel(0.08, 0.09, 0.11)))
			.await;
		label_cell(&mut sidebar, ("cell", 1usize), 280.0, 72.0, "Settings", 28.0, text_color()).await;
		for index in 0..CATEGORIES.len() {
			sidebar.element(("category", index)).component(async move |ctx| category_button(ctx, index).await).await;
		}

		let mut content = root
			.element("content")
			.container(|c| c.width(Sizing::Relative(3, 4)).flow(flow::column_with_gap(16)))
			.await;
		let mut header = content
			.element("header")
			.container(|c| c.height(72.0.into()).flow(flow::centered_row))
			.await;
		let mut title = label_cell(&mut header, ("cell", 2usize), 1000.0, 72.0, CATEGORIES[0], 32.0, text_color()).await;
		header.element("reset").component(async move |ctx| reset_button(ctx).await).await;

		loop {
			let category = ctx.with(|c| c.category.get()).await;
			title.update_text(|t| t.content(CATEGORIES[category])).await;
			content.element("list").mount(async move |ctx| option_list(ctx, category).await).await;
		}
	}

	async fn category_button(ctx: &mut EvaluationContext<Model>, index: usize) {
		fn style(b: Properties<'_, Container>, selected: bool) -> Properties<'_, Container> {
			if selected { b.style(panel(0.2, 0.32, 0.55)) } else { b.style(fill(0.0, 0.0, 0.0, 0.0)) }
		}
		let mut button = ctx
			.element("button")
			.container(|c| {
				style(
					c.width(264.0.into()).height(44.0.into()).corner_radius(8.0).hit_testable(true).flow(flow::centered_row),
					index == 0,
				)
			})
			.await;
		button
			.element("label")
			.text(CATEGORIES[index], |t| t.font_size(17.0).style(text_color()).transform(Transform::identity().translate_x(16.0)))
			.await;
		let mut ids = ctx.with(|c| c.categories.get()).await;
		ids[index] = Some(button.id());
		ctx.with(|c| c.categories.set(ids)).await;

		let mut selected = index == 0;
		loop {
			select_biased! {
				_ = button.on(Events::Actuated) => ctx.with(|c| c.category.set(index)).await,
				_ = ctx.render() => {},
			}
			if selected != (ctx.with(|c| c.category.get()).await == index) {
				selected = !selected;
				button.update_container(|c| style(c, selected)).await;
			}
		}
	}

	async fn option_list(ctx: &mut EvaluationContext<Model>, category: usize) {
		let mut viewport = ctx
			.element("viewport")
			.container(|c| {
				c.height(LIST_HEIGHT.into()).corner_radius(12.0).flow(flow::column).hit_testable(true).style(panel(0.07, 0.08, 0.1))
			})
			.await;
		ctx.with(|c| c.list.set(Some(viewport.id()))).await;
		let mut rows = viewport.element("rows").container(|c| c.height(Sizing::fit()).flow(flow::column)).await;
		for index in 0..OPTIONS.len() {
			let label = OPTIONS[(index + category * 5) % OPTIONS.len()];
			rows.element(("option", index)).component(async move |ctx| option_row(ctx, index, label).await).await;
		}

		let mut extent = viewport.extent_change(LayoutExtent::default()).await;
		let mut scroll = 0.0f32;
		loop {
			let max_scroll = extent.overflow().y();
			select_biased! {
				changed = viewport.extent_change(extent) => extent = changed,
				event = viewport.on(Events::Scrolled) => {
					scroll = (scroll - event.delta.map_or(0.0, |d| d.y) * ROW_HEIGHT).clamp(0.0, max_scroll);
					rows.update_container(|c| c.transform(Transform::identity().translate_y(-scroll))).await;
				},
				_ = ctx.render() => if ctx.with(|c| c.category.get()).await != category { return; },
			}
		}
	}

	async fn option_row(ctx: &mut EvaluationContext<Model>, index: usize, label: &'static str) {
		let state = |on: bool| if on { "On" } else { "Off" };
		let track_style = |on: bool| if on { panel(0.25, 0.6, 0.95) } else { panel(0.18, 0.2, 0.24) };
		let knob_offset = |on: bool| Transform::identity().translate_x(if on { 27.0 } else { 3.0 });
		let mut on = index % 3 != 1;

		let mut row = ctx
			.element("row")
			.container(|c| {
				c.height(ROW_HEIGHT.into()).flow(flow::centered_row).style(fill(1.0, 1.0, 1.0, if index.is_multiple_of(2) { 0.02 } else { 0.0 }))
			})
			.await;
		cell(&mut row, ("cell", 3usize), 900.0, ROW_HEIGHT, label, |t| {
			t.font_size(18.0).style(text_color()).transform(Transform::identity().translate_x(24.0))
		})
		.await;
		let mut value = label_cell(&mut row, ("cell", 4usize), 120.0, ROW_HEIGHT, state(on), 16.0, muted_color()).await;
		let mut track = row
			.element("toggle")
			.container(|c| {
				c.width(52.0.into()).height(28.0.into()).corner_radius(14.0).flow(flow::centered_row).hit_testable(true).style(track_style(on))
			})
			.await;
		let mut knob = track
			.element("knob")
			.container(|c| c.size(22.0.into()).corner_radius(11.0).transform(knob_offset(on)).style(fill(0.96, 0.97, 0.98, 1.0)))
			.await;
		if index == 5 {
			ctx.with(|c| c.toggle.set(Some(track.id()))).await;
		}

		loop {
			track.on(Events::Actuated).await;
			on = !on;
			value.update_text(|t| t.content(state(on))).await;
			track.update_container(|c| c.style(track_style(on))).await;
			knob.update_container(|c| c.transform(knob_offset(on))).await;
		}
	}

	async fn reset_button(ctx: &mut EvaluationContext<Model>) {
		let mut button = action_button(ctx, "button", (200.0, 44.0), 8.0, "Reset to Defaults", 16.0, panel(0.16, 0.18, 0.22)).await;
		ctx.with(|c| c.reset.set(Some(button.id()))).await;
		loop {
			button.on(Events::Actuated).await;
			ctx.element("dialog").mount(async move |ctx| confirm_dialog(ctx).await).await;
		}
	}

	async fn confirm_dialog(ctx: &mut EvaluationContext<Model>) {
		ctx.with(|c| c.dialog_open.set(true)).await;
		let mut backdrop = ctx
			.element("backdrop")
			.container(|c| c.depth(Depth::absolute(1)).flow(flow::center).hit_testable(true).style(fill(0.0, 0.0, 0.0, 0.0)))
			.await;
		let mut dialog = backdrop
			.element("dialog")
			.container(|c| {
				c.width(640.0.into()).height(260.0.into()).corner_radius(24.0).flow(flow::centered_column).style(panel(0.1, 0.11, 0.14)).opacity(0.0)
			})
			.await;
		label_cell(&mut dialog, ("cell", 5usize), 600.0, 72.0, "Reset all settings?", 28.0, text_color()).await;
		label_cell(
			&mut dialog, ("cell", 6usize), 600.0, 72.0, "Every option in every category returns to its default value.", 16.0, muted_color(),
		)
		.await;
		let mut buttons = dialog
			.element("buttons")
			.container(|c| c.width(416.0.into()).height(56.0.into()).flow(flow::row_with_gap(16)))
			.await;
		let mut cancel = action_button(&mut buttons, "cancel", (200.0, 48.0), 10.0, "Cancel", 18.0, panel(0.16, 0.18, 0.22)).await;
		let mut confirm = action_button(&mut buttons, "confirm", (200.0, 48.0), 10.0, "Reset", 18.0, panel(0.7, 0.2, 0.2)).await;
		ctx.with(|c| c.cancel.set(Some(cancel.id()))).await;

		async fn present(backdrop: &mut EvaluationContext<Model>, dialog: &mut EvaluationContext<Model>, t: f32) {
			backdrop.update_container(|c| c.style(fill(0.0, 0.0, 0.0, 0.6 * t))).await;
			dialog
				.update_container(|c| c.transform(Transform::identity().translate_y((1.0 - t) * 24.0).scale(0.965 + 0.035 * t)).opacity(t))
				.await;
		}
		for frame in 1..=ENTER_FRAMES {
			present(&mut backdrop, &mut dialog, emphasized_out(frame as f32 / ENTER_FRAMES as f32)).await;
			ctx.render().await;
		}
		select_biased! {
			_ = cancel.on(Events::Actuated) => {},
			_ = confirm.on(Events::Actuated) => {},
		}
		for frame in 1..=EXIT_FRAMES {
			present(&mut backdrop, &mut dialog, 1.0 - frame as f32 / EXIT_FRAMES as f32).await;
			ctx.render().await;
		}
		ctx.with(|c| c.dialog_open.set(false)).await;
	}

	#[divan::bench]
	fn idle(bencher: Bencher) {
		let mut window = window();
		window.tick();
		assert!(!window.tick(), "untouched settings menu republished");
		bencher.bench_local(|| window.tick());
	}

	#[divan::bench]
	fn toggle_option(bencher: Bencher) {
		let mut window = window();
		let toggle = window.model().toggle.get().expect("toggle id");
		window.click(toggle);
		assert!(window.tick(), "toggle click changed nothing");
		bencher.bench_local(|| {
			window.click(toggle);
			window.tick()
		});
	}

	#[divan::bench]
	fn scroll_list(bencher: Bencher) {
		const NOTCHES: usize = 8;
		let mut window = window();
		let list = window.model().list.get().expect("list id");
		window.point_at(window.center(list));
		window.engine.update_scroll_state(UiVector::new(0.0, -1.0));
		assert!(window.tick(), "scroll changed nothing");
		window.engine.update_scroll_state(UiVector::new(0.0, 1.0));
		window.tick();

		let mut notch = 0;
		bencher.bench_local(|| {
			let dir = if notch % (2 * NOTCHES) < NOTCHES { -1.0 } else { 1.0 };
			window.engine.update_scroll_state(UiVector::new(0.0, dir));
			notch += 1;
			window.tick()
		});
	}

	#[divan::bench]
	fn switch_category(bencher: Bencher) {
		let mut window = window();
		let buttons = window.model().categories.get().map(|b| b.expect("category id"));
		window.click(buttons[1]);
		window.ticks(2);
		assert_eq!(window.model().category.get(), 1);
		assert!(!window.tick(), "switch_category did not settle");

		let mut category = 1;
		bencher.counter(ItemsCount::new(2usize)).bench_local(|| {
			category = (category + 1) % CATEGORIES.len();
			window.click(buttons[category]);
			window.ticks(2);
		});
	}

	#[divan::bench]
	fn resize_window(bencher: Bencher) {
		let mut window = window();
		let sizes = [Size::new(WIDTH, HEIGHT), Size::new(1600, 900)];
		let mut index = 0;
		bencher.bench_local(|| {
			index = (index + 1) % sizes.len();
			window.size = sizes[index];
			window.tick()
		});
	}

	#[divan::bench]
	fn confirm_dialog_round_trip(bencher: Bencher) {
		let mut window = window();
		let reset = window.model().reset.get().expect("reset id");
		let round_trip = |window: &mut Window<Model>| {
			window.click(reset);
			window.ticks(ENTER_FRAMES + 1);
			let cancel = window.model().cancel.get().expect("cancel id");
			window.click(cancel);
			window.ticks(EXIT_FRAMES + 2);
		};
		round_trip(&mut window);
		assert!(!window.model().dialog_open.get(), "dialog did not close");
		assert!(!window.tick(), "dialog did not settle");
		bencher
			.counter(ItemsCount::new(ENTER_FRAMES + EXIT_FRAMES + 3))
			.bench_local(|| round_trip(&mut window));
	}
}

/// Gameplay HUD: vitals, minimap, ability bar, match clock, kill feed, and FPS counter.
mod hud {
	use std::f32::consts::TAU;

	use super::*;

	const PERIOD: u32 = 360;
	const SLOTS: usize = 8;
	const COOLDOWN_FRAMES: u32 = 150;
	const SLOT_SIZE: f32 = 64.0;
	const MARKERS: usize = 24;
	const MOVING_MARKERS: usize = 8;
	const FEED_LINES: usize = 5;
	const FEED: [&str; 8] = [
		"Vex eliminated Marrow", "Kestrel captured Relay B", "Ash eliminated Tundra", "Relay C is contested",
		"Marrow revived Ash", "Vex eliminated Kestrel", "Double kill by Tundra", "Relay B lost",
	];

	#[derive(Default)]
	struct Model {
		frame: Cell<u32>,
	}

	struct Shown {
		health: u32,
		mana: u32,
		cooldowns: [u32; SLOTS],
		seconds: u32,
		feed: u32,
		fps: u32,
	}

	async fn bar<C: 'static>(parent: &mut EvaluationContext<C>, key: &str, color: ConcreteLayer) -> EvaluationContext<C> {
		let mut track = parent
			.element(key)
			.container(|c| c.width(240.0.into()).height(14.0.into()).corner_radius(7.0).flow(flow::row).style(fill(0.0, 0.0, 0.0, 0.5)))
			.await;
		track.element("fill").container(|c| c.width(240.0.into()).height(14.0.into()).corner_radius(7.0).style(color)).await
	}

	#[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
	async fn hud(ctx: &mut EvaluationContext<Model>) {
		let mut root = ctx.element("root").container(|c| c).await;

		let mut player = anchored(
			&mut root, "player", (24.0, 24.0), (372.0, 120.0), 12.0, flow::row_with_gap(16), panel(0.04, 0.05, 0.07),
		)
		.await;
		player.element("portrait").container(|c| c.size(96.0.into()).corner_radius(10.0).style(panel(0.3, 0.22, 0.18))).await;
		let mut vitals = player
			.element("vitals")
			.container(|c| c.width(240.0.into()).height(112.0.into()).flow(flow::column_with_gap(4)))
			.await;
		label_cell(&mut vitals, ("cell", 7usize), 240.0, 28.0, "Kestrel", 20.0, text_color()).await;
		let mut health_fill = bar(&mut vitals, "health_bar", fill(0.85, 0.25, 0.25, 1.0)).await;
		let mut health_text = label_cell(&mut vitals, ("cell", 19usize), 240.0, 20.0, "", 14.0, text_color()).await;
		let mut mana_fill = bar(&mut vitals, "mana_bar", fill(0.25, 0.5, 0.95, 1.0)).await;
		let mut mana_text = label_cell(&mut vitals, ("cell", 20usize), 240.0, 20.0, "", 14.0, text_color()).await;

		let mut clock_panel = anchored(
			&mut root, "clock", (WIDTH * 0.5 - 200.0, 24.0), (400.0, 72.0), 12.0, flow::centered_column, panel(0.04, 0.05, 0.07),
		)
		.await;
		let mut clock = label_cell(&mut clock_panel, ("cell", 8usize), 400.0, 40.0, "", 28.0, text_color()).await;
		label_cell(&mut clock_panel, ("cell", 9usize), 400.0, 24.0, "Capture the relay (2/3)", 15.0, muted_color()).await;

		let mut minimap = anchored(
			&mut root, "minimap", (WIDTH - 264.0, 24.0), (240.0, 240.0), 12.0, flow::center, panel(0.06, 0.09, 0.08),
		)
		.await;
		let mut markers = Vec::with_capacity(MARKERS);
		for index in 0..MARKERS {
			let angle = index as f32 / MARKERS as f32 * TAU;
			let radius = 30.0 + (index % 4) as f32 * 20.0;
			let color = if index < MOVING_MARKERS { fill(0.95, 0.3, 0.3, 1.0) } else { fill(0.35, 0.85, 0.5, 1.0) };
			markers.push(
				minimap
					.element(("marker", index))
					.container(|c| {
						c.size(10.0.into()).corner_radius(5.0).transform(Transform::identity().translate(angle.cos() * radius, angle.sin() * radius)).style(color)
					})
					.await,
			);
		}

		let bar_width = SLOTS as f32 * SLOT_SIZE + (SLOTS - 1) as f32 * 8.0;
		let mut abilities = anchored(
			&mut root, "abilities", ((WIDTH - bar_width) * 0.5, HEIGHT - SLOT_SIZE - 32.0), (bar_width, SLOT_SIZE),
			12.0, flow::row_with_gap(8), ConcreteStyle::new(),
		)
		.await;
		let mut slots = Vec::with_capacity(SLOTS);
		for (index, key) in ["1", "2", "3", "4", "Q", "E", "R", "F"].into_iter().enumerate() {
			let mut slot = abilities
				.element(("slot", index))
				.container(|c| c.size(SLOT_SIZE.into()).corner_radius(10.0).flow(flow::center).style(panel(0.12 + index as f32 * 0.04, 0.14, 0.2)))
				.await;
			slot.element("key")
				.text(key, |t| t.font_size(12.0).style(muted_color()).transform(Transform::identity().translate(-22.0, -22.0)))
				.await;
			let overlay = slot.element("cooldown").container(|c| c.width(SLOT_SIZE.into()).height(0.0.into()).style(fill(0.0, 0.0, 0.0, 0.6))).await;
			let seconds = slot.element("seconds").text("", |t| t.font_size(20.0).style(text_color())).await;
			slots.push((overlay, seconds));
		}

		let mut feed_panel = anchored(
			&mut root, "feed", (24.0, HEIGHT - 24.0 - FEED_LINES as f32 * 28.0), (360.0, FEED_LINES as f32 * 28.0),
			12.0, flow::column, ConcreteStyle::new(),
		)
		.await;
		let mut feed = Vec::with_capacity(FEED_LINES);
		for line in 0..FEED_LINES {
			feed.push(label_cell(&mut feed_panel, ("line", line), 360.0, 28.0, "", 16.0, text_color()).await);
		}

		let mut fps_panel = anchored(
			&mut root, "fps", (WIDTH - 120.0, HEIGHT - 40.0), (96.0, 24.0), 12.0, flow::centered_row, ConcreteStyle::new(),
		)
		.await;
		let mut fps = fps_panel.element("value").text("", |t| t.font_size(14.0).style(muted_color())).await;

		let mut shown: Option<Shown> = None;
		loop {
			let frame = ctx.with(|c| c.frame.get()).await % PERIOD;
			let phase = frame as f32 / PERIOD as f32 * TAU;
			let state = Shown {
				health: (70.0 + 25.0 * phase.sin()).round() as u32,
				mana: (50.0 + 40.0 * (phase * 2.0).cos()).round() as u32,
				cooldowns: std::array::from_fn(|s| if s == 1 || s == 5 { (COOLDOWN_FRAMES - (frame + s as u32 * 37) % COOLDOWN_FRAMES) / 6 } else { 0 }),
				seconds: frame / 60,
				feed: frame / 90,
				fps: frame / 15,
			};
			let previous = shown.take().unwrap_or(Shown {
				health: u32::MAX, mana: u32::MAX, cooldowns: [u32::MAX; SLOTS],
				seconds: u32::MAX, feed: u32::MAX, fps: u32::MAX,
			});

			for (cur, prev, fill_el, text_el) in [
				(state.health, previous.health, &mut health_fill, &mut health_text),
				(state.mana, previous.mana, &mut mana_fill, &mut mana_text),
			] {
				if cur != prev {
					fill_el.update_container(|c| c.width((2.4 * cur as f32).into())).await;
					text_el.update_text(|t| t.content(format_args!("{cur} / 100"))).await;
				}
			}
			for (index, marker) in markers.iter_mut().take(MOVING_MARKERS).enumerate() {
				let angle = index as f32 / MOVING_MARKERS as f32 * TAU + phase;
				let radius = 40.0 + 50.0 * (phase * 3.0 + index as f32).sin().abs();
				marker.update_container(|c| c.transform(Transform::identity().translate(angle.cos() * radius, angle.sin() * radius))).await;
			}
			for (slot, (overlay, seconds)) in slots.iter_mut().enumerate() {
				let rem = state.cooldowns[slot];
				if rem == previous.cooldowns[slot] {
					continue;
				}
				overlay.update_container(|c| c.height((SLOT_SIZE * rem as f32 * 6.0 / COOLDOWN_FRAMES as f32).into())).await;
				if rem == 0 {
					seconds.update_text(|t| t.content("")).await;
				} else {
					seconds.update_text(|t| t.content(format_args!("{:.1}", rem as f32 * 0.1))).await;
				}
			}
			if state.seconds != previous.seconds {
				clock.update_text(|t| t.content(format_args!("12:{:02}", 59 - state.seconds))).await;
			}
			if state.feed != previous.feed {
				for (line, text) in feed.iter_mut().enumerate() {
					text.update_text(|t| t.content(FEED[(state.feed as usize + line) % FEED.len()])).await;
				}
			}
			if state.fps != previous.fps {
				const RATES: [u32; 6] = [144, 143, 141, 144, 139, 142];
				fps.update_text(|t| t.content(format_args!("{} FPS", RATES[state.fps as usize % RATES.len()]))).await;
			}
			shown = Some(state);
			ctx.render().await;
		}
	}

	#[divan::bench]
	fn gameplay(bencher: Bencher) {
		let mut window = Window::new(Model::default(), async move |ctx| hud(ctx).await);
		for _ in 0..PERIOD {
			window.model().frame.set(window.model().frame.get() + 1);
			assert!(window.tick(), "gameplay frame left HUD unchanged");
		}
		bencher.bench_local(|| {
			window.model().frame.set(window.model().frame.get() + 1);
			window.tick()
		});
	}
}

/// Leaderboard table: many rows of text cells, live score updates, and single selection.
mod leaderboard {
	use super::*;

	const ROW_HEIGHT: f32 = 32.0;
	const TABLE_WIDTH: f32 = 1200.0;
	const BODY_HEIGHT: f32 = 900.0;
	const HANDLES: [&str; 12] = [
		"Kestrel", "Vex", "Marrow", "Ash", "Tundra", "Quill", "Ember", "Nomad", "Wisp", "Rook", "Sable", "Juniper",
	];
	const STATUS: [&str; 3] = ["In match", "Online", "Away"];

	struct Model {
		rows: usize,
		visible: Cell<bool>,
		round: Cell<u32>,
		body: Cell<Option<Id>>,
	}

	fn window(rows: usize) -> Window<Model> {
		let model = Model { rows, visible: Cell::new(true), round: Cell::new(0), body: Cell::new(None) };
		Window::new(model, async move |ctx| host(ctx).await)
	}

	fn score(index: usize, round: u32) -> u32 {
		40_000 - index as u32 * 13 + (round % 16) * 25
	}

	fn row_style(index: usize, selected: bool) -> ConcreteLayer {
		if selected {
			fill(0.2, 0.32, 0.55, 1.0)
		} else {
			fill(1.0, 1.0, 1.0, if index.is_multiple_of(2) { 0.03 } else { 0.0 })
		}
	}

	async fn host(ctx: &mut EvaluationContext<Model>) {
		let mut root = root_bg(ctx, flow::center).await;
		loop {
			if ctx.with(|c| c.visible.get()).await {
				root.element("board").mount(async move |ctx| board(ctx).await).await;
			} else {
				ctx.render().await;
			}
		}
	}

	#[allow(clippy::cognitive_complexity)]
	async fn board(ctx: &mut EvaluationContext<Model>) {
		let rows = ctx.with(|c| c.rows).await;
		let mut table = panel_box(ctx, "table", (TABLE_WIDTH, BODY_HEIGHT + 48.0), 12.0, flow::column, panel(0.07, 0.08, 0.1)).await;
		let mut header = table
			.element("header")
			.container(|c| c.height(48.0.into()).flow(flow::row).style(fill(1.0, 1.0, 1.0, 0.06)))
			.await;
		const COLUMNS: [(&str, f32); 4] = [("#", 80.0), ("Player", 560.0), ("Score", 280.0), ("Status", 280.0)];
		for (title, width) in COLUMNS {
			label_cell(&mut header, title, width, 48.0, title, 15.0, muted_color()).await;
		}
		let mut body = table
			.element("body")
			.container(|c| c.height(BODY_HEIGHT.into()).flow(flow::column).hit_testable(true))
			.await;
		ctx.with(|c| c.body.set(Some(body.id()))).await;

		let mut lines = Vec::with_capacity(rows);
		let round = ctx.with(|c| c.round.get()).await;
		for index in 0..rows {
			let mut row = body
				.element(("row", index))
				.container(|c| c.height(ROW_HEIGHT.into()).flow(flow::row).style(row_style(index, false)))
				.await;
			cell(&mut row, ("cell", 21usize), COLUMNS[0].1, ROW_HEIGHT, index + 1, row_text).await;
			cell(&mut row, ("cell", 12usize), COLUMNS[1].1, ROW_HEIGHT, format_args!("{}{}", HANDLES[index % HANDLES.len()], index), row_text).await;
			let score_cell = cell(&mut row, ("cell", 22usize), COLUMNS[2].1, ROW_HEIGHT, score(index, round), row_text).await;
			cell(&mut row, ("cell", 23usize), COLUMNS[3].1, ROW_HEIGHT, STATUS[index % STATUS.len()], row_text).await;
			lines.push((row, score_cell));
		}

		let mut selected: Option<usize> = None;
		let mut shown_round = round;
		loop {
			select_biased! {
				_ = body.on(Events::Actuated) => {
					let Some(geometry) = body.geometry().await.map(|g| g.logical) else { continue };
					let index = ((ctx.pointer().await.position.y - geometry.y()) / ROW_HEIGHT) as usize;
					if index < rows && selected != Some(index) {
						if let Some(prev) = selected {
							lines[prev].0.update_container(|c| c.style(row_style(prev, false))).await;
						}
						lines[index].0.update_container(|c| c.style(row_style(index, true))).await;
						selected = Some(index);
					}
				},
				_ = ctx.render() => {
					if !ctx.with(|c| c.visible.get()).await { return; }
					let round = ctx.with(|c| c.round.get()).await;
					if round != shown_round {
						shown_round = round;
						for (index, (_, score_cell)) in lines.iter_mut().enumerate().step_by(10) {
							score_cell.update_text(|t| t.content(score(index, round))).await;
						}
					}
				},
			}
		}
	}

	#[divan::bench(args = [100, 1000])]
	fn idle(bencher: Bencher, rows: usize) {
		let mut window = window(rows);
		window.tick();
		assert!(!window.tick(), "untouched leaderboard republished");
		bencher.bench_local(|| window.tick());
	}

	#[divan::bench(args = [100, 1000])]
	fn update_every_10th_row(bencher: Bencher, rows: usize) {
		let mut window = window(rows);
		window.model().round.set(1);
		assert!(window.tick(), "score round changed nothing");
		bencher.bench_local(|| {
			window.model().round.set(window.model().round.get() + 1);
			window.tick()
		});
	}

	#[divan::bench(args = [100, 1000])]
	fn select_row(bencher: Bencher, rows: usize) {
		let mut window = window(rows);
		let body = window.model().body.get().expect("body id");
		let top = window.engine.geometry(body).expect("body geometry").logical;
		let row = |index: usize| UiPoint::new(top.x() + 200.0, top.y() + (index as f32 + 0.5) * ROW_HEIGHT);
		window.click_at(row(3));
		assert!(window.tick(), "row click did not select");

		let mut index = 0;
		bencher.bench_local(|| {
			index += 1;
			window.click_at(row(3 + 4 * (index % 2)));
			window.tick()
		});
	}

	#[divan::bench(args = [100, 1000])]
	fn open_close(bencher: Bencher, rows: usize) {
		let mut window = window(rows);
		for visible in [false, true] {
			window.model().visible.set(visible);
			assert!(window.tick(), "toggling leaderboard changed nothing");
		}
		bencher.counter(ItemsCount::new(2usize)).bench_local(|| {
			for visible in [false, true] {
				window.model().visible.set(visible);
				window.tick();
			}
		});
	}
}

/// Kanban board with card drag-and-drop between columns.
mod board {
	use super::*;

	const COLUMNS: [&str; 3] = ["To do", "Doing", "Done"];
	const TASKS: [&str; 24] = [
		"Write the design doc", "Profile the layout pass", "Wire gamepad focus", "Localize the main menu",
		"Fix save slot overflow", "Tune enemy spawn waves", "Add photo mode", "Record foley pass",
		"Bake lighting for dock", "Rig the courier", "Cap frame pacing", "Review crash reports",
		"Controller remapping", "Subtitle sizing", "Shader warmup cache", "Streamer mode toggle",
		"Achievement icons", "Balance the shotgun", "Cloud save conflicts", "Patch notes draft",
		"Colorblind palettes", "Load screen tips", "Crossplay invites", "Certification checklist",
	];
	const BOARD_TOP: f32 = 160.0;
	const COLUMN_WIDTH: f32 = 280.0;
	const COLUMN_GAP: f32 = 24.0;
	const CARD_INSET: f32 = 12.0;
	const CARD_HEIGHT: f32 = 64.0;
	const CARD_GAP: f32 = 8.0;
	const DRAG_TICKS: usize = 15;

	#[derive(Default)]
	struct Model {
		first_card: Cell<Option<Id>>,
		columns: Cell<[Option<Id>; COLUMNS.len()]>,
		landed: Cell<u32>,
	}

	fn placed_at(x: f32, y: f32) -> Transform {
		Transform::identity().origin(UiPoint::zero()).translate(x, y)
	}

	#[allow(clippy::cognitive_complexity)]
	async fn board(ctx: &mut EvaluationContext<Model>) {
		let mut root = ctx.element("root").container(|c| c.style(bg_color())).await;
		let root_id = root.id();
		let mut columns = Vec::with_capacity(COLUMNS.len());
		for (index, name) in COLUMNS.into_iter().enumerate() {
			let mut column = root
				.element(name)
				.container(|c| {
					c.absolute_position(160.0 + index as f32 * (COLUMN_WIDTH + COLUMN_GAP), BOARD_TOP)
						.width(COLUMN_WIDTH.into()).height(760.0.into()).corner_radius(10.0)
						.flow(flow::column_with_gap(CARD_GAP)).hit_testable(true).style(panel(0.08, 0.09, 0.1))
				})
				.await;
			label_cell(&mut column, ("cell", 13usize), COLUMN_WIDTH, 44.0, name, 16.0, text_color()).await;
			columns.push(column);
		}
		let Ok(mut columns): Result<[_; COLUMNS.len()], _> = columns.try_into() else { unreachable!() };
		let column_ids = columns.each_ref().map(|c| c.id());
		ctx.with(|c| c.columns.set(column_ids.map(Some))).await;

		let mut cards = Vec::with_capacity(TASKS.len());
		for (index, title) in TASKS.into_iter().enumerate() {
			let column = index % COLUMNS.len();
			let mut card = columns[column]
				.element(title)
				.container(|c| {
					c.width((COLUMN_WIDTH - CARD_INSET * 2.0).into()).height(CARD_HEIGHT.into()).corner_radius(8.0)
						.transform(placed_at(CARD_INSET, 0.0)).hit_testable(true).draggable(true).style(panel(0.16, 0.18, 0.22))
				})
				.await;
			card.text(title, |t| t.font_size(15.0).style(text_color()).transform(Transform::identity().translate(12.0, 22.0))).await;
			if index == 0 {
				ctx.with(|c| c.first_card.set(Some(card.id()))).await;
			}
			cards.push((card, column));
		}

		let mut held: Option<(usize, UiPoint)> = None;
		loop {
			let [todo, doing, done] = &mut columns;
			let (lifted, _) = &mut cards[held.map_or(0, |(task, _)| task)];
			let mut ended = false;
			let landed = select_biased! {
				event = todo.on(Events::Dropped) => Some((0, event.source)),
				event = doing.on(Events::Dropped) => Some((1, event.source)),
				event = done.on(Events::Dropped) => Some((2, event.source)),
				_ = lifted.on(Events::DragEnded) => { ended = true; None },
				_ = ctx.render() => None,
			};
			if let Some((column, Some(source))) = landed
				&& let Some((_, home)) = cards.iter_mut().find(|(card, _)| card.id() == source)
			{
				*home = column;
				ctx.with(|c| c.landed.set(c.landed.get() + 1)).await;
			}

			let drag = ctx.drag().await;
			if held.is_none()
				&& let Some(capture) = drag.filter(|c| c.dragging)
				&& let Some(task) = cards.iter().position(|(card, _)| card.id() == capture.source)
			{
				let (card, _) = &mut cards[task];
				let origin = card.geometry().await.map(|g| g.logical).map_or(UiPoint::zero(), |g| UiPoint::new(g.x(), g.y()));
				card.reparent(root_id).await;
				card.update_container(|c| c.depth(Depth::absolute(1))).await;
				held = Some((task, origin));
			}
			if let Some((task, origin)) = held {
				let (card, home) = &mut cards[task];
				if ended {
					card.reparent(column_ids[*home]).await;
					card.update_container(|c| c.depth(Depth::relative(1)).transform(placed_at(CARD_INSET, 0.0))).await;
					held = None;
				} else if let Some(capture) = drag {
					card.update_container(|c| {
						c.transform(placed_at(origin.x + capture.position.x - capture.origin.x, origin.y + capture.position.y - capture.origin.y))
					})
					.await;
				}
			}
		}
	}

	fn drag_card(window: &mut Window<Model>, card: Id, target: usize) {
		let column = window.model().columns.get()[target].expect("column id");
		let (from, to) = (window.center(card), window.center(column));
		assert!(window.engine.pointer_pressed(window.normalized(from)), "card not frontmost");
		for step in 1..=DRAG_TICKS {
			let t = step as f32 / DRAG_TICKS as f32;
			window.point_at(UiPoint::new(from.x + (to.x - from.x) * t, from.y + (to.y - from.y) * t));
			window.tick();
		}
		window.engine.pointer_released(window.normalized(to));
		window.ticks(2);
	}

	#[divan::bench]
	fn drag_card_between_columns(bencher: Bencher) {
		let mut window = Window::new(Model::default(), async move |ctx| board(ctx).await);
		let card = window.model().first_card.get().expect("first card id");
		drag_card(&mut window, card, 1);
		assert_eq!(window.model().landed.get(), 1);
		assert!(!window.tick(), "board did not settle");

		let mut column = 1;
		bencher.counter(ItemsCount::new(DRAG_TICKS + 2)).bench_local(|| {
			column = (column + 1) % COLUMNS.len();
			drag_card(&mut window, card, column);
		});
	}
}

/// Sign-in form with a focused email text field.
mod sign_in {
	use super::*;

	const EMAIL: &str = "kestrel.player@example.com";

	#[derive(Default)]
	struct Model {
		typed: Cell<usize>,
	}

	async fn field<C: 'static>(
		parent: &mut EvaluationContext<C>,
		name: &'static str,
		content: impl std::fmt::Display,
	) -> EvaluationContext<C> {
		let mut frame = panel_box(parent, name, (440.0, 44.0), 8.0, flow::centered_row, panel(0.05, 0.06, 0.08)).await;
		frame
			.element("field")
			.text_field(content, |f| f.font_size(18.0).style(text_color()).transform(Transform::identity().translate_x(12.0)))
			.await
	}

	async fn form(ctx: &mut EvaluationContext<Model>) {
		let mut root = root_bg(ctx, flow::center).await;
		let mut form = panel_box(&mut root, "form", (480.0, 440.0), 16.0, flow::centered_column, panel(0.09, 0.1, 0.12)).await;
		label_cell(&mut form, ("cell", 14usize), 440.0, 64.0, "Sign in", 32.0, text_color()).await;
		label_cell(&mut form, ("cell", 15usize), 440.0, 32.0, "Use the account you play with on every platform.", 14.0, muted_color()).await;
		label_cell(&mut form, ("cell", 16usize), 440.0, 28.0, "Email", 14.0, muted_color()).await;
		let mut email = field(&mut form, "email", "").await;
		label_cell(&mut form, ("cell", 17usize), 440.0, 28.0, "Password", 14.0, muted_color()).await;
		field(&mut form, "password", "••••••••••").await;
		let mut remember = form
			.element("remember")
			.container(|c| c.width(440.0.into()).height(48.0.into()).flow(flow::centered_row))
			.await;
		remember.element("check").container(|c| c.size(20.0.into()).corner_radius(4.0).style(panel(0.25, 0.6, 0.95))).await;
		cell(&mut remember, ("cell", 18usize), 400.0, 48.0, "Keep me signed in", |t| {
			t.font_size(15.0).style(text_color()).transform(Transform::identity().translate_x(12.0))
		})
		.await;
		let mut submit = panel_box(&mut form, "submit", (440.0, 48.0), 10.0, flow::center, panel(0.25, 0.5, 0.9)).await;
		submit.text("Sign In", |t| t.font_size(18.0).style(text_color())).await;

		email.request_focus().await;
		let mut content = String::new();
		loop {
			let edit = email.on_text_edit().await;
			edit.edit.apply_to(&mut content);
			email.update_text(|f| f.content(&content)).await;
			ctx.with(|c| c.typed.set(content.len())).await;
		}
	}

	fn keystroke(window: &mut Window<Model>, step: usize) {
		let pos = step % (2 * EMAIL.len());
		if pos < EMAIL.len() {
			window.engine.input_character(EMAIL.as_bytes()[pos] as char);
			window.tick();
		} else {
			window.engine.update_key_state(Key::Backspace, true);
			window.engine.delete_text_backward();
			window.tick();
			window.engine.update_key_state(Key::Backspace, false);
		}
	}

	#[divan::bench]
	fn type_email(bencher: Bencher) {
		let mut window = Window::new(Model::default(), async move |ctx| form(ctx).await);
		for step in 0..2 * EMAIL.len() {
			keystroke(&mut window, step);
			let expected = if step < EMAIL.len() { step + 1 } else { 2 * EMAIL.len() - step - 1 };
			assert_eq!(window.model().typed.get(), expected);
		}
		let mut step = 0;
		bencher.bench_local(|| {
			keystroke(&mut window, step);
			step += 1;
		});
	}
}

/// Tooltip sliding over a grid of 600 static cards.
mod tooltip {
	use super::*;

	const CARDS: usize = 600;
	const COLUMNS: usize = 30;
	const PERIOD: u32 = 200;

	#[derive(Default)]
	struct Model {
		frame: Cell<u32>,
	}

	async fn screen(ctx: &mut EvaluationContext<Model>) {
		let mut root = ctx.element("root").container(|c| c.size(Sizing::Relative(1, 1))).await;
		for index in 0..CARDS {
			let mut card = root
				.element(("card", index))
				.container(|c| {
					c.absolute_position((index % COLUMNS * 60) as u32, (index / COLUMNS * 48) as u32)
						.width(56.into()).height(44.into()).clip(true).corner_radius(4.0).style(panel(0.16, 0.18, 0.22))
				})
				.await;
			if index % 3 == 0 {
				card.element("label").text("Card", |t| t.font_size(12.0)).await;
			}
		}
		let mut tooltip = root
			.element("tooltip")
			.container(|c| {
				c.absolute_position(0u32, 0u32).width(160.into()).height(56.into()).clip(true).corner_radius(6.0).style(panel(0.16, 0.18, 0.22))
			})
			.await;
		tooltip.element("label").text("Tooltip", |t| t.font_size(14.0)).await;
		tooltip.element("hint").container(|c| c.size(20.into()).style(panel(0.16, 0.18, 0.22))).await;
		loop {
			let frame = (ctx.with(|c| c.frame.get()).await % PERIOD) as f32;
			tooltip.update_container(|c| c.transform(Transform::identity().translate(frame * 7.0, frame * 3.5))).await;
			ctx.render().await;
		}
	}

	#[divan::bench]
	fn move_over_cards(bencher: Bencher) {
		let mut window = Window::new(Model::default(), async move |ctx| screen(ctx).await);
		window.model().frame.set(window.model().frame.get() + 1);
		assert!(window.tick(), "tooltip move changed nothing");
		bencher.bench_local(|| {
			window.model().frame.set(window.model().frame.get() + 1);
			window.tick()
		});
	}
}
