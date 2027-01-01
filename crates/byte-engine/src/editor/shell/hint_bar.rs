//! The hint bar along the window's bottom: the keys that would finish what the user left partway, each as raised
//! keycaps beside what they do. Every part of it fits what it holds, so the bar is as wide as its hints.

use std::time::Duration;

use super::{Edge, Shell, look};
use crate::editor::kit;
use crate::editor::kit::theme::{GLASS_MUTED, MARGIN, solid};
use crate::editor::interaction::bindings::{self, Binding, Held, Situation};
use crate::editor::views::{drawer, palette};
use crate::ui::layout::engine::{AnimationHandle, EvaluationContext};
use crate::ui::{Anchor, Easing, Position, Sizing, flow};
use crate::utils::r#async::select;

/// How long an action left partway, a gizmo held still or a modifier held without a second key, waits before the bar
/// offers what finishes it.
const HESITATION: Duration = Duration::from_secs(1);
/// The bar's height.
const HEIGHT: f32 = 32.0;
/// The room between the bar's edge and its first and last hint.
const PADDING: f32 = 12.0;
/// The room between two hints.
const HINT_GAP: f32 = 16.0;
/// A keycap's height.
const CAP_HEIGHT: f32 = 20.0;
/// The room between two keycaps of one hint, and between the last and what the hint does.
const CAP_GAP: f32 = 3.0;
const LABEL_GAP: f32 = 6.0;
const KEY_SIZE: f32 = 11.0;
const LABEL_SIZE: f32 = 12.0;

/// Offers what would finish the action the user left partway, for as long as the shell runs.
///
/// The bar stays empty until the user stops partway for [`HESITATION`]: a gizmo drag whose pointer stood still, or
/// modifiers held without the key that finishes a shortcut. Any change of the held keys or the dragged pointer hides
/// it and starts the wait again, and a shortcut run with the modifiers still down ends it. It follows the gesture the
/// editor publishes in [`Shell::held`], [`Shell::dragged`], and [`Shell::finished`], so it runs only when those
/// change or the wait ends.
pub(super) async fn hint_bar(ctx: &mut EvaluationContext<Shell>) {
	let mut bar = Pill::declare(ctx, "bar", MARGIN).await;
	let mut gesture = ctx.proactive(|shell: &Shell| (shell.held, shell.dragged, shell.finished));
	// The offered bindings, and the rows showing them; both reused, so offering again allocates nothing.
	let mut hints: Vec<&'static Binding> = Vec::new();
	let mut rows: Vec<EvaluationContext<Shell>> = Vec::new();
	let mut current = *gesture.next().await;
	loop {
		let (held, dragged, finished) = current;
		let partway = dragged.is_some() || (held.modifiers() != Held::default() && !finished);
		if partway {
			// The gesture changed before the user stopped: the wait starts again from the new gesture.
			select! {
				next = gesture.next() => {
					current = *next;
					continue;
				},
				_ = ctx.wait(HESITATION) => {},
			}
			ctx.with(|shell: &mut Shell| {
				let situation = Situation {
					layers: &shell.layers,
					scene: true,
					dragging: dragged.is_some(),
					grabbing: shell.grab.is_some(),
					looking: false,
					tool: shell.active_tool(),
					selected: shell.selection().is_some(),
				};
				bindings::offered(&situation, held, &mut hints);
			})
			.await;
			// The last hints stayed in the bar while it left, which took less than the hesitation.
			for mut row in rows.drain(..) {
				row.remove().await;
			}
			for (index, binding) in hints.iter().enumerate() {
				rows.push(declare(&mut bar.element, index, binding).await);
			}
			if !hints.is_empty() {
				bar.show(true).await;
			}
		}
		current = *gesture.next().await;
		bar.show(false).await;
	}
}

/// How long a pick prepares before the shell says so, so an asset that's ready at once shows nothing.
const PATIENCE: Duration = Duration::from_millis(200);

/// How long the camera's speed stays after the last scroll that changed it.
const SPEED_SHOWN: Duration = Duration::from_millis(1200);

/// Says what's under way, over the hint bar's place, for as long as the shell runs: how far G or R took the
/// selection, how fast a scroll just set the camera to fly, or which picked asset still loads or bakes.
///
/// It follows [`Shell::grab`], [`Shell::fly_speed`], and [`Shell::preparing`], so it runs only when those change or its wait ends.
pub(super) async fn status(ctx: &mut EvaluationContext<Shell>) {
	let mut pill = Pill::declare(ctx, "pill", MARGIN * 2.0 + HEIGHT).await;
	let mut label = pill
		.element
		.element("label")
		.text("", |t| t.font_size(LABEL_SIZE).style([solid(GLASS_MUTED)]))
		.await;
	let mut status = ctx.proactive(|shell: &Shell| (shell.grab.clone(), shell.fly_speed, shell.preparing.clone()));
	let mut current = status.next().await.clone();
	loop {
		let text = match &current {
			(Some((_, label)), ..) => Some(label.clone()),
			(None, Some(speed), _) => Some(speed_label(*speed)),
			(None, None, Some(asset)) => {
				select! {
					next = status.next() => {
						current = next.clone();
						continue;
					},
					_ = ctx.wait(PATIENCE) => {},
				}
				Some(format!("Preparing {asset}…"))
			}
			(None, None, None) => None,
		};
		let open = text.is_some();
		if let Some(text) = text {
			label.update_text(|t| t.content(text)).await;
		}
		pill.show(open).await;
		if let (None, Some(_), _) = &current {
			select! {
				next = status.next() => {
					current = next.clone();
					continue;
				},
				_ = ctx.wait(SPEED_SHOWN) => {},
			}
			ctx.with(|shell: &mut Shell| shell.fly_speed = None).await;
		}
		current = status.next().await.clone();
	}
}

/// Says that the camera flies at `speed`, in meters per second, with two significant digits at least.
fn speed_label(speed: f32) -> String {
	let decimals = if speed < 1.0 {
		2
	} else if speed < 10.0 {
		1
	} else {
		0
	};
	format!("Camera speed {speed:.decimals$} m/s")
}

/// The `Pill` struct is a bar of glass over the window's bottom that arrives and leaves as the palette does.
struct Pill {
	/// The bar, for its owner to declare what it shows in.
	element: EvaluationContext<Shell>,
	/// How much of it shows, which the engine animates.
	shown: AnimationHandle<Shell, f32, Easing>,
}

impl Pill {
	/// Declares the hidden pill `key`, centered `bottom` units above the window's bottom edge.
	async fn declare(ctx: &mut EvaluationContext<Shell>, key: &'static str, bottom: f32) -> Self {
		let element = kit::glass(ctx, key, |c| {
			c.position(Position::anchored(Anchor::Center(0.0), Anchor::End(bottom)))
				.width(Sizing::fit())
				.height(HEIGHT.into())
				.padding(PADDING, 0.0)
				.opacity(0.0)
				.transform(look(0.0, Edge::Bottom))
				// It only shows things, so presses pass through it, hidden or not.
				.hit_testable(false)
				.flow(flow::centered_row_with_gap(HINT_GAP))
		})
		.await;
		let id = element.id();
		let shown = ctx
			.animation(drawer::shown(0.0), move |frame, v| {
				frame.update_container(id, |c| c.opacity(v.current).transform(look(v.current, Edge::Bottom)))
			})
			.await;
		Self { element, shown }
	}

	/// Brings the pill in or takes it out, from wherever it stands. What it holds stays in it while it leaves.
	async fn show(&self, open: bool) {
		self.shown
			.update(|shown| drawer::head(shown, open, palette::ENTER, palette::EXIT))
			.await;
	}
}

/// Declares `binding` as hint `index` in `bar`: its keycaps, then what it does. Returns the hint's row.
async fn declare(bar: &mut EvaluationContext<Shell>, index: usize, binding: &Binding) -> EvaluationContext<Shell> {
	let mut row = bar
		.element(("hint", index))
		.container(|c| c.size(Sizing::fit()).flow(flow::centered_row_with_gap(LABEL_GAP)))
		.await;
	keys(&mut row, binding).await;
	row.element("label")
		.text(binding.label, |t| t.font_size(LABEL_SIZE).style([solid(GLASS_MUTED)]))
		.await;
	row
}

/// Declares the keycaps of `binding` in `row`.
pub(super) async fn keys(row: &mut EvaluationContext<Shell>, binding: &Binding) {
	let mut keys = row
		.element("keys")
		.container(|c| c.size(Sizing::fit()).clip(false).flow(flow::centered_row_with_gap(CAP_GAP)))
		.await;
	for (index, key) in binding.key_labels().enumerate() {
		kit::keycap(&mut keys, ("key", index), key, CAP_HEIGHT, KEY_SIZE).await;
	}
}

#[cfg(test)]
mod tests {
	use std::time::Instant;

	use super::*;
	use crate::editor::interaction::bindings::Key;
	use crate::ui::{Engine, Size};

	fn frame(engine: &mut Engine<Shell>) {
		engine.evaluate(Size::new(800, 600), &bumpalo::Bump::new());
	}

	#[test]
	fn the_bar_waits_on_one_timer_while_the_user_is_partway_and_on_nothing_otherwise() {
		let mut engine = Engine::with_context(Shell::new(Size::new(800, 600), crate::editor::views::icons::defaults()));
		engine.mount(async |ctx| hint_bar(ctx).await);
		frame(&mut engine);
		assert_eq!(engine.next_tick(), None, "an idle bar asked for a tick");

		engine.ctx_mut().held = Held::of(&[Key::Cmd]);
		frame(&mut engine);
		let deadline = engine.next_tick().expect("a held modifier started no hesitation wait");
		assert!(
			deadline > Instant::now() + HESITATION / 2,
			"the bar asked for frames instead of waiting for the hesitation"
		);

		engine.ctx_mut().held = Held::default();
		frame(&mut engine);
		assert_eq!(engine.next_tick(), None, "letting go of the modifier left the wait running");
	}

	#[test]
	fn the_cameras_speed_shows_while_it_changes_and_then_leaves() {
		let mut engine = Engine::with_context(Shell::new(Size::new(800, 600), crate::editor::views::icons::defaults()));
		engine.mount(async |ctx| status(ctx).await);
		frame(&mut engine);
		for (speed, text) in [(21.7, "Camera speed 22 m/s"), (0.339, "Camera speed 0.34 m/s")] {
			engine.ctx_mut().fly_speed = Some(speed);
			frame(&mut engine);
			frame(&mut engine);
			assert!(
				engine.render().texts().any(|shown| shown.content == text),
				"{text} isn't shown"
			);
		}
		std::thread::sleep(SPEED_SHOWN + Duration::from_millis(20));
		frame(&mut engine);
		frame(&mut engine);
		assert_eq!(engine.ctx().fly_speed, None, "it stays until the next scroll");
	}

	/// The bar's hints arrive over several frames, stay while it leaves, and ask for no frames once it's at rest.
	#[test]
	fn the_bar_moves_in_and_out_and_then_rests() {
		use crate::simulation::time::MediaTime;

		let mut engine = Engine::with_context(Shell::new(Size::new(800, 600), crate::editor::views::icons::defaults()));
		engine.ctx_mut().layers.push(crate::editor::views::layers::Layer::Scene);
		engine.mount(async |ctx| hint_bar(ctx).await);
		frame(&mut engine);
		// Runs a frame every 16 ms until the bar rests, and returns how opaque it was in each.
		let moves = |engine: &mut Engine<Shell>| {
			let mut opacities = Vec::new();
			for _ in 0..60 {
				engine.advance_clock(MediaTime::from_millis(16));
				frame(engine);
				opacities.push(engine.render().elements().map(|element| element.placement.opacity).fold(0.0, f32::max));
				if engine.next_tick().is_none() {
					break;
				}
			}
			opacities
		};
		engine.ctx_mut().held = Held::of(&[Key::Cmd]);
		frame(&mut engine);
		std::thread::sleep(HESITATION + Duration::from_millis(20));
		let arriving = moves(&mut engine);
		assert!(arriving.iter().any(|opacity| (0.01..0.99).contains(opacity)), "it popped in: {arriving:?}");
		assert_eq!(arriving.last(), Some(&1.0));

		engine.ctx_mut().held = Held::default();
		let leaving = moves(&mut engine);
		assert!(leaving.iter().any(|opacity| (0.01..0.99).contains(opacity)), "it popped out: {leaving:?}");
		assert_eq!(leaving.last(), Some(&0.0));
		assert_eq!(engine.next_tick(), None, "a hidden bar asked for frames");
	}
}
