//! The kit's physical controls: a switch and a stepped slider, each a knob of white glass that slides along a track.

use std::fmt::Display;

use super::surfaces::{NAME_WIDTH, bar_name, glass};
use super::theme::{ACCENT, ACCENT_RGB, MUTED, channel, darker, hex, knob, solid, top_highlight, track, vertical};
use crate::editor::views::drawer::arriving;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::primitive::Events;
use crate::ui::{
	Animation, AnimationHandle, ConcreteLayer, Container, ElementKey,
	Easing, Setup, Transform, flow,
};
use crate::utils::r#async::{FusedFuture, FutureExt as _, select};

/// A switch's width and height.
pub(crate) const SWITCH: [f32; 2] = [40.0, 20.0];
/// The width of a switch's knob, a pill lying along the track.
const SWITCH_KNOB: f32 = 23.0;
/// How much larger the knob shows while it's pressed.
const SWELL: f32 = 0.14;
/// The gap between a switch's knob and the edge of its track.
const KNOB_GAP: f32 = 2.0;
/// How long a switch's knob takes to slide across, in seconds.
const SLIDE: f32 = 0.24;

/// The `Switch` struct is a control for a setting that's on or off, such as a texture's mipmaps: a pill
/// with a knob of white glass that slides across it, filling it with the accent while the setting is on. The knob swells
/// and clears while it's pressed.
pub(crate) struct Switch<C: 'static> {
	track: EvaluationContext<C>,
	/// Where the knob stands, from 0 off to 1 on, which the engine slides.
	motion: AnimationHandle<C, f32, Easing>,
	/// How far the knob is pressed, from 0 to 1.
	press: AnimationHandle<C, f32, Easing>,
	/// Whether the knob was placed, so it starts on its side instead of sliding there.
	placed: bool,
}

impl<C: 'static> Switch<C> {
	/// Declares a switch under `parent`, off; `setup` places it.
	pub(crate) async fn declare(parent: &mut EvaluationContext<C>, key: impl Into<ElementKey>, setup: impl Setup<Container>) -> Self {
		let height = SWITCH[1] - KNOB_GAP * 2.0;
		let travel = SWITCH[0] - SWITCH_KNOB - KNOB_GAP * 2.0;
		let mut element = parent
			.element(key)
			.container(move |c| {
				setup(
					c.width(SWITCH[0].into())
						.height(SWITCH[1].into())
						.corner_radius(SWITCH[1] * 0.5)
						.hit_testable(true)
						// The caller names the setting in `setup`.
						.role(crate::ui::Role::Switch)
						.toggled(false)
						.pointer(crate::rendering::Pointer::Hand)
						.style(track(0.0)),
				)
			})
			.await;
		let handle = element
			.element("knob")
			.container(|c| {
				c.absolute_position(KNOB_GAP, KNOB_GAP)
					.width(SWITCH_KNOB.into())
					.height(height.into())
					.corner_radius(height * 0.5)
					.style(knob(0.0))
			})
			.await;
		let (track_id, handle_id) = (element.id(), handle.id());
		let motion = parent
			.animation(Animation::new(0.0, arriving(SLIDE)), move |frame, v| {
				frame.update_container(track_id, |c| c.style(track(v.current)));
				frame.update_container(handle_id, |c| c.absolute_position(KNOB_GAP + travel * v.current, KNOB_GAP));
			})
			.await;
		let press = parent
			.animation(Animation::new(0.0, arriving(SLIDE)), move |frame, v| {
				frame.update_container(handle_id, |c| {
					c.style(knob(v.current)).transform(Transform::identity().scale(1.0 + SWELL * v.current))
				})
			})
			.await;
		Self {
			track: element,
			motion,
			press,
			placed: false,
		}
	}

	/// Waits for the next click, which asks to turn the setting over.
	pub(crate) fn clicked(&mut self) -> impl FusedFuture<Output = ()> + '_ {
		async move {
			loop {
				let pressed = self.press.target().await > 0.0;
				select! {
					_ = self.track.on(Events::Actuated) => {
						self.press.set_target(0.0).await;
						return;
					},
					pressed = self.track.press_change(pressed) => {
						self.press.set_target(if pressed { 1.0 } else { 0.0 }).await;
					},
				}
			}
		}
		.fuse()
	}

	/// Shows the setting `on`: the first time in place, then sliding from wherever the knob stands.
	pub(crate) async fn set_on(&mut self, on: bool) {
		let target = if on { 1.0 } else { 0.0 };
		self.track.update_container(|c| c.toggled(on)).await;
		if self.placed {
			self.motion.set_target(target).await;
		} else {
			self.motion.snap(target).await;
			self.placed = true;
		}
	}
}

/// The distance between two stops of a [`StepSlider`], which is also the width of each stop's label.
const STOP_SPACING: f32 = 46.0;
/// The room left of the first stop's label, past the slider's name, and right of the last's.
const SIDE: f32 = 10.0;
/// A stepped slider's height.
const HEIGHT: f32 = 50.0;
/// The channel's height and its top, inside the slider.
const TRACK_HEIGHT: f32 = 6.0;
const TRACK_TOP: f32 = 15.0;
/// The knob's size, and how much larger it shows while held.
const KNOB: f32 = 18.0;
const LIFT: f32 = 0.18;
/// The top of the stops' labels, inside the slider, and their height.
const LABEL_TOP: f32 = 29.0;
const LABEL_HEIGHT: f32 = 14.0;
/// The size of the dot that marks each stop in the channel.
const TICK: f32 = 4.0;
/// How long the knob takes to glide to a stop, and to lift or set down, in seconds.
const GLIDE: f32 = 0.2;

/// Where stop `index` stands from the slider's left edge.
fn stop_x(index: usize) -> f32 {
	NAME_WIDTH + SIDE + STOP_SPACING * (index as f32 + 0.5)
}

/// The stop nearest `x`, from the slider's left edge, among `count`.
fn nearest_stop(x: f32, count: usize) -> usize {
	(((x - NAME_WIDTH - SIDE) / STOP_SPACING - 0.5).round().max(0.0) as usize).min(count.saturating_sub(1))
}

/// The `StepSlider` struct is a control that picks one of a few labelled stops, such as a mesh's detail level: a pill
/// with its name at its left, and a knob of white glass in a channel over the stops.
///
/// The knob follows a drag, and glides to the nearest stop when let go or when a stop is clicked, lifted while held.
/// The owner places the pill through [`Self::pill`], waits on [`Self::input`], and reads the picked stop with
/// [`Self::stop`].
pub(crate) struct StepSlider<C: 'static> {
	/// The pill the slider is drawn on, which the owner places.
	pub(crate) pill: EvaluationContext<C>,
	labels: Vec<EvaluationContext<C>>,
	/// Where the knob stands, gliding toward a stop, which places the knob and fills the channel up to it.
	motion: AnimationHandle<C, f32, Easing>,
	/// How far the knob is lifted, from 0 resting to 1 held.
	lift: AnimationHandle<C, f32, Easing>,
	/// Where a drag holds the knob, while one does.
	dragged: Option<f32>,
	/// Where the pointer pressed, from the pill's left edge.
	grabbed_at: f32,
	/// The stop whose label is lit.
	lit: usize,
	/// Each stop's label, which a screen reader reads as the slider's value while the stop is lit.
	names: Vec<String>,
}

impl<C: 'static> StepSlider<C> {
	/// The width of a slider with `count` stops.
	pub(crate) fn width(count: usize) -> f32 {
		NAME_WIDTH + SIDE * 2.0 + STOP_SPACING * count as f32
	}

	/// Declares a slider called `name` under `parent` with `count` stops, at least one, labelled by `label`, standing at `chosen`;
	/// `setup` places the pill.
	pub(crate) async fn declare<L: Display>(
		parent: &mut EvaluationContext<C>,
		key: impl Into<ElementKey>,
		name: &str,
		count: usize,
		label: impl Fn(usize) -> L,
		chosen: usize,
		setup: impl Setup<Container>,
	) -> Self {
		let width = Self::width(count);
		let names: Vec<String> = (0..count).map(|index| label(index).to_string()).collect();
		let value = names[chosen].clone();
		// The slider takes presses, so a drag on it never reaches what's behind it.
		let mut pill = glass(parent, key, move |c| {
			// The caller names what the stops pick in `setup`.
			setup(
				c.width(width.into())
					.height(HEIGHT.into())
					.clip(true)
					.draggable(true)
					.role(crate::ui::Role::Slider)
					.value(value),
			)
		})
		.await;
		bar_name(&mut pill, name).await;
		let (first, last) = (stop_x(0), stop_x(count - 1));
		let mut track = pill
			.element("track")
			.container(|c| {
				c.absolute_position(first - TRACK_HEIGHT * 0.5, TRACK_TOP)
					.width((last - first + TRACK_HEIGHT).into())
					.height(TRACK_HEIGHT.into())
					.corner_radius(TRACK_HEIGHT * 0.5)
					.style(channel(0.0))
			})
			.await;
		// The accent runs from the first stop to the knob, so a picked stop reads as filled in.
		let fill = track
			.element("fill")
			.container(|c| {
				c.absolute_position(0.0, 0.0)
					.width(TRACK_HEIGHT.into())
					.height(TRACK_HEIGHT.into())
					.corner_radius(TRACK_HEIGHT * 0.5)
					.style([
						solid(hex(0x000000, 0.0)),
						ConcreteLayer::default().color(vertical(hex(darker(ACCENT_RGB), 1.0), hex(ACCENT_RGB, 1.0))),
						top_highlight(0.12),
					])
			})
			.await;
		let center_y = TRACK_TOP + TRACK_HEIGHT * 0.5;
		let mut labels = Vec::with_capacity(count);
		for index in 0..count {
			pill.element(("tick", index))
				.container(|c| {
					c.absolute_position(stop_x(index) - TICK * 0.5, center_y - TICK * 0.5)
						.width(TICK.into())
						.height(TICK.into())
						.corner_radius(TICK * 0.5)
						.style([solid(hex(0xFFFFFF, 0.22))])
				})
				.await;
			let mut holder = pill
				.element(("label", index))
				.container(|c| {
					c.absolute_position(stop_x(index) - STOP_SPACING * 0.5, LABEL_TOP)
						.width(STOP_SPACING.into())
						.height(LABEL_HEIGHT.into())
						.flow(flow::center)
				})
				.await;
			let color = if index == chosen { ACCENT } else { MUTED };
			labels.push(
				holder
					.element("text")
					.text(&names[index], |t| t.font_size(11.0).style([solid(color)]))
					.await,
			);
		}
		let handle = pill
			.element("knob")
			.container(|c| {
				c.absolute_position(stop_x(chosen) - KNOB * 0.5, center_y - KNOB * 0.5)
					.width(KNOB.into())
					.height(KNOB.into())
					.corner_radius(KNOB * 0.5)
					.style(knob(0.0))
			})
			.await;
		// The engine moves the knob, the fill, and the lift while they glide.
		let (knob_id, fill_id) = (handle.id(), fill.id());
		let motion = parent
			.animation(Animation::new(first, arriving(GLIDE)), move |frame, v| {
				frame.update_container(knob_id, |c| {
					c.absolute_position(v.current - KNOB * 0.5, center_y - KNOB * 0.5)
				});
				frame.update_container(fill_id, |c| c.width((v.current - first + TRACK_HEIGHT).into()));
			})
			.await;
		// It starts at the first stop and snaps to the chosen one, so the first frame also sizes the fill.
		motion.snap(stop_x(chosen)).await;
		let lift = parent
			.animation(Animation::new(0.0, arriving(GLIDE)), move |frame, v| {
				frame.update_container(knob_id, |c| c.style(knob(v.current)).transform(Transform::identity().scale(1.0 + LIFT * v.current)))
			})
			.await;
		Self {
			pill,
			labels,
			motion,
			lift,
			dragged: None,
			grabbed_at: 0.0,
			lit: chosen,
			names,
		}
	}

	/// The stop the slider picks, which it lights: while dragged, the stop under the knob; otherwise the one it glides
	/// to, so the pick changes once, when the knob is let go, rather than at each stop it passes on the way.
	pub(crate) async fn stop(&mut self) -> usize {
		let target = self.motion.target().await;
		let stop = nearest_stop(self.dragged.unwrap_or(target), self.labels.len());
		if self.lit != stop {
			self.lit = stop;
			for (index, text) in self.labels.iter_mut().enumerate() {
				let color = if index == stop { ACCENT } else { MUTED };
				text.update_text(|t| t.style([solid(color)])).await;
			}
			let value = self.names[stop].clone();
			self.pill.update_container(|c| c.value(value)).await;
		}
		stop
	}

	/// Waits for the pointer to press, drag, or let go of the slider, and moves the knob by it; read [`Self::stop`]
	/// after.
	pub(crate) fn input(&mut self) -> impl FusedFuture<Output = ()> + '_ {
		async move {
			let count = self.labels.len();
			let (first, last) = (stop_x(0), stop_x(count - 1));
			select! {
				_ = self.pill.on(Events::Grabbed) => {
					let pointer = self.pill.pointer().await.position;
					let corner = self.pill.geometry().await.map(|geometry| geometry.logical).map_or(0.0, |geometry| geometry.x());
					self.grabbed_at = pointer.x - corner;
					let at = self.motion.current().await;
					// A press on the knob holds it where it is; a press elsewhere glides it to the nearest stop.
					if (self.grabbed_at - at).abs() > KNOB * 0.5 {
						self.motion.set_target(stop_x(nearest_stop(self.grabbed_at, count))).await;
					}
					self.lift.set_target(1.0).await;
				},
				event = self.pill.on(Events::Dragged) => {
					if let Some(delta) = event.delta {
						let x = (self.grabbed_at + delta.x).clamp(first, last);
						self.dragged = Some(x);
						self.motion.snap(x).await;
					}
				},
				_ = self.pill.on(Events::DragEnded) => {
					if let Some(x) = self.dragged.take() {
						self.motion.snap(x).await;
						self.motion.set_target(stop_x(nearest_stop(x, count))).await;
					}
					self.lift.set_target(0.0).await;
				},
			}
		}
		.fuse()
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_place_snaps_to_the_nearest_stop_within_the_slider() {
		assert_eq!(nearest_stop(stop_x(2) + STOP_SPACING * 0.4, 4), 2);
		assert_eq!(nearest_stop(stop_x(2) + STOP_SPACING * 0.6, 4), 3);
		assert_eq!(nearest_stop(-100.0, 4), 0);
		assert_eq!(nearest_stop(1000.0, 4), 3);
	}

	/// A screen reader reads the lit stop's label as the slider's value, and the new one once a click picks another.
	#[test]
	fn the_slider_reports_its_lit_stop_as_its_value() {
		use crate::simulation::time::MediaTime;
		use crate::ui::accesskit::{Affine, Role};
		use crate::ui::{Engine, Size, UiPoint};

		let size = Size::new(400, 200);
		let allocator = bumpalo::Bump::new();
		let mut engine = Engine::new();
		engine.mount(async |ctx: &mut EvaluationContext<()>| {
			let names = ["Low", "Medium", "High"];
			let mut slider = StepSlider::declare(ctx, "pill", "Level", 3, |index| names[index], 0, |c| c).await;
			loop {
				slider.stop().await;
				slider.input().await;
			}
		});
		let settle = |engine: &mut Engine<()>| {
			for _ in 0..120 {
				engine.advance_clock(MediaTime::from_millis(16));
				engine.evaluate(size, &allocator);
				engine.render();
				if engine.next_tick().is_none() {
					return;
				}
			}
		};
		let value = |engine: &mut Engine<()>| {
			let tree = engine.accessibility_tree(Affine::IDENTITY);
			let slider = tree.nodes.iter().find(|(_, node)| node.role() == Role::Slider).map(|(_, node)| node.clone());
			slider.and_then(|node| node.value().map(str::to_owned))
		};
		settle(&mut engine);
		assert_eq!(value(&mut engine).as_deref(), Some("Low"));

		// The pointer takes normalized window coordinates, -1 to 1 with y up.
		let at = UiPoint::new(stop_x(2) / size.x() * 2.0 - 1.0, 1.0 - TRACK_TOP / size.y() * 2.0);
		engine.pointer_moved(at);
		assert!(engine.pointer_pressed(at), "the slider takes the press");
		settle(&mut engine);
		engine.pointer_released(at);
		settle(&mut engine);
		assert_eq!(value(&mut engine).as_deref(), Some("High"));
	}
}
