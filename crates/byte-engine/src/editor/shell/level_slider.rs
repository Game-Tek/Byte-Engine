//! The detail level slider a mesh window shows at its top, centered over the room between its drawers: a domed knob in
//! a channel, over one stop for **Auto** and one for each of the mesh's detail levels.
//!
//! The knob follows a drag, and the mesh changes level as it passes each stop; let go, or click a stop, and it glides
//! to the nearest one on the editor's curve, lifted while held. The slider only reports the level, through
//! [`Shell::detail_level`]; the editor gives it to the stage, which draws the mesh at it. See
//! [`crate::editor::views::preview::Stage::show_level`].

use super::{Shell, open_room};
use crate::editor::kit;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::Context;
use crate::utils::r#async::select;

/// The slider's gap from the window's top.
const TOP: f32 = 12.0;

/// The detail level stop `index` draws: none, by distance, for the first, **Auto**, then each level from 0.
fn stop_level(index: usize) -> Option<u32> {
	index.checked_sub(1).map(|level| level as u32)
}

/// Shows the slider, over **Auto** and `levels` detail levels, until the view that declared it removes it.
pub(super) async fn level_slider(ctx: &mut EvaluationContext<Shell>, levels: usize) {
	let count = levels + 1;
	let width = kit::StepSlider::<Shell>::width(count);
	// A level kept from a mesh with more levels than this one shows as its coarsest.
	let chosen = ctx
		.with(|shell: &mut Shell| shell.detail_level.map_or(0, |level| level as usize + 1))
		.await
		.min(count - 1);
	let label = |index: usize| match index {
		0 => "Auto".to_owned(),
		index => (index - 1).to_string(),
	};
	let mut slider = kit::StepSlider::declare(ctx, "pill", count, label, chosen, |c| {
		c.absolute_position(0.0, TOP).label("Detail level")
	})
	.await;
	// The slider's left edge as last drawn.
	let mut drawn_left = None;
	// The slider stands centered in the room the drawers leave, which follows the window and the drawers.
	let mut room = ctx.proactive(|shell: &Shell| (shell.viewport, shell.drawer_shown, shell.drawers));
	loop {
		let level = stop_level(slider.stop().await);
		let (viewport, room_now) = ctx
			.with(move |shell: &mut Shell| {
				shell.detail_level = level;
				(
					shell.viewport,
					open_room(shell.viewport.x(), shell.drawer_shown, shell.drawers),
				)
			})
			.await;
		let left = ((room_now[0] + room_now[1] - width) * 0.5).clamp(0.0, (viewport.x() - width).max(0.0));
		if drawn_left != Some(left) {
			drawn_left = Some(left);
			slider.pill.update_container(|c| c.absolute_position(left, TOP)).await;
		}
		select! {
			_ = room.next() => {},
			_ = slider.input() => {},
		}
	}
}
