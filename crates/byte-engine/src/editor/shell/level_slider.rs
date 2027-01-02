//! The detail level slider a mesh window shows at its top, centered over the room between its drawers: a domed knob in
//! a channel, over one stop for **Auto**, one for each of the mesh's detail levels, and one for the impostor or
//! billboard that takes over from them, when it has one. Its name stands at its left, as the gizmo toolbar's does.
//!
//! The knob follows a drag, and the mesh changes level as it passes each stop; let go, or click a stop, and it glides
//! to the nearest one on the editor's curve, lifted while held. The slider only reports the level, through
//! [`Shell::detail_level`]; the editor gives it to the stage, which draws the mesh at it. See
//! [`crate::rendering::Camera::with_detail_level`].

use resource_management::processing::processors::impostor::IMPOSTOR_FRAGMENT;
use resource_management::resources::geometry::mesh::Mesh;

use super::{Shell, open_room};
use crate::editor::kit;
use crate::rendering::DetailLevel;
use crate::ui::layout::engine::EvaluationContext;
use crate::utils::r#async::select;

/// The slider's gap from the window's top.
const TOP: f32 = 12.0;

/// The slider's stops for `mesh`, each with its label and what it draws: **Auto**, by distance, then each level from 0,
/// then what takes over from them, if anything does.
pub(super) fn stops(mesh: &Mesh) -> Vec<(String, Option<DetailLevel>)> {
	let levels = (0..u32::from(mesh.level_count())).map(|level| (level.to_string(), Some(DetailLevel::Level(level))));
	let takeover = mesh.primitives().find(|primitive| primitive.takes_over()).map(|primitive| {
		// An impostor's proxy box draws with the variant its bake stores beside the mesh.
		let name = match mesh.material(primitive).id().as_str().rsplit_once('#') {
			Some((_, IMPOSTOR_FRAGMENT)) => "Impostor",
			_ => "Billboard",
		};
		(name.to_owned(), Some(DetailLevel::Takeover))
	});
	std::iter::once(("Auto".to_owned(), None))
		.chain(levels)
		.chain(takeover)
		.collect()
}

/// The stop that draws `level`, or the coarsest level's for a pick kept from a mesh that had more to choose between.
fn chosen_stop(stops: &[(String, Option<DetailLevel>)], level: Option<DetailLevel>) -> usize {
	let coarsest = || {
		stops
			.iter()
			.rposition(|(_, stop)| matches!(stop, Some(DetailLevel::Level(_))))
	};
	stops
		.iter()
		.position(|(_, stop)| *stop == level)
		.or_else(coarsest)
		.unwrap_or(0)
}

/// Shows the slider, over `stops`, until the view that declared it removes it.
pub(super) async fn level_slider(ctx: &mut EvaluationContext<Shell>, stops: &[(String, Option<DetailLevel>)]) {
	let count = stops.len();
	let width = kit::StepSlider::<Shell>::width(count);
	let chosen = chosen_stop(stops, ctx.with(|shell: &mut Shell| shell.detail_level).await);
	let mut slider = kit::StepSlider::declare(
		ctx,
		"pill",
		"LOD",
		count,
		|index| stops[index].0.clone(),
		chosen,
		|c| c.absolute_position(0.0, TOP).label("Detail level"),
	)
	.await;
	// The slider's left edge as last drawn.
	let mut drawn_left = None;
	// The slider stands centered in the room the drawers leave, which follows the window and the drawers.
	let mut room = ctx.proactive(|shell: &Shell| (shell.viewport, shell.drawer_shown, shell.drawers));
	loop {
		let level = stops[slider.stop().await].1;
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

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_pick_the_mesh_no_longer_has_stands_at_its_coarsest_level() {
		let level = |level: u32| (level.to_string(), Some(DetailLevel::Level(level)));
		let mut stops = vec![("Auto".to_owned(), None), level(0), level(1)];
		assert_eq!(chosen_stop(&stops, None), 0);
		assert_eq!(chosen_stop(&stops, Some(DetailLevel::Level(0))), 1);
		assert_eq!(chosen_stop(&stops, Some(DetailLevel::Takeover)), 2);

		stops.push(("Impostor".to_owned(), Some(DetailLevel::Takeover)));
		assert_eq!(chosen_stop(&stops, Some(DetailLevel::Takeover)), 3);
		assert_eq!(chosen_stop(&stops, Some(DetailLevel::Level(7))), 2);
	}
}
