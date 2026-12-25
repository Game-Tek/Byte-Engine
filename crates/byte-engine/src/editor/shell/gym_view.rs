//! The gym's panel: a large panel over the scene that shows the gym the editor flies through, under a header that
//! names the gym and holds the Place button.
//!
//! The panel only shows; the editor flies the gym's camera, picks where a click lands, and hands the panel the image
//! the gym is drawn into through [`Shell::gym_image`]. The Place button stays off until something is picked, then turns
//! green and asks the editor to carry the pick into the scene through [`Shell::place_gym`], as Enter does. Its place
//! comes from [`gym::panel`] and [`gym::picture`], which the editor maps clicks with too. See [`crate::editor::gym`].

use super::Shell;
use crate::editor::kit;
use crate::editor::kit::theme::{CONTROL_CORNER, CORNER, SQUIRCLE, TEXT, panel, solid};
use crate::editor::gym;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::flow;
use crate::utils::r#async::select;

/// The Place button's width, enough for a picked asset's name.
const PLACE_WIDTH: f32 = 200.0;

/// Shows the gym's panel while a gym is the top layer, declaring it again when the window resizes.
pub(super) async fn gym_view(ctx: &mut EvaluationContext<Shell>) {
	loop {
		// Waiting on the layer reads it only when the shell changed, so a closed view asks for no frames.
		let mut open = ctx.proactive(|shell: &Shell| shell.layers.gym().is_some());
		while !*open.next().await {}
		let mut frame = gym_panel(ctx).await;
		frame.remove().await;
	}
}

/// Declares the panel, its header, and its picture, and keeps the Place button and the picture current until the gym
/// closes or the window resizes, then returns the panel for removal.
async fn gym_panel(ctx: &mut EvaluationContext<Shell>) -> EvaluationContext<Shell> {
	let size = ctx.with(|shell: &mut Shell| shell.viewport).await;
	let viewport = [size.x(), size.y()];
	let [x, y, width, height] = gym::panel(viewport);
	let [.., picture_width, picture_height] = gym::picture(viewport);
	let file = ctx
		.with(|shell: &mut Shell| shell.layers.gym().map(|gym| gym.file().to_owned()))
		.await
		.unwrap_or_default();
	let mut frame = ctx
		.element("frame")
		.container(|c| {
			c.absolute_position(x, y)
				.width(width.into())
				.height(height.into())
				.padding(gym::INSET, gym::INSET)
				.flow(flow::column_with_gap(gym::INSET as u32))
				.corner_radius(CORNER)
				.corner_exponent(SQUIRCLE)
				.clip(true)
				.style(panel())
		})
		.await;
	let inner = width - 2.0 * gym::INSET;
	let mut header = frame
		.element("header")
		.container(|c| c.width(inner.into()).height(gym::CAPTION.into()).flow(flow::centered_row))
		.await;
	header
		.element("caption")
		.container(|c| {
			c.width((inner - PLACE_WIDTH).into())
				.height(gym::CAPTION.into())
				.padding(4.0, 0.0)
				.flow(flow::centered_row)
		})
		.await
		.element("text")
		.text(&file, |t| t.font_size(13.0).style([solid(TEXT)]))
		.await;
	let mut place = kit::Button::declare(&mut header, "place", kit::Look::Accent, kit::Face::Label("Select an object"), |c| {
		c.width(PLACE_WIDTH.into()).height(gym::CAPTION.into())
	})
	.await;
	place.set_on(false).await;
	let mut picture = frame
		.element("picture")
		.container(|c| {
			c.width(picture_width.into())
				.height(picture_height.into())
				.corner_radius(CONTROL_CORNER)
				.corner_exponent(SQUIRCLE)
				.clip(true)
		})
		.await;
	let mut shown_pick = None;
	let mut shown_image = None;
	let mut state = ctx.proactive(|shell: &Shell| {
		let gym = shell.layers.gym()?;
		let picked = gym.picked_name();
		Some((picked, shell.gym_image, shell.viewport))
	});
	loop {
		// An off button takes the click, so it doesn't pick behind it, but places nothing.
		select! {
			_ = place.clicked() => ctx.with(|shell: &mut Shell| shell.queue(super::ShellAction::PlaceGym)).await,
			_ = state.next() => {},
		}
		// Another branch can win before the first read resolves; the next pass shows the state then.
		let Some(latest) = state.latest().cloned() else {
			continue;
		};
		let Some((picked, image, now)) = latest else {
			break;
		};
		if now != size {
			break;
		}
		if picked != shown_pick {
			place.set_on(picked.is_some()).await;
			let text = match &picked {
				Some(name) => format!("Place {name}"),
				None => "Select an object".to_owned(),
			};
			place.set_label(&text).await;
			shown_pick = picked;
		}
		if let Some(image) = image
			&& shown_image != Some(image)
		{
			// Declaring the image again under its key replaces the picture when the renderer names a new one.
			picture
				.element("image")
				.image(picture_width as u32, picture_height as u32, image, |i| i)
				.await;
			shown_image = Some(image);
		}
	}
	frame
}

