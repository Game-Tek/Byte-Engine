//! What the editor says in the place an asset is about to show in: a spinner over what's on its way, or how that ended.
//!
//! The palette shows it between the questions of an import and a mesh's window until its mesh is read, in the same place
//! and size, so the window takes over from the palette without a seam. Both read [`Layers::loading`].
//!
//! [`Layers::loading`]: crate::editor::views::layers::Layers::loading

use std::f32::consts::TAU;
use std::time::{SystemTime, UNIX_EPOCH};

use super::Shell;
use super::resource_panels::base;
use crate::editor::kit;
use crate::editor::kit::theme::{ACCENT, TextRole, hex, solid};
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{Sector, Sizing, Transform, flow};
use crate::utils::r#async::select;

/// The side of the square the spinner turns in.
const SPINNER: f32 = 36.0;
/// How long the spinner takes to turn around, in seconds.
const TURN: f64 = 0.9;
/// The widest a line gets before it wraps, for the reasons a bake can fail, which take several.
const LINE: f32 = 460.0;

/// Fills a window that opened before its asset was ready, until the asset takes its place.
pub(super) async fn loading_view(ctx: &mut EvaluationContext<Shell>) {
	loop {
		let mut open = ctx.proactive(|shell: &Shell| shell.layers.loading().map(|_| shell.viewport));
		let viewport = loop {
			if let Some(viewport) = *open.next().await {
				break viewport;
			}
		};
		let mut mat = base(ctx).await;
		mat.element("loading").component(async |ctx| loading(ctx).await).await;
		// The base takes the window's size as it's declared, so it's declared again for another one.
		while *open.next().await == Some(viewport) {}
		mat.remove().await;
	}
}

/// Declares what's on its way in the middle of its parent, and keeps it up to date. Once nothing is, the last of it
/// stays, for a page that slides out.
pub(super) async fn loading(ctx: &mut EvaluationContext<Shell>) {
	let mut middle = ctx
		.element("middle")
		.container(|c| c.absolute_position(0.0, 0.0).size(Sizing::full()).flow(flow::center))
		.await;
	let mut column = middle
		.element("column")
		.container(|c| c.width(LINE.into()).height(Sizing::fit()).flow(flow::centered_column))
		.await;
	let mut spinner = column
		.element("spinner")
		.container(|c| {
			c.width(SPINNER.into())
				.height((SPINNER + 18.0).into())
				.role(crate::ui::Role::ProgressIndicator)
				.label("Loading")
		})
		.await;
	spinner
		.element("ring")
		.container(|c| {
			c.absolute_position(0.0, 0.0)
				.width(SPINNER.into())
				.height(SPINNER.into())
				.sector(Sector::new(0.0, Sector::FULL_TURN, 0.82))
				.style([solid(hex(0xFFFFFF, 0.1))])
		})
		.await;
	let mut arc = spinner
		.element("arc")
		.container(|c| {
			c.absolute_position(0.0, 0.0)
				.width(SPINNER.into())
				.height(SPINNER.into())
				.sector(Sector::new(-TAU * 0.25, TAU * 0.3, 0.82))
				.style([solid(ACCENT)])
		})
		.await;
	let mut title = kit::label(&mut column, "title", "", TextRole::Headline).await;
	column.element("gap").container(|c| c.width(1.into()).height(8.into())).await;
	let mut detail = kit::label(&mut column, "detail", "", TextRole::Label).await;

	let mut state = ctx.proactive(|shell: &Shell| shell.layers.loading());
	let mut busy = true;
	loop {
		if let Some(Some(now)) = state.latest().cloned() {
			busy = now.busy;
			title.update_text(|t| t.content(now.title)).await;
			// A short line stays centered, which one that may wrap doesn't, since it takes the whole width.
			detail.update_text(|t| t.content(now.detail).wrap(!busy)).await;
			spinner
				.update_container(|c| {
					let height = if busy { SPINNER + 18.0 } else { 0.0 };
					c.height(height.into()).opacity(if busy { 1.0 } else { 0.0 })
				})
				.await;
		}
		if !busy {
			state.next().await;
			continue;
		}
		select! {
			_ = state.next() => {},
			_ = ctx.render() => {
				// The wall clock turns every spinner alike, so the window's goes on where the palette's was.
				let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs_f64();
				let angle = (now / TURN).fract() as f32 * TAU;
				arc.update_container(|c| c.transform(Transform::identity().rotate(angle))).await;
			},
		}
	}
}
