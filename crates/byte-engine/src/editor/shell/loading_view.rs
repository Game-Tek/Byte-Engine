//! What the editor says in the place an asset is about to show in: a spinner over what's on its way, or how that ended.
//!
//! The palette shows it between the questions of an import and a mesh's window until its mesh is read, in the same place
//! and size, so the window takes over from the palette without a seam. Both read [`Layers::loading`].
//!
//! Before that, while files are dragged over the window, it says what a drop does, from [`Shell::dropping`]. The drop only
//! changes the words, so the palette goes on from the one to the other as a single panel.
//!
//! [`Layers::loading`]: crate::editor::views::layers::Layers::loading

use std::f32::consts::TAU;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use super::Shell;
use super::resource_panels::base;
use crate::editor::kit;
use crate::editor::kit::theme::{ACCENT, ACCENT_LIGHT, DANGER, TEXT, TextRole, hex, solid};
use crate::editor::views::icons;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::{Geometry, Sector, Sizing, Transform, flow};
use crate::utils::r#async::select;

/// The side of the square the spinner turns in.
pub(super) const SPINNER: f32 = 36.0;
/// The side of the icon that stands in the spinner's place while files are dragged over the window.
const ICON: f32 = 56.0;
/// The room between the spinner or the icon and the words.
const GAP: f32 = 14.0;
/// How long a wait lasts before anything says so. What answers sooner goes straight to what comes next, since words that
/// only flash by read as a glitch.
pub(super) const GRACE: Duration = Duration::from_millis(100);
/// How long the spinner takes to turn around, in seconds.
const TURN: f64 = 0.9;
/// The widest a line gets before it wraps, for the reasons a bake can fail, which take several.
const LINE: f32 = 460.0;

/// Fills a window that opened before its asset was ready, until the asset takes its place.
pub(super) async fn loading_view(ctx: &mut EvaluationContext<Shell>) {
	loop {
		// What a palette waits for, it says itself, over what the window shows.
		let mut open = ctx.proactive(|shell: &Shell| {
			let loading = shell.layers.loading().filter(|_| shell.layers.import().is_none());
			loading.map(|_| shell.viewport)
		});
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

/// The `Dropping` struct is what the palette says about the files dragged over the window.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Dropping {
	pub(crate) title: String,
	pub(crate) detail: String,
	/// Whether dropping them adds something.
	pub(crate) taken: bool,
	/// The material whose card takes them, and where that is in the window, or `None` when the whole window does.
	pub(crate) card: Option<(String, Geometry)>,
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
	let mut picture = column
		.element("picture")
		.container(|c| c.width(ICON.into()).height((ICON + GAP).into()))
		.await;
	let (mut spinner, mut arc) = spinner(&mut picture, (ICON - SPINNER) * 0.5).await;
	let mut icon = picture
		.element("icon")
		.container(|c| {
			c.absolute_position(0.0, 0.0)
				.width(ICON.into())
				.height(ICON.into())
				.opacity(0.0)
		})
		.await;
	// The built-in one, in the editor's own green: an icon the game brings may be too dark to see on the glass.
	let mark = icons::own(icons::PLACE_MESH);
	kit::badge(&mut icon, &mark, ICON, [ACCENT_LIGHT, ACCENT]).await;
	let mut title = kit::label(&mut column, "title", "", TextRole::Headline).await;
	column.element("gap").container(|c| c.width(1.into()).height(8.into())).await;
	let mut detail = kit::label(&mut column, "detail", "", TextRole::Label).await;

	let mut state = ctx.proactive(|shell: &Shell| (shell.dropping.clone(), shell.layers.loading()));
	let mut busy = true;
	let mut dropping = false;
	loop {
		let now = state.latest().cloned().unwrap_or_default();
		if dropping && now.0.is_none() {
			// The files were just dropped, or taken away. Reading them is often done before it could be said.
			select! {
				_ = state.next() => continue,
				_ = ctx.wait(GRACE) => {},
			}
		}
		let says = match now {
			(Some(drop), _) => {
				(dropping, busy) = (true, false);
				Some((drop.title, drop.detail, if drop.taken { TEXT } else { DANGER }))
			}
			(None, Some(now)) => {
				(dropping, busy) = (false, now.busy);
				Some((now.title, now.detail, TEXT))
			}
			(None, None) => None,
		};
		if let Some((says, more, color)) = says {
			title.update_text(|t| t.content(says).style([solid(color)])).await;
			// A short line stays centered, which one that may wrap doesn't, since it takes the whole width.
			detail.update_text(|t| t.content(more).wrap(!busy && !dropping)).await;
			let seen = |shows: bool| if shows { 1.0 } else { 0.0 };
			picture
				.update_container(|c| c.height(if busy || dropping { ICON + GAP } else { 0.0 }.into()))
				.await;
			spinner.update_container(|c| c.opacity(seen(busy))).await;
			icon.update_container(|c| c.opacity(seen(dropping))).await;
		}
		if !busy {
			state.next().await;
			continue;
		}
		select! {
			_ = state.next() => {},
			_ = ctx.render() => turn(&mut arc).await,
		}
	}
}

/// Declares the spinner, `inset` units into `parent`. Returns it and the arc that [`turn`] turns each frame.
pub(super) async fn spinner(
	parent: &mut EvaluationContext<Shell>,
	inset: f32,
) -> (EvaluationContext<Shell>, EvaluationContext<Shell>) {
	let mut spinner = parent
		.element("spinner")
		.container(|c| {
			c.absolute_position(inset, inset)
				.width(SPINNER.into())
				.height(SPINNER.into())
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
	let arc = spinner
		.element("arc")
		.container(|c| {
			c.absolute_position(0.0, 0.0)
				.width(SPINNER.into())
				.height(SPINNER.into())
				.sector(Sector::new(-TAU * 0.25, TAU * 0.3, 0.82))
				.style([solid(ACCENT)])
		})
		.await;
	(spinner, arc)
}

/// Turns a spinner's `arc` to where it stands now. The wall clock turns every spinner alike, so one that takes over from
/// another goes on where that was.
pub(super) async fn turn(arc: &mut EvaluationContext<Shell>) {
	let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs_f64();
	let angle = (now / TURN).fract() as f32 * TAU;
	arc.update_container(|c| c.transform(Transform::identity().rotate(angle)))
		.await;
}
