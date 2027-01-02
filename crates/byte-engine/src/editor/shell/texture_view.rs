//! A texture's window: the texture, scaled to fit beside the drawer, fills it, and a drawer on the right, titled with
//! the texture and its size in pixels, holds its image settings.
//!
//! The drawer shows what the texture bakes with: its semantic and color space, which its file name sets, and the
//! settings it takes, as switches and a dropdown for the coverage. Changes wait until the user bakes them, which writes them
//! to the texture's sidecar. A scroll over the picture zooms it; zoomed wider than the room beside the drawer, the drawer
//! slides away, and it comes back once the picture fits again. Both layers are declared each time a texture opens and
//! when the window resizes, and removed when it closes, by Escape or by closing the window.

use resource_management::asset::ResolvedImageSettings;
use resource_management::asset::settings::is_ignored;
use resource_management::processing::processors::image::{Semantic, gamma_from_semantic};
use resource_management::types::Gamma;

use super::resource_panels::{Drawer, Side, base, list};
use super::{Shell, changes_view, docs, fits, open_room, typing};
use crate::editor::kit::{self, Choice};
use crate::editor::kit::theme::{FIELD_HEIGHT, TEXT, VALUE_FONT, solid};
use crate::editor::views::model::{cutoff_choice, parse_cutoff};
use crate::ui::flow;
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::primitive::Events;
use crate::utils::r#async::select;

/// The width of a property's control at the end of its row: a switch, a dropdown, or a value.
const CONTROL_WIDTH: f32 = 110.0;
/// How much one scroll step zooms the picture in, as a factor of its size.
const ZOOM_STEP: f32 = 1.25;
/// The most screen pixels a texel of the texture's source takes, zoomed in all the way.
const MAX_PIXELS_PER_TEXEL: f32 = 8.0;

/// Shows the open texture's layers while a texture is open, declaring them again for each texture that opens and when
/// the window resizes.
pub(super) async fn texture_view(ctx: &mut EvaluationContext<Shell>) {
	loop {
		// Waiting on the layer reads it only when the shell changed, so a closed view asks for no frames.
		let mut open = ctx.proactive(|shell: &Shell| shell.layers.texture().is_some());
		while !*open.next().await {}
		let mut picture = base(ctx).await;
		let drawer = properties_drawer(ctx).await;
		show_texture(ctx, &mut picture, &drawer).await;
		drawer.remove().await;
		picture.remove().await;
	}
}

/// The size, in pixels, a `width` by `height` picture shows at to fill `room` as far as its aspect lets it: as large as
/// fits, larger or smaller than its own size.
fn fitted(width: u32, height: u32, room: [f32; 2]) -> [f32; 2] {
	let (width, height) = (width.max(1) as f32, height.max(1) as f32);
	let scale = (room[0] / width).min(room[1] / height);
	[width * scale, height * scale]
}

/// Shows the open texture in `base`, centered in the room the drawer leaves, zooming it as the pointer scrolls over it
/// and asking the drawer to make room while it's wider than that room, until the texture closes or the window resizes.
async fn show_texture(ctx: &mut EvaluationContext<Shell>, base: &mut EvaluationContext<Shell>, drawer: &Drawer) {
	let (viewport, drawers) = ctx.with(|shell: &mut Shell| (shell.viewport, shell.drawers)).await;
	let (window, height) = (viewport.x(), viewport.y());
	// The picture's pixels are copied into the UI's storage once, as it's declared.
	let (id, source, picture) = ctx
		.with(|shell: &mut Shell| {
			let texture = shell
				.layers
				.texture()
				.expect("The texture shows only while a texture is open.");
			let preview = &texture.preview;
			(
				texture.id.clone(),
				preview.source,
				(preview.width, preview.height, preview.pixels.clone()),
			)
		})
		.await;
	let (picture_width, picture_height, pixels) = picture;
	// Unzoomed, the picture fills the room between the drawers; zoomed in all the way, a source texel takes
	// `MAX_PIXELS_PER_TEXEL` screen pixels.
	let open = open_room(window, 1.0, drawers);
	let fit = fitted(picture_width, picture_height, [open[1] - open[0], height]);
	let most = (MAX_PIXELS_PER_TEXEL * source[0].max(1) as f32 / fit[0]).max(1.0);
	let mut zoom = 1.0f32;
	let mut holder = base
		.element("picture")
		.container(|c| c.absolute_position(0.0, 0.0).width(fit[0].into()).height(fit[1].into()))
		.await;
	let mut image = holder
		.element("image")
		.image(picture_width, picture_height, pixels, |i| {
			i.width(fit[0].into()).height(fit[1].into())
		})
		.await;
	changes_view::cover(base).await;
	let mut placed = None;
	let mut asked = None;
	// The picture shows until the texture closes, another opens, or the window resizes.
	let mut open = ctx.proactive(move |shell: &Shell| {
		shell.layers.texture().is_some_and(|texture| texture.id == id) && shell.viewport == viewport
	});
	loop {
		let size = [fit[0] * zoom, fit[1] * zoom];
		let wanted = fits(size[0], window, drawers);
		if asked != Some(wanted) {
			asked = Some(wanted);
			ctx.with(move |shell: &mut Shell| shell.drawer_open = wanted).await;
		}
		drawer.follow(wanted).await;
		let shown = drawer.slide.shown.current().await;
		// Centered in the room the drawers leave, which widens as they slide away.
		let room = open_room(window, shown, drawers);
		let at = [(room[0] + room[1] - size[0]) * 0.5, (height - size[1]) * 0.5];
		if placed != Some((at, size)) {
			placed = Some((at, size));
			holder
				.update_container(|c| c.absolute_position(at[0], at[1]).width(size[0].into()).height(size[1].into()))
				.await;
			image.update_image(|i| i.width(size[0].into()).height(size[1].into())).await;
		}
		select! {
			open = open.next() => if !*open {
				break;
			},
			event = base.on(Events::Scrolled) => {
				// One step per scroll, as the graph canvas zooms, so a trackpad and a wheel move alike.
				if let Some(delta) = event.delta.filter(|delta| delta.y != 0.0) {
					let factor = if delta.y > 0.0 { ZOOM_STEP } else { 1.0 / ZOOM_STEP };
					zoom = (zoom * factor).clamp(1.0, most);
				}
			},
			// The picture follows the drawer as it slides, and so does what else centers in the room it leaves.
			shown = drawer.slide.shown.moved() => ctx.with(move |shell: &mut Shell| shell.drawer_shown = shown).await,
		}
	}
}

/// The `Property` enum is one row of the texture's properties panel: what its semantic sets, or a setting it takes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Property {
	Semantic,
	ColorSpace,
	Mips,
	Compression,
	Coverage,
	CpuReadable,
}

impl Property {
	/// Every row, in the panel's order: what the file name sets, then the settings.
	const ALL: [Self; 6] = [
		Self::Semantic,
		Self::ColorSpace,
		Self::Mips,
		Self::Compression,
		Self::Coverage,
		Self::CpuReadable,
	];

	fn label(self) -> &'static str {
		match self {
			Self::Semantic => "Semantic",
			Self::ColorSpace => "Color space",
			Self::Mips => "Mips",
			Self::Compression => "Compression",
			Self::Coverage => "Coverage",
			Self::CpuReadable => "CPU readable",
		}
	}

	/// The section of the online docs that defines the row, for [`crate::online_docs_url`].
	fn docs(self) -> &'static str {
		match self {
			Self::Semantic => "reference/assets#semantics-from-file-names",
			Self::ColorSpace => "reference/assets#semantic-defaults",
			Self::Coverage => "reference/assets#coverage",
			Self::Mips | Self::Compression | Self::CpuReadable => "reference/assets#settings",
		}
	}

	/// The switch's state, for a setting that's on or off, or `None` for any other row.
	fn switched(self, settings: &ResolvedImageSettings) -> Option<bool> {
		match self {
			Self::Mips => Some(settings.settings.mips),
			Self::Compression => Some(settings.settings.compression),
			Self::CpuReadable => Some(settings.settings.cpu_readable),
			Self::Semantic | Self::ColorSpace | Self::Coverage => None,
		}
	}

	/// Where the texture's sidecar holds the setting, or `None` for a row the file name sets.
	fn path(self) -> Option<Vec<String>> {
		let key = match self {
			Self::Mips => "mips",
			Self::Compression => "compression",
			Self::Coverage => "coverage",
			Self::CpuReadable => "cpu_readable",
			Self::Semantic | Self::ColorSpace => return None,
		};
		Some(vec!["image".to_owned(), key.to_owned()])
	}

	/// Whether the texture's panel lists the row: its bake ignores some settings of some textures.
	fn listed(self, settings: &ResolvedImageSettings) -> bool {
		// What the file name sets goes with the whole of the settings, which a light profile has none of.
		let path = self.path().unwrap_or_else(|| vec!["image".to_owned()]);
		!is_ignored(settings.ignored, &path)
	}

	/// What a row without a switch shows.
	fn value(self, settings: &ResolvedImageSettings) -> String {
		match self {
			Self::Semantic => semantic_name(settings.semantic).to_owned(),
			Self::ColorSpace => match gamma_from_semantic(settings.semantic) {
				Gamma::SRGB => "sRGB".to_owned(),
				Gamma::Linear => "Linear".to_owned(),
			},
			Self::Coverage => settings
				.settings
				.coverage
				.map_or_else(|| "off".to_owned(), |cutoff| cutoff.to_string()),
			Self::Mips | Self::Compression | Self::CpuReadable => String::new(),
		}
	}
}

/// A semantic's name, as the image settings reference names it.
fn semantic_name(semantic: Semantic) -> &'static str {
	match semantic {
		Semantic::Albedo => "albedo",
		Semantic::Normal => "normal",
		Semantic::Metallic => "metallic",
		Semantic::Roughness => "roughness",
		Semantic::Gloss => "gloss",
		Semantic::Specular => "specular",
		Semantic::Translucency => "translucency",
		Semantic::Sheen => "sheen",
		Semantic::Orm => "occlusion-roughness-metalness",
		Semantic::Rma => "roughness-metalness-occlusion",
		Semantic::MetallicRoughness => "metallic-roughness",
		Semantic::Emissive => "emissive",
		Semantic::Height => "height",
		Semantic::Opacity => "opacity",
		Semantic::Displacement => "displacement",
		Semantic::AO => "ambient occlusion",
		Semantic::Cavity => "cavity",
		Semantic::Other => "other",
	}
}

/// The open texture's settings, if they could be read.
async fn settings(ctx: &mut EvaluationContext<Shell>) -> Option<ResolvedImageSettings> {
	ctx.with(|shell: &mut Shell| shell.layers.texture().and_then(|texture| texture.settings))
		.await
}

/// Declares the drawer of the open texture, titled with its file name and its size in pixels, with a row for each of
/// its image settings.
async fn properties_drawer(ctx: &mut EvaluationContext<Shell>) -> Drawer {
	let (name, size) = ctx
		.with(|shell: &mut Shell| {
			let texture = shell
				.layers
				.texture()
				.expect("The texture's drawer shows only while a texture is open.");
			let name = texture.id.rsplit('/').next().unwrap_or(&texture.id).to_owned();
			let source = texture.preview.source;
			(name, format!("{} × {}", source[0], source[1]))
		})
		.await;
	let mut drawer = Drawer::declare(ctx, Side::Right, &name, &size).await;
	let width = drawer.width;
	let mut list = list(&mut drawer.content, "list", width, 0).await;
	let inner = kit::rows_width(width);
	let settings = settings(ctx).await;
	let listed = |property: &Property| settings.is_none_or(|settings| property.listed(&settings));
	let mut properties = Property::ALL.into_iter().filter(listed).peekable();
	// A light profile takes no settings, so there's nothing to say about saving them either.
	if properties.peek().is_some() {
		let kit::Block { mut rows, .. } = docs::section(&mut list, "texture", "Texture", None, width).await;
		for property in properties {
			rows.element(property.label())
				.component(async move |ctx| property_row(ctx, property, inner).await)
				.await;
		}
		kit::rule(&mut drawer.content, width).await;
		drawer
			.content
			.element("footer")
			.component(async move |ctx| footer(ctx, width).await)
			.await;
	}
	super::model_settings::removal(&mut drawer.content, width).await;
	drawer
}

/// One property's row: its label, and its value, its switch, or, for the coverage, a dropdown.
async fn property_row(ctx: &mut EvaluationContext<Shell>, property: Property, width: f32) {
	let switched = settings(ctx).await.is_some_and(|settings| property.switched(&settings).is_some());
	let height = if switched { kit::SWITCH[1] } else { FIELD_HEIGHT };
	let mut line = docs::labelled_row(ctx, property.label(), property.docs(), [width, height], width - CONTROL_WIDTH).await;
	let mut control = line
		.element("control")
		.container(|c| c.width(CONTROL_WIDTH.into()).height(height.into()))
		.await;
	if switched {
		switch(ctx, &mut control, property).await;
	} else if property == Property::Coverage {
		coverage(ctx, &mut control).await;
	} else {
		value_text(ctx, &mut control, property).await;
	}
}

/// A switch at the end of the row, which a click turns the setting over with.
async fn switch(ctx: &mut EvaluationContext<Shell>, control: &mut EvaluationContext<Shell>, property: Property) {
	let mut switch = kit::Switch::declare(control, "switch", |c| {
		c.absolute_position(CONTROL_WIDTH - kit::SWITCH[0], 0.0)
			.label(property.label())
	})
	.await;
	let mut on = ctx.proactive(move |shell: &Shell| {
		shell
			.layers
			.texture()
			.and_then(|texture| texture.settings)
			.and_then(|settings| property.switched(&settings))
			.unwrap_or(false)
	});
	loop {
		// The click is handled after the wait, which holds the switch.
		let now = select! {
			_ = switch.clicked() => None,
			on = on.next() => Some(*on),
		};
		match now {
			None => {
				ctx.with(move |shell: &mut Shell| {
					let on = shell.layers.texture().and_then(|texture| texture.settings).and_then(|settings| property.switched(&settings));
					if let (Some(on), Some(path)) = (on, property.path()) {
						shell.queue(super::ShellAction::EditSetting((path, Some((!on).into()))));
					}
				})
				.await;
			}
			Some(on) => switch.set_on(on).await,
		}
	}
}

/// The coverage's dropdown: `off`, or a cutoff the user types. A texture has no "per image", since it's the one image.
async fn coverage(ctx: &mut EvaluationContext<Shell>, control: &mut EvaluationContext<Shell>) {
	let label = Property::Coverage.label();
	let mut field = kit::Select::declare(control, "well", CONTROL_WIDTH, true, |c| c.label(label)).await;
	let mut changed = ctx.proactive(|shell: &Shell| shell.layers.texture().and_then(|texture| texture.settings));
	loop {
		let asked = select! {
			_ = changed.next() => None,
			asked = field.asked() => Some(asked),
		};
		let current = changed.latest().copied().flatten();
		let Some(asked) = asked else {
			let text = current.map_or_else(|| "–".to_owned(), |settings| Property::Coverage.value(&settings));
			field.show(&text, TEXT).await;
			continue;
		};
		let cutoff = current.and_then(|settings| settings.settings.coverage);
		field.offer(
			vec![Choice::named("off"), cutoff_choice(cutoff.map(|cutoff| cutoff.to_string()))],
			current.map(|_| usize::from(cutoff.is_some())),
		);
		if let Some((index, typed)) = field.choose(asked, typing).await
			&& let Some(path) = Property::Coverage.path()
		{
			let value = if index == 0 { Some(false.into()) } else { parse_cutoff(&typed) };
			ctx.with(move |shell: &mut Shell| shell.queue(super::ShellAction::EditSetting((path, value)))).await;
		}
	}
}

/// A value the row only shows, as the semantic and the color space, which the file name sets.
async fn value_text(ctx: &mut EvaluationContext<Shell>, control: &mut EvaluationContext<Shell>, property: Property) {
	let mut row = control
		.element("value")
		.container(|c| {
			c.width(CONTROL_WIDTH.into())
				.height(FIELD_HEIGHT.into())
				// In line with the value in the coverage's dropdown.
				.padding(8.0, 0.0)
				.flow(flow::centered_end_row)
		})
		.await;
	let current = settings(ctx).await;
	let text = current.map_or_else(|| "–".to_owned(), |settings| property.value(&settings));
	row.element("text")
		.text(&text, |t| t.font_size(12.0).font(VALUE_FONT).style([solid(TEXT)]))
		.await;
	// The file name sets these, so they don't change while the texture is open.
	std::future::pending::<()>().await;
}

/// The line under the properties that says where they're saved: the texture's sidecar, or, while it has none, that a
/// change creates it.
async fn footer(ctx: &mut EvaluationContext<Shell>, width: f32) {
	let mut text = kit::footer(ctx, "", width).await;
	// Whether the settings were read and the texture has a sidecar, as last shown; `None` before the first read.
	let mut shown = None;
	// Only the state is compared as the shell changes; the line is formatted when it changes.
	let mut saved = ctx.proactive(|shell: &Shell| {
		shell
			.layers
			.texture()
			.map(|texture| (!texture.changes.waiting().is_empty(), texture.settings.map(|settings| settings.sidecar)))
	});
	loop {
		let state = *saved.next().await;
		if shown != Some(state) {
			shown = Some(state);
			let line = ctx
				.with(move |shell: &mut Shell| {
					let texture = shell.layers.texture()?;
					let file = texture.id.rsplit('/').next().unwrap_or(&texture.id);
					let (waiting, sidecar) = state?;
					Some(match sidecar {
						Some(_) if waiting => format!("Not saved in {file}.bead yet"),
						Some(true) => format!("Saved in {file}.bead"),
						Some(false) => format!("Defaults; a change creates {file}.bead"),
						None => "The settings couldn't be read".to_owned(),
					})
				})
				.await;
			text.update_text(|t| t.content(line.as_deref().unwrap_or(""))).await;
		}
	}
}
