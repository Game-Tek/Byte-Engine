//! Interactive light color controls (swatch, Kelvin/RGB switcher, Temperature or Hex + RGB rows, project palette, and
//! the collapsible spectrum/Hue/Saturation picker), intensity unit switcher (Lumens / Candela / Lux / Nits / IES
//! profile), and IES profile field for the entity drawer. Every row stands on the drawer's label and control columns,
//! so its value ends where the other rows' values do.

use super::resource_field::resource_group;
use super::{
	FIELD_KEY_WIDTH, ROW_LABEL_WIDTH, Shell, ShellAction, docs, model_settings, setting_field, setting_field_with_caption,
	shared, typing,
};
use crate::editor::interaction::bindings::Key as HeldKey;
use crate::editor::kit;
use crate::editor::kit::theme::{
	self, AXIS_COLORS, CONTROL_CORNER, FIELD_HEIGHT, MUTED, SQUIRCLE, TEXT, TextRole, hex, solid,
};
use crate::editor::persistence::Swatch;
use crate::editor::scene::SceneLight;
use crate::editor::views::fields::{
	Change, ColorMode, IntensityUnit, LIGHT, color_swatch_rgba, convert_light_color, convert_light_intensity, hs_to_srgb,
	kelvin_swatch, kelvin_to_t, light_color, light_hex, light_hs, light_ies_profile, light_swatch, set_light_color,
	set_light_hex, set_light_hs, set_light_ies_profile, set_light_kelvin, t_to_kelvin,
};
use crate::editor::views::palette::{Kind, resource_name};
use crate::rendering::{LightColor, Pointer};
use crate::ui::layout::engine::EvaluationContext;
use crate::ui::primitive::Events;
use crate::ui::{ConcreteLayer, LinearGradient, Sizing, flow};
use crate::utils::RGBA;
use crate::utils::r#async::{FusedFuture, FutureExt as _, select};

/// Width of the color swatch button beside the Color mode dropdown.
const SWATCH_WIDTH: f32 = 26.0;
/// Gap between the color swatch and the Color mode dropdown.
const SWATCH_GAP: f32 = 4.0;
/// Total height of a draggable glassy spectrum slider row (leaves room for the floating glass knob).
const SLIDER_HEIGHT: f32 = 20.0;
/// Height of the gradient track inside a spectrum slider row.
const TRACK_HEIGHT: f32 = 12.0;
/// Width and height of the frosted-glass knob sliding over a spectrum track.
const KNOB_WIDTH: f32 = 14.0;
const KNOB_HEIGHT: f32 = 18.0;
/// Height of a preset temperature swatch button.
const PRESET_HEIGHT: f32 = 16.0;

/// Declares the light color group (swatch, Kelvin/RGB switcher, and the rows of the chosen mode), intensity unit
/// switcher, and optional IES profile field at the top of a light's settings block.
pub(super) async fn declare(rows: &mut EvaluationContext<Shell>, width: f32, allows_ies: bool, is_ies: bool) {
	rows.element("light_color")
		.component(async move |ctx| color_controls(ctx, width).await)
		.await;
	rows.element("light_unit")
		.component(async move |ctx| intensity_unit_row(ctx, width, allows_ies).await)
		.await;
	if is_ies {
		rows.element("ies_profile")
			.component(async move |ctx| ies_profile_row(ctx, width).await)
			.await;
	}
}

/// Applies `edit` to every selected light in `shell` as one atomic edit batch.
fn edit_lights(shell: &mut Shell, edit: impl Fn(&SceneLight) -> Option<Change>) {
	let edits: Vec<_> = shell
		.selected_entities()
		.filter_map(|entity| Some((entity.handle, edit(entity.light.as_ref()?)?)))
		.collect();
	shell.edit_entities(edits);
}

/// Returns the shared color mode across all selected lights, or `None` if mixed or empty.
fn shared_color_mode(shell: &Shell) -> Option<ColorMode> {
	let mut lights = shell.selected_entities().filter_map(|e| e.light.as_ref());
	let first = ColorMode::of(lights.next()?)?;
	lights.all(|light| ColorMode::of(light) == Some(first)).then_some(first)
}

/// Returns the shared intensity unit across all selected lights, or `None` if mixed or empty.
fn shared_intensity_unit(shell: &Shell) -> Option<IntensityUnit> {
	let mut lights = shell.selected_entities().filter_map(|e| e.light.as_ref());
	let first = IntensityUnit::of(lights.next()?)?;
	lights
		.all(|light| IntensityUnit::of(light) == Some(first))
		.then_some(first)
}

/// Returns the primary selected light's swatch color, or a neutral muted swatch if unavailable.
fn primary_swatch(shell: &Shell) -> RGBA {
	shell
		.selection()
		.and_then(|entity| entity.light.as_ref())
		.and_then(light_swatch)
		.unwrap_or(hex(0x6A6A6A, 1.0))
}

/// The width of the label column of a row whose control has the drawer's usual width, so every value in the light's
/// block ends where the other rows' values do.
fn label_width(width: f32) -> f32 {
	width - model_settings::CONTROL_WIDTH
}

/// Color row (clickable swatch + Kelvin/RGB mode dropdown) followed by the rows of the chosen mode: its numeric
/// inputs (`Temperature`, or `Hex` + `RGB`), the project palette, and, while the picker is open, its sliders and
/// swatches.
async fn color_controls(ctx: &mut EvaluationContext<Shell>, width: f32) {
	let mut group = ctx
		.element("group")
		.container(|c| c.width(width.into()).height(Sizing::fit()).flow(flow::column_with_gap(kit::BLOCK_GAP)))
		.await;
	let mut line = docs::labelled_row(
		&mut group,
		"Color",
		"reference/rendering/lighting#color",
		[width, FIELD_HEIGHT],
		label_width(width),
	)
	.await;
	let mut control = line
		.element("control")
		.container(|c| {
			c.width(model_settings::CONTROL_WIDTH.into())
				.height(FIELD_HEIGHT.into())
				.flow(flow::centered_row_with_gap(SWATCH_GAP as u32))
		})
		.await;
	let mut swatch = control
		.element("swatch")
		.container(|c| {
			c.width(SWATCH_WIDTH.into())
				.height(FIELD_HEIGHT.into())
				.corner_radius(CONTROL_CORNER)
				.corner_exponent(SQUIRCLE)
				.hit_testable(true)
				.role(crate::ui::Role::Button)
				.label("Toggle color picker")
				.pointer(Pointer::Hand)
				.style(swatch_style(RGBA::white()))
		})
		.await;
	let select_width = model_settings::CONTROL_WIDTH - SWATCH_WIDTH - SWATCH_GAP;
	let mut mode_select = kit::Select::declare(&mut control, "mode", select_width, true, |c| c.label("Color mode")).await;

	let mut rows_slot: Option<EvaluationContext<Shell>> = None;
	let mut rows_state: Option<(ColorMode, bool)> = None;

	let mut state = ctx.proactive(|shell: &Shell| (shared_color_mode(shell), primary_swatch(shell), shell.color_picker_open));
	loop {
		enum ColorAction<A> {
			TogglePicker,
			SelectMode(A),
			Refresh,
		}
		let action = select! {
			_ = swatch.on(Events::Actuated) => ColorAction::TogglePicker,
			asked = mode_select.asked() => ColorAction::SelectMode(asked),
			_ = state.next() => ColorAction::Refresh,
		};
		match action {
			ColorAction::TogglePicker => {
				ctx.with(|shell: &mut Shell| shell.color_picker_open = !shell.color_picker_open).await;
			}
			ColorAction::SelectMode(asked) => {
				let current = state.latest().and_then(|(mode, _, _)| *mode);
				let choices = ColorMode::ALL.iter().map(|m| kit::Choice::named(m.label())).collect();
				let chosen = current.and_then(|m| ColorMode::ALL.iter().position(|other| *other == m));
				mode_select.offer(choices, chosen);
				if let Some((index, _)) = mode_select.choose(asked, typing).await {
					let target = ColorMode::ALL[index];
					ctx.with(move |shell: &mut Shell| edit_lights(shell, |light| convert_light_color(light, target)))
						.await;
				}
			}
			ColorAction::Refresh => {}
		}

		let (mode, color, picker_open) = state.latest().copied().unwrap_or((None, hex(0x6A6A6A, 1.0), false));
		swatch.update_container(|c| c.style(swatch_style(color))).await;
		match mode {
			Some(mode) => mode_select.show(mode.label(), TEXT).await,
			None => mode_select.show("–", MUTED).await,
		}

		// Declares the mode's rows again when the color mode changes or the picker opens or closes.
		let desired = mode.map(|m| (m, picker_open));
		if rows_state != desired {
			if let Some(mut slot) = rows_slot.take() {
				slot.remove().await;
			}
			if let Some((active_mode, expanded)) = desired {
				let key_index = usize::from(active_mode == ColorMode::LinearSrgb) * 2 + usize::from(expanded);
				let mut slot = group
					.element(("color_rows", key_index))
					.container(|c| c.width(width.into()).height(Sizing::fit()))
					.await;
				slot.element("rows")
					.component(async move |ctx| color_rows(ctx, width, active_mode, expanded).await)
					.await;
				rows_slot = Some(slot);
			}
			rows_state = desired;
		}
	}
}

/// The rows under the Color row, on the same label and control columns as the rest of the light's block: the mode's
/// numeric inputs (`Temperature`, or `Hex` + `RGB`) and the project palette, and, when `expanded`, the spectrum or Hue +
/// Saturation sliders and the project swatches.
async fn color_rows(ctx: &mut EvaluationContext<Shell>, width: f32, mode: ColorMode, expanded: bool) {
	let mut rows = ctx
		.element("rows")
		.container(|c| c.width(width.into()).height(Sizing::fit()).flow(flow::column_with_gap(kit::BLOCK_GAP)))
		.await;
	match mode {
		ColorMode::Kelvin => {
			let mut temp_row = rows
				.element("temp")
				.container(|c| c.width(width.into()).height(FIELD_HEIGHT.into()))
				.await;
			let mut line = docs::labelled_row(
				&mut temp_row,
				LIGHT[0].label,
				LIGHT[0].docs(),
				[width, FIELD_HEIGHT],
				label_width(width),
			)
			.await;
			line.element("value")
				.component(async move |ctx| setting_field(ctx, &LIGHT[0], model_settings::CONTROL_WIDTH).await)
				.await;
			if expanded {
				slider_row(&mut rows, "kelvin_bar", width, async move |ctx| kelvin_slider(ctx, width).await).await;
			}
		}
		ColorMode::LinearSrgb => {
			let mut hex_slot = rows
				.element("hex")
				.container(|c| c.width(width.into()).height(FIELD_HEIGHT.into()))
				.await;
			hex_slot
				.element("row")
				.component(async move |ctx| hex_row(ctx, width).await)
				.await;
			let mut rgb_row = rows
				.element("rgb")
				.container(|c| c.width(width.into()).height(FIELD_HEIGHT.into()))
				.await;
			// The channels share one well, as a transform row's axes do, and line up with them.
			let vector_width = width - ROW_LABEL_WIDTH;
			let mut line = docs::labelled_row(
				&mut rgb_row,
				"RGB",
				LIGHT[1].docs(),
				[width, FIELD_HEIGHT],
				ROW_LABEL_WIDTH,
			)
			.await;
			let mut vector = line
				.element("vector")
				.container(|c| {
					c.width(vector_width.into())
						.height(FIELD_HEIGHT.into())
						.corner_radius(CONTROL_CORNER)
						.corner_exponent(SQUIRCLE)
						.clip(true)
						.flow(flow::centered_row)
						.style(theme::well())
				})
				.await;
			let channel_width = vector_width / 3.0;
			const CHANNELS: [(&str, usize); 3] = [("R", 0), ("G", 1), ("B", 2)];
			for (caption, index) in CHANNELS {
				let setting = &LIGHT[1 + index];
				vector
					.element(caption)
					.component(async move |ctx| {
						setting_field_with_caption(ctx, setting, channel_width, Some((caption, AXIS_COLORS[index]))).await
					})
					.await;
			}
			if expanded {
				slider_row(&mut rows, "hue_bar", width, async move |ctx| hue_slider(ctx, width).await).await;
				slider_row(&mut rows, "sat_bar", width, async move |ctx| saturation_slider(ctx, width).await).await;
			}
		}
	}

	let mut palette_slot = rows
		.element("palette")
		.container(|c| c.width(width.into()).height(FIELD_HEIGHT.into()))
		.await;
	palette_slot
		.element("row")
		.component(async move |ctx| palette_row(ctx, width).await)
		.await;
	if expanded {
		let mut slot = rows
			.element("swatches")
			.container(|c| c.width(width.into()).height(Sizing::fit()))
			.await;
		slot.element("grid")
			.component(async move |ctx| swatch_grid(ctx, width).await)
			.await;
	}
}

/// Declares a `width`-wide slider row under `rows`, keyed `key`, whose slider `component` runs.
async fn slider_row(
	rows: &mut EvaluationContext<Shell>,
	key: &'static str,
	width: f32,
	component: impl AsyncFnOnce(&mut EvaluationContext<Shell>) + 'static,
) {
	let mut slot = rows
		.element(key)
		.container(|c| c.width(width.into()).height(SLIDER_HEIGHT.into()))
		.await;
	slot.element("slider").component(component).await;
}

/// Number of swatch columns per row inside [`swatch_grid`].
const SWATCH_COLUMNS: usize = 8;

/// Searchable dropdown inside [`color_card`] listing every named project swatch (plus `Save current...` to add one).
async fn palette_row(ctx: &mut EvaluationContext<Shell>, width: f32) {
	let mut line = docs::labelled_row(
		ctx,
		"Palette",
		"reference/rendering/lighting#color",
		[width, FIELD_HEIGHT],
		label_width(width),
	)
	.await;
	let mut select = kit::Select::declare(&mut line, "select", model_settings::CONTROL_WIDTH, true, |c| {
		c.label("Project palette")
	})
	.await;
	let mut matched = ctx.proactive(|shell: &Shell| {
		let current = shell
			.selection()
			.and_then(|e| e.light.as_ref())
			.and_then(light_color)?;
		shell
			.swatches
			.iter()
			.position(|swatch| colors_match(swatch.color, current))
			.map(|index| (index, shell.swatches[index].name.clone()))
	});
	loop {
		let asked = select! {
			asked = select.asked() => Some(asked),
			_ = matched.next() => None,
		};
		if let Some(asked) = asked {
			let swatches = ctx.with(|shell: &mut Shell| shell.swatches.clone()).await;
			let mut choices: Vec<kit::Choice> = swatches
				.iter()
				.map(|swatch| kit::Choice {
					label: swatch.name.clone(),
					detail: swatch.detail(),
					asks: None,
				})
				.collect();
			choices.push(kit::Choice {
				label: "Save current...".to_owned(),
				detail: String::new(),
				asks: Some(kit::Ask {
					hint: "Swatch name",
					takes: |_| true,
				}),
			});
			let chosen = matched.latest().and_then(|m| m.as_ref().map(|(i, _)| *i));
			select.offer(choices, chosen);
			if let Some((index, typed)) = select.choose(asked, typing).await {
				if let Some(swatch) = swatches.get(index) {
					let color = swatch.color;
					ctx.with(move |shell: &mut Shell| edit_lights(shell, |light| set_light_color(light, color)))
						.await;
				} else {
					ctx.with(move |shell: &mut Shell| {
						if let Some(color) = shell
							.selection()
							.and_then(|entity| entity.light.as_ref())
							.and_then(light_color)
						{
							let name = typed.trim();
							let name = if name.is_empty() {
								Swatch::default_name(color)
							} else {
								name.to_owned()
							};
							shell.queue(ShellAction::AddSwatch(Swatch { name, color }));
						}
					})
					.await;
				}
			}
		}
		match matched.latest().and_then(|m| m.as_ref()) {
			Some((_, name)) => select.show(name, TEXT).await,
			None => select.show("Custom", MUTED).await,
		}
	}
}

/// Reports whether two [`LightColor`] values are equivalent within floating-point tolerance.
fn colors_match(a: LightColor, b: LightColor) -> bool {
	match (a, b) {
		(LightColor::Kelvin(ka), LightColor::Kelvin(kb)) => (ka - kb).abs() < 1.0,
		(LightColor::LinearSrgb(ra), LightColor::LinearSrgb(rb)) => {
			(0..3).all(|i| (ra[i] - rb[i]).abs() < 1e-3)
		}
		_ => false,
	}
}

/// Reactive project swatch grid with a `+` button to save a named swatch and a live hover caption showing swatch names.
/// Click a swatch to stamp its raw color; Alt+Click a swatch to remove it from the project palette.
async fn swatch_grid(ctx: &mut EvaluationContext<Shell>, width: f32) {
	let mut root = ctx
		.element("root")
		.container(|c| c.width(width.into()).height(Sizing::fit()).flow(flow::column_with_gap(4)))
		.await;
	let mut container = root
		.element("rows")
		.container(|c| c.width(width.into()).height(Sizing::fit()).flow(flow::column_with_gap(4)))
		.await;
	let mut caption_slot = root
		.element("caption")
		.container(|c| c.width(width.into()).height(14.into()))
		.await;
	caption_slot
		.element("text")
		.component(async |ctx| swatch_caption(ctx).await)
		.await;

	let mut rendered_rows: Vec<EvaluationContext<Shell>> = Vec::new();
	let mut revision = ctx.proactive(|shell: &Shell| shell.swatch_revision);
	let mut shown_revision: Option<u64> = None;
	loop {
		let current = *revision.next().await;
		if shown_revision == Some(current) {
			continue;
		}
		shown_revision = Some(current);
		for mut row in rendered_rows.drain(..) {
			row.remove().await;
		}
		let swatches = ctx.with(|shell: &mut Shell| shell.swatches.clone()).await;
		let gap = 4.0;
		let cell_width = (width - gap * (SWATCH_COLUMNS as f32 - 1.0)) / SWATCH_COLUMNS as f32;
		// Total cells = saved swatches + trailing "+" button.
		let total = swatches.len() + 1;
		let row_count = total.div_ceil(SWATCH_COLUMNS);
		for row_index in 0..row_count {
			let mut row = container
				.element(("row", row_index))
				.container(|c| {
					c.width(width.into())
						.height(PRESET_HEIGHT.into())
						.flow(flow::centered_row_with_gap(gap as u32))
				})
				.await;
			let start = row_index * SWATCH_COLUMNS;
			let end = (start + SWATCH_COLUMNS).min(total);
			for cell in start..end {
				if cell < swatches.len() {
					let swatch = swatches[cell].clone();
					row.element(("swatch", cell))
						.component(async move |ctx| project_swatch(ctx, cell_width, cell, swatch).await)
						.await;
				} else {
					row.element("add")
						.component(async move |ctx| add_swatch_button(ctx, cell_width).await)
						.await;
				}
			}
			rendered_rows.push(row);
		}
	}
}

/// One-line caption below the swatch grid displaying the hovered swatch's name and value.
async fn swatch_caption(ctx: &mut EvaluationContext<Shell>) {
	const IDLE: &str = "Hover swatch for name · Alt+click removes";
	let mut text = kit::label(ctx, "label", IDLE, TextRole::Detail).await;
	let mut hovered = ctx.proactive(|shell: &Shell| {
		shell
			.hovered_swatch
			.and_then(|i| shell.swatches.get(i))
			.map(|swatch| format!("{} · {}", swatch.name, swatch.detail()))
	});
	loop {
		match hovered.next().await.as_deref() {
			Some(caption) => text.update_text(|t| t.content(caption)).await,
			None => text.update_text(|t| t.content(IDLE)).await,
		}
	}
}

/// One clickable project swatch inside [`swatch_grid`]: click stamps its raw [`LightColor`], Alt+click removes it,
/// and hovering shows its name in [`swatch_caption`].
async fn project_swatch(ctx: &mut EvaluationContext<Shell>, width: f32, index: usize, swatch: Swatch) {
	let rgba = color_swatch_rgba(swatch.color);
	let color = swatch.color;
	let label = format!("{} ({})", swatch.name, swatch.detail());
	let mut button = ctx
		.element("swatch")
		.container(|c| {
			c.width(width.into())
				.height(PRESET_HEIGHT.into())
				.corner_radius(4.0)
				.corner_exponent(SQUIRCLE)
				.hit_testable(true)
				.role(crate::ui::Role::Button)
				.label(label)
				.pointer(Pointer::Hand)
				.style(swatch_style(rgba))
		})
		.await;
	loop {
		select! {
			_ = button.on(Events::Actuated) => {
				ctx.with(move |shell: &mut Shell| {
					if shell.held.contains(HeldKey::Alt) {
						shell.queue(ShellAction::RemoveSwatch(index));
					} else {
						edit_lights(shell, |light| set_light_color(light, color));
					}
				})
				.await;
			},
			_ = button.on(Events::PointerEntered) => {
				ctx.with(move |shell: &mut Shell| shell.hovered_swatch = Some(index)).await;
			},
			_ = button.on(Events::PointerExited) => {
				ctx.with(move |shell: &mut Shell| {
					if shell.hovered_swatch == Some(index) {
						shell.hovered_swatch = None;
					}
				})
				.await;
			},
		}
	}
}

/// Compact `+` button at the end of [`swatch_grid`] that saves the primary selected light's color under its default name.
/// Use `Save current...` in the Palette dropdown to enter a custom name.
async fn add_swatch_button(ctx: &mut EvaluationContext<Shell>, width: f32) {
	let mut button = kit::Button::declare(ctx, "add", kit::Look::Quiet(MUTED), kit::Face::Label("+"), |c| {
		c.width(width.into())
			.height(PRESET_HEIGHT.into())
			.corner_radius(4.0)
			.label("Quick-save current color to project palette")
	})
	.await;
	loop {
		button.clicked().await;
		ctx.with(|shell: &mut Shell| {
			if let Some(color) = shell
				.selection()
				.and_then(|entity| entity.light.as_ref())
				.and_then(light_color)
			{
				let name = Swatch::default_name(color);
				shell.queue(ShellAction::AddSwatch(Swatch { name, color }));
			}
		})
		.await;
	}
}

/// Editable `#RRGGBB` hex field inside the RGB color sub-card.
async fn hex_row(ctx: &mut EvaluationContext<Shell>, width: f32) {
	let mut line = docs::labelled_row(
		ctx,
		"Hex",
		"reference/rendering/lighting#color",
		[width, FIELD_HEIGHT],
		label_width(width),
	)
	.await;
	let mut field = kit::Field::declare(
		&mut line,
		"well",
		model_settings::CONTROL_WIDTH,
		true,
		TextRole::Value,
		None,
		|c| c.label("Hex color"),
	)
	.await;
	let mut current = ctx.proactive(|shell: &Shell| {
		let mut lights = shell.selected_entities().filter_map(|e| e.light.as_ref());
		let first = light_hex(lights.next()?)?;
		lights.all(|light| light_hex(light).as_deref() == Some(first.as_str())).then_some(first)
	});
	loop {
		let clicked = select! {
			_ = field.clicked() => true,
			_ = current.next() => false,
		};
		if !clicked {
			match current.latest().and_then(|v| v.as_deref()) {
				Some(code) => field.show(code, TEXT).await,
				None => field.show("–", MUTED).await,
			}
			continue;
		}
		if let Some(typed) = field.type_text(typing).await {
			ctx.with(move |shell: &mut Shell| edit_lights(shell, |light| set_light_hex(light, &typed)))
				.await;
		}
	}
}

/// Draggable logarithmic Kelvin spectrum bar (1,000 K – 40,000 K).
async fn kelvin_slider(ctx: &mut EvaluationContext<Shell>, width: f32) {
	const STOPS: [f32; 6] = [1000.0, 2200.0, 3500.0, 6500.0, 12000.0, 40000.0];
	let colors: Vec<RGBA> = STOPS.iter().map(|&k| kelvin_swatch(k)).collect();
	let mut spectrum = Spectrum::declare(ctx, width, "Color temperature", &colors).await;

	let mut current = ctx.proactive(|shell: &Shell| {
		shell
			.selection()
			.and_then(|e| e.light.as_ref())
			.and_then(|light| light.payload.pointer("/color/kelvin")?.as_f64())
			.map(|k| kelvin_to_t(k as f32))
			.unwrap_or(0.5)
	});
	loop {
		let next_t = select! {
			slide = slid(&mut spectrum.bar) => spectrum.follow(slide).await,
			t = current.next() => {
				spectrum.place(*t).await;
				None
			},
		};
		if let Some(t) = next_t {
			spectrum.place(t).await;
			let kelvin = t_to_kelvin(t);
			ctx.with(move |shell: &mut Shell| edit_lights(shell, |light| set_light_kelvin(light, kelvin)))
				.await;
		}
	}
}

/// Draggable 360° rainbow Hue bar for RGB lights.
async fn hue_slider(ctx: &mut EvaluationContext<Shell>, width: f32) {
	let colors = [
		RGBA::new(1.0, 0.0, 0.0, 1.0),
		RGBA::new(1.0, 1.0, 0.0, 1.0),
		RGBA::new(0.0, 1.0, 0.0, 1.0),
		RGBA::new(0.0, 1.0, 1.0, 1.0),
		RGBA::new(0.0, 0.0, 1.0, 1.0),
		RGBA::new(1.0, 0.0, 1.0, 1.0),
		RGBA::new(1.0, 0.0, 0.0, 1.0),
	];
	let mut spectrum = Spectrum::declare(ctx, width, "Hue", &colors).await;

	let mut current = ctx.proactive(|shell: &Shell| {
		shell
			.selection()
			.and_then(|e| e.light.as_ref())
			.and_then(light_hs)
			.unwrap_or([0.0, 0.0])
	});
	loop {
		let next_h = select! {
			slide = slid(&mut spectrum.bar) => spectrum.follow(slide).await,
			hs = current.next() => {
				spectrum.place(hs[0]).await;
				None
			},
		};
		if let Some(hue) = next_h {
			spectrum.place(hue).await;
			// A white light has no hue to turn, so dragging the hue gives it some color.
			let sat = current.latest().map_or(1.0, |hs| hs[1].max(0.15));
			ctx.with(move |shell: &mut Shell| edit_lights(shell, |light| set_light_hs(light, hue, sat)))
				.await;
		}
	}
}

/// Draggable glassy Saturation bar (white to pure hue) for RGB lights.
async fn saturation_slider(ctx: &mut EvaluationContext<Shell>, width: f32) {
	let mut spectrum = Spectrum::declare(ctx, width, "Saturation", &[RGBA::white(), RGBA::new(1.0, 0.0, 0.0, 1.0)]).await;

	let mut current = ctx.proactive(|shell: &Shell| {
		shell
			.selection()
			.and_then(|e| e.light.as_ref())
			.and_then(light_hs)
			.unwrap_or([0.0, 0.0])
	});
	loop {
		let next_s = select! {
			slide = slid(&mut spectrum.bar) => spectrum.follow(slide).await,
			hs = current.next() => {
				let [hue, sat] = *hs;
				let [r, g, b] = hs_to_srgb(hue, 1.0);
				spectrum.paint(&[RGBA::white(), RGBA::new(r, g, b, 1.0)]).await;
				spectrum.place(sat).await;
				None
			},
		};
		if let Some(sat) = next_s {
			spectrum.place(sat).await;
			let hue = current.latest().map_or(0.0, |hs| hs[0]);
			ctx.with(move |shell: &mut Shell| edit_lights(shell, |light| set_light_hs(light, hue, sat)))
				.await;
		}
	}
}

/// Intensity unit selector row (`Lumens`, `Candela`, `Lux`, `Nits`, and `IES profile` for local lights).
async fn intensity_unit_row(ctx: &mut EvaluationContext<Shell>, width: f32, allows_ies: bool) {
	let mut line = docs::labelled_row(
		ctx,
		"Unit",
		"reference/rendering/lighting#intensity-conversions",
		[width, FIELD_HEIGHT],
		label_width(width),
	)
	.await;
	let mut select = kit::Select::declare(&mut line, "unit", model_settings::CONTROL_WIDTH, true, |c| {
		c.label("Intensity unit")
	})
	.await;
	let units: &[IntensityUnit] = if allows_ies {
		&IntensityUnit::LOCAL
	} else {
		&IntensityUnit::DIRECTIONAL
	};
	let mut current = ctx.proactive(shared_intensity_unit);
	loop {
		let asked = select! {
			asked = select.asked() => Some(asked),
			_ = current.next() => None,
		};
		if let Some(asked) = asked {
			let now = current.latest().copied().flatten();
			let choices = units
				.iter()
				.map(|&unit| {
					let mut choice = kit::Choice::named(unit.label());
					if unit == IntensityUnit::Ies {
						choice.asks = Some(kit::Ask {
							hint: "IES profile asset ID",
							takes: |text| !text.trim().is_empty(),
						});
					}
					choice
				})
				.collect();
			let chosen = now.and_then(|u| units.iter().position(|other| *other == u));
			select.offer(choices, chosen);
			if let Some((index, typed)) = select.choose(asked, typing).await {
				let target = units[index];
				let profile = (!typed.trim().is_empty()).then_some(typed);
				ctx.with(move |shell: &mut Shell| {
					edit_lights(shell, |light| convert_light_intensity(light, target, profile.as_deref()));
				})
				.await;
			}
		}
		match current.latest().copied().flatten() {
			Some(unit) => select.show(unit.label(), TEXT).await,
			None => select.show("–", MUTED).await,
		}
	}
}

/// The IES profile all the selected lights use.
fn profile(shell: &Shell) -> Option<&str> {
	let lights = shell.selected_entities().filter_map(|entity| entity.light.as_ref());
	shared(lights.map(light_ies_profile))
}

/// Editable IES profile resource ID row shown when the selected light(s) use an IES profile.
async fn ies_profile_row(ctx: &mut EvaluationContext<Shell>, width: f32) {
	let mut line = docs::labelled_row(
		ctx,
		"Profile",
		"reference/rendering/lighting#ies-profiles",
		[width, FIELD_HEIGHT],
		label_width(width),
	)
	.await;
	const LABEL: &str = "IES profile";
	let width = model_settings::CONTROL_WIDTH;
	let mut group = resource_group(&mut line, width, LABEL, Kind::Texture, profile).await;
	let room = width - FIELD_KEY_WIDTH;
	let mut field = kit::Field::declare(&mut group, "well", room, false, TextRole::Value, None, |c| {
		c.width(Sizing::fill()).label(LABEL)
	})
	.await;
	let mut current = ctx.proactive(|shell: &Shell| profile(shell).map(|id| resource_name(id).into_owned()));
	loop {
		let clicked = select! {
			_ = field.clicked() => true,
			_ = current.next() => false,
		};
		if !clicked {
			match current.latest().and_then(|v| v.as_deref()) {
				Some(profile) => field.show(profile, TEXT).await,
				None => field.show("–", MUTED).await,
			}
			continue;
		}
		if let Some(typed) = field
			.type_text(typing)
			.await
			.map(|s| s.trim().to_owned())
			.filter(|s| !s.is_empty())
		{
			ctx.with(move |shell: &mut Shell| edit_lights(shell, |light| set_light_ies_profile(light, &typed)))
				.await;
		}
	}
}

/// The `Slide` enum is what the pointer did to a [`Spectrum`] bar.
enum Slide {
	/// It pressed the bar.
	Grabbed,
	/// It dragged this far right of where it pressed.
	Dragged(f32),
	/// It let go.
	Released,
}

/// Waits for the pointer to press, drag, or let go of `bar`.
fn slid(bar: &mut EvaluationContext<Shell>) -> impl FusedFuture<Output = Slide> + '_ {
	async move {
		select! {
			_ = bar.on(Events::Grabbed) => Slide::Grabbed,
			event = bar.on(Events::Dragged) => Slide::Dragged(event.delta.map_or(0.0, |delta| delta.x)),
			_ = bar.on(Events::DragEnded) => Slide::Released,
		}
	}
	.fuse()
}

/// The `Spectrum` struct is a draggable glassy gradient bar with a floating frosted-glass knob, which the light's color
/// sliders (temperature, hue, saturation) are made of. The owner waits on [`slid`] for its bar, turns what the
/// pointer did into a position with [`Self::follow`], and moves the knob with [`Self::place`].
struct Spectrum {
	bar: EvaluationContext<Shell>,
	track: EvaluationContext<Shell>,
	knob: EvaluationContext<Shell>,
	segments: Vec<EvaluationContext<Shell>>,
	width: f32,
	/// Where the pointer pressed, from the bar's left edge.
	grabbed: f32,
}

impl Spectrum {
	/// Declares a `width`-wide bar under `ctx`, named `label`, whose track runs through the colors of `stops`.
	async fn declare(ctx: &mut EvaluationContext<Shell>, width: f32, label: &'static str, stops: &[RGBA]) -> Self {
		let track_top = (SLIDER_HEIGHT - TRACK_HEIGHT) * 0.5;
		let mut bar = ctx
			.element("bar")
			.container(|c| {
				c.width(width.into())
					.height(SLIDER_HEIGHT.into())
					// The bar takes the press and the drag; what's drawn in it doesn't.
					.hit_testable(true)
					.draggable(true)
					.role(crate::ui::Role::Slider)
					.label(label)
					.pointer(Pointer::Hand)
			})
			.await;
		let track = bar
			.element("track")
			.container(|c| {
				c.absolute_position(0.0, track_top)
					.width(width.into())
					.height(TRACK_HEIGHT.into())
					.corner_radius(TRACK_HEIGHT * 0.5)
					.clip(true)
					.hit_testable(false)
					.flow(flow::row)
			})
			.await;
		// Glass sheen and lit rim over the gradient track.
		bar.element("sheen")
			.container(|c| {
				c.absolute_position(0.0, track_top)
					.width(width.into())
					.height(TRACK_HEIGHT.into())
					.corner_radius(TRACK_HEIGHT * 0.5)
					.hit_testable(false)
					.style([
						ConcreteLayer::default().color(theme::vertical(hex(0xFFFFFF, 0.24), hex(0x000000, 0.12))),
						theme::top_highlight(0.32),
						theme::rim(0.45),
						theme::hairline(0.35),
					])
			})
			.await;
		let knob = bar
			.element("knob")
			.container(|c| {
				c.absolute_position(0.0, (SLIDER_HEIGHT - KNOB_HEIGHT) * 0.5)
					.width(KNOB_WIDTH.into())
					.height(KNOB_HEIGHT.into())
					.corner_radius(KNOB_WIDTH * 0.5)
					.hit_testable(false)
					.style(theme::knob(0.0))
			})
			.await;
		let mut spectrum = Self {
			bar,
			track,
			knob,
			segments: Vec::new(),
			width,
			grabbed: 0.0,
		};
		spectrum.paint(stops).await;
		spectrum
	}

	/// Paints the track through the colors of `stops`, one gradient segment between each two.
	async fn paint(&mut self, stops: &[RGBA]) {
		let count = stops.len().saturating_sub(1).max(1);
		let segment_width = self.width / count as f32;
		for (index, pair) in stops.windows(2).enumerate() {
			let gradient = LinearGradient::relative([0.0, 0.5], [1.0, 0.5], pair[0], pair[1]);
			let style = [ConcreteLayer::default().color(gradient.into())];
			match self.segments.get_mut(index) {
				Some(segment) => segment.update_container(|c| c.style(style)).await,
				None => {
					let segment = self
						.track
						.element(("seg", index))
						.container(|c| {
							c.width(segment_width.into())
								.height(TRACK_HEIGHT.into())
								.hit_testable(false)
								.style(style)
						})
						.await;
					self.segments.push(segment);
				}
			}
		}
	}

	/// Turns what the pointer did into the position, from 0 to 1, it puts the knob's middle at, or `None` once it
	/// lets go. It lifts the knob while the pointer holds it.
	async fn follow(&mut self, slide: Slide) -> Option<f32> {
		let x = match slide {
			Slide::Grabbed => {
				self.knob.update_container(|c| c.style(theme::knob(1.0))).await;
				let pointer = self.bar.pointer().await.position;
				let left = self.bar.geometry().await.map_or(0.0, |g| g.logical.x());
				self.grabbed = pointer.x - left;
				self.grabbed
			}
			Slide::Dragged(across) => self.grabbed + across,
			Slide::Released => {
				self.knob.update_container(|c| c.style(theme::knob(0.0))).await;
				return None;
			}
		};
		// The knob's middle follows the pointer, and stops where its edge meets the bar's.
		let travel = (self.width - KNOB_WIDTH).max(1.0);
		Some(((x - KNOB_WIDTH * 0.5) / travel).clamp(0.0, 1.0))
	}

	/// Moves the knob to position `t`, from 0 to 1.
	async fn place(&mut self, t: f32) {
		let x = t.clamp(0.0, 1.0) * (self.width - KNOB_WIDTH).max(0.0);
		self.knob
			.update_container(|c| c.absolute_position(x, (SLIDER_HEIGHT - KNOB_HEIGHT) * 0.5))
			.await;
	}
}

/// Swatch fill with a subtle glassy top sheen and crisp hairline border.
fn swatch_style(color: RGBA) -> [ConcreteLayer; 4] {
	[
		solid(color),
		ConcreteLayer::default().color(theme::vertical(hex(0xFFFFFF, 0.2), hex(0x000000, 0.08))),
		theme::top_highlight(0.28),
		theme::hairline(0.4),
	]
}
