//! The editor's look, as design tokens and style recipes that every kit component and editor view draws with.
//!
//! The look is machined parts in the docs site's near-black neutrals, all lit from above: raised keys and panels catch
//! the light along their top edge and lose it toward the bottom, wells are cut into them and do the reverse, and a key
//! sinks while it's pressed. Byte Engine's green is the accent, kept for the selection and what acts on it.
//!
//! The UI engine has no inherited styles, so the look stays uniform by convention: a component picks its layers from
//! a recipe here by role and state, such as [`raised`] with whether it's hovered, and never takes raw colors. The
//! tokens are constants, so the theme is fixed at compile time.

use crate::ui::animation::Animatable;
use crate::ui::{Color, ConcreteLayer, LinearGradient};
use crate::utils::RGBA;

/// The gap between the panels and the window's edges.
pub(crate) const MARGIN: f32 = 10.0;
/// The gap between a panel's edge and its content.
pub(crate) const INSET: f32 = 8.0;
/// A panel's corner radius, which leaves [`INSET`] around the corners of a control in it, so the two are concentric.
pub(crate) const CORNER: f32 = CONTROL_CORNER + INSET;
/// The corner radius of a control inside a panel, such as a field, a row, or a button.
pub(crate) const CONTROL_CORNER: f32 = 9.0;
/// The exponent of the editor's rounded corners, which makes them squircles; only a graph's plugs, and switches and
/// sliders with their knobs, are fully round. A squircle fills more of its corner than a circle does, so it takes a larger radius to
/// look as round.
pub(crate) const SQUIRCLE: f32 = 4.0;
/// The gap between a panel's content edges and its text and fields, so titles, names, and notes start on one line, and
/// fields and switches end on another. Only the rules between sections take the whole width.
pub(crate) const TEXT_INSET: f32 = 6.0;
/// The height of a section's title row, as tall as the switch it can hold.
pub(crate) const HEADER_HEIGHT: f32 = 20.0;
/// The gap over a section's title row and over the rule between two sections. With a [`TEXT_INSET`] it makes the margin
/// that a panel's edges leave around its text and fields, so a rule has that margin on both sides: up to the last row
/// over it, and down to the letters of the title under it.
pub(crate) const SECTION_GAP: u32 = INSET as u32;
/// The height of a list's row.
pub(crate) const ROW_HEIGHT: f32 = 26.0;
/// The gap between a list's rows.
pub(crate) const ROW_GAP: u32 = 2;
/// The height of a field's well.
pub(crate) const FIELD_HEIGHT: f32 = 26.0;

/// The font name values draw with, such as numbers and asset IDs, which [`crate::editor::install`] gives the font the
/// game chose for them.
pub(crate) const VALUE_FONT: &str = "editor-values";
/// The font name titles draw with, which [`crate::editor::install`] gives the heavier font the game chose for them.
pub(crate) const TITLE_FONT: &str = "editor-titles";

pub(crate) const TEXT: RGBA = hex(0xF0F0F0, 1.0);
pub(crate) const MUTED: RGBA = hex(0x999999, 1.0);
/// Muted text over glass, lighter than [`MUTED`] since the game's frame shows through it.
pub(crate) const GLASS_MUTED: RGBA = hex(0xD4D4D4, 1.0);
/// Byte Engine's green, the docs site's `--be-green`, for the selection; [`ACCENT_RGB`] tints with it.
pub(crate) const ACCENT: RGBA = hex(ACCENT_RGB, 1.0);
pub(crate) const ACCENT_RGB: u32 = 0x41D866;
/// The accent lit from above, where a raised tile in it catches the light.
pub(crate) const ACCENT_LIGHT: RGBA = hex(0x80E599, 1.0);
/// The colors of the X, Y, and Z axes, as the gizmo draws them: red, Byte Engine green, and blue.
pub(crate) const AXIS_COLORS: [RGBA; 3] = [hex(0xF2545C, 1.0), hex(0x40D866, 1.0), hex(0x4D8CFF, 1.0)];
/// The color of what destroys, such as a delete button under the pointer.
pub(crate) const DANGER: RGBA = AXIS_COLORS[0];
/// The colors of a note, a warning, and an error: Sonner's blue, amber, and red.
pub(crate) const INFO: RGBA = hex(0x3E9FF5, 1.0);
pub(crate) const WARNING: RGBA = hex(0xF5A524, 1.0);
pub(crate) const ERROR: RGBA = hex(0xE5484D, 1.0);

/// The color of copy on a key in the accent, dark so it reads over the green.
pub(crate) const ON_ACCENT: RGBA = hex(0x0B2413, 1.0);

/// The `TextRole` enum is the part a piece of copy plays in a panel, so every panel's copy reads alike: a component
/// picks a role instead of a size and a color. Pass it to [`crate::editor::kit::label`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TextRole {
	/// The one thing a whole panel or window says, such as what a drop does.
	Headline,
	/// A panel's or a section's title, heavier than what's under it.
	Title,
	/// What a button does.
	Action,
	/// Ordinary copy, such as a row's name or a field's text.
	Body,
	/// A name that introduces a value beside it, such as a property's label.
	Label,
	/// Copy that says less than the copy beside it, such as a row's type or an axis's letter.
	Detail,
	/// A value, such as a number or an asset ID, in the values font.
	Value,
}

impl TextRole {
	/// The font size, color, and font the role draws with.
	pub(crate) const fn look(self) -> (f32, RGBA, Option<&'static str>) {
		match self {
			TextRole::Headline => (22.0, TEXT, Some(TITLE_FONT)),
			TextRole::Title => (13.0, TEXT, Some(TITLE_FONT)),
			TextRole::Action => (13.0, TEXT, None),
			TextRole::Body => (12.0, TEXT, None),
			TextRole::Label => (12.0, MUTED, None),
			TextRole::Detail => (11.0, MUTED, None),
			TextRole::Value => (12.0, TEXT, Some(VALUE_FONT)),
		}
	}
}

/// The depth of the main screen's menu: the lowest, so the drawers cover it as they arrive.
pub(crate) const MENU_DEPTH: i32 = i32::MIN + 1;
/// The absolute depth of an open dropdown's list, over the window's panels.
pub(crate) const LIST_DEPTH: i32 = 1;
/// The absolute depth of the front toast, over everything else. The ones behind it are below, by
/// [`Placement::depth`](crate::editor::views::toasts::Placement).
pub(crate) const TOAST_DEPTH: i32 = 100;

/// The `Pane` struct holds what a raised surface is made of, so [`drop_area`] can turn a [`panel`] into [`glass`].
struct Pane {
	/// How dark the wide shadow under it is.
	shadow: f32,
	/// How dark the tight shadow around it is, which keeps its edge readable over a bright frame.
	contact: f32,
	/// Its color at the top and at the bottom.
	fill: [RGBA; 2],
	/// How much light its edge catches at the top and at the bottom.
	edge: [f32; 2],
}

const PANEL: Pane = Pane {
	shadow: 0.5,
	contact: 0.9,
	fill: [hex(0x1A1A1A, 1.0), hex(0x121212, 1.0)],
	edge: [0.16, 0.05],
};

const GLASS: Pane = Pane {
	shadow: 0.35,
	contact: 0.5,
	// Light enough for the scene's colors to come through, and just dense enough for light text over a bright sky.
	fill: [hex(0x1C1C1C, 0.55), hex(0x0E0E0E, 0.7)],
	edge: [0.3, 0.07],
};

/// How far glass blurs what's behind it.
const GLASS_BLUR: f32 = 24.0;

fn soft_shadow(alpha: f32) -> ConcreteLayer {
	solid(hex(0x000000, alpha)).drop_shadow([0.0, 6.0], 12.0)
}

fn tight_shadow(alpha: f32) -> ConcreteLayer {
	solid(hex(0x000000, alpha)).drop_shadow([0.0, 0.5], 1.0)
}

fn pane_fill([top, bottom]: [RGBA; 2]) -> ConcreteLayer {
	ConcreteLayer::default().color(vertical(top, bottom))
}

/// The edge of a raised surface: a line of light, at `top` along its top and `bottom` along its bottom.
pub(crate) fn lit_edge([top, bottom]: [f32; 2]) -> ConcreteLayer {
	ConcreteLayer::default()
		.color(vertical(hex(0xFFFFFF, top), hex(0xFFFFFF, bottom)))
		.stroke(1.0)
}

/// The edge of something cut into a surface: dark along the top, which the surface shades, and light along the bottom,
/// where the lip of the cut faces the light.
fn cut_edge() -> ConcreteLayer {
	ConcreteLayer::default()
		.color(vertical(hex(0x000000, 0.9), hex(0xFFFFFF, 0.13)))
		.stroke(1.0)
}

/// The shade inside a cut, which its upper edge casts down `depth` units.
fn cut_shade(depth: f32) -> ConcreteLayer {
	solid(hex(0x000000, 0.8)).inset_shadow([0.0, depth], depth * 1.5)
}

/// A raised surface lit from above, for the panels that dock beside the scene.
pub(crate) fn panel() -> [ConcreteLayer; 4] {
	let Pane {
		shadow,
		contact,
		fill,
		edge,
	} = PANEL;
	[soft_shadow(shadow), tight_shadow(contact), pane_fill(fill), lit_edge(edge)]
}

/// A [`panel`] against the window's left edge that lies over another, with a shadow on it. It has no line on its right, where the two run into each other.
pub(crate) fn shelf() -> [ConcreteLayer; 4] {
	let [.., fill, edge] = panel();
	// The shadow falls on another dark panel, so it's near black at the edge and gone within the strip that shows of
	// that panel; a wide, even one would only look like a darker panel.
	let shadow = |alpha: f32, across: f32, blur: f32| solid(hex(0x000000, alpha)).drop_shadow([across, 0.0], blur);
	[
		shadow(0.75, 9.0, 18.0),
		shadow(0.8, 3.0, 8.0),
		fill,
		edge.stroke_sides([1.0, 0.0, 1.0, 1.0]),
	]
}

/// A sheet across the bottom of a [`shelf`], over what the shelf holds. Like the shelf, it has no line on its right.
pub(crate) fn sheet() -> [ConcreteLayer; 2] {
	let [.., fill, edge] = panel();
	[fill, edge.stroke_sides([1.0, 0.0, 1.0, 0.0])]
}

/// A [`sheet`] across the bottom of a [`panel`], whose line on the right it continues.
pub(crate) fn panel_sheet() -> [ConcreteLayer; 2] {
	let [.., fill, edge] = panel();
	[fill, edge.stroke_sides([1.0, 1.0, 1.0, 0.0])]
}

/// The shadow a [`sheet`] throws up on what it lies over, for an element of its own under the sheet, so it can fade.
pub(crate) fn sheet_shadow() -> [ConcreteLayer; 2] {
	[
		solid(hex(0x000000, 0.45)).drop_shadow([0.0, -4.0], 14.0),
		solid(hex(0x000000, 0.5)).drop_shadow([0.0, -1.0], 4.0),
	]
}

/// A card raised from a [`panel`], for an entry of a list with the settings it holds.
pub(crate) fn card() -> [ConcreteLayer; 2] {
	[
		ConcreteLayer::default().color(vertical(hex(0x282828, 1.0), hex(0x202020, 1.0))),
		lit_edge([0.16, 0.06]),
	]
}

/// The shade inside a selected row that looks cut into its panel, equally deep along every edge.
pub(crate) fn recess() -> [ConcreteLayer; 2] {
	[
		solid(hex(0x000000, 0.7)).inset_shadow([0.0, 0.0], 4.0),
		solid(hex(0x000000, 0.5)).inset_shadow([0.0, 0.0], 1.0),
	]
}

/// The end of a [`recess`] that opens into the panel below, `across` layout units from the recess's left. It darkens to
/// meet the shadow [`shelf`] throws past the edge.
pub(crate) fn opening(across: f32) -> ConcreteLayer {
	let (clear, dark) = (hex(0x000000, 0.0), hex(0x000000, 0.75));
	ConcreteLayer::default().color(LinearGradient::new([across - 40.0, 0.0], [across, 0.0], clear, dark).into())
}

/// The line around what's selected.
pub(crate) fn selection_edge() -> ConcreteLayer {
	ConcreteLayer::default().color(hex(ACCENT_RGB, 0.55).into()).stroke(1.0)
}

/// A pane of dark glass, for the bars that float over the scene: it blurs what's behind it, and its edge is a thin
/// rim of light instead of a dark line, so it blends into the frame around it.
pub(crate) fn glass() -> [ConcreteLayer; 5] {
	let Pane {
		shadow,
		contact,
		fill,
		edge,
	} = GLASS;
	[
		soft_shadow(shadow),
		tight_shadow(contact),
		// A layer that blurs paints no color of its own, so the glass's tint is the layer over it.
		ConcreteLayer::default().backdrop_blur(GLASS_BLUR),
		pane_fill(fill),
		lit_edge(edge),
	]
}

/// A pane of reddish frosted glass, for brief cursor-attached notices that tell the user an action is blocked, such as
/// clicking a locked entity.
pub(crate) fn locked_glass() -> [ConcreteLayer; 5] {
	[
		soft_shadow(GLASS.shadow),
		tight_shadow(GLASS.contact),
		ConcreteLayer::default().backdrop_blur(GLASS_BLUR),
		pane_fill([hex(0x7A2028, 0.58), hex(0x4E1319, 0.72)]),
		ConcreteLayer::default().color(hex(0xFF9EA6, 0.5).into()).stroke(1.0),
	]
}

/// A [`panel`] that turns into the drop area as `area` goes from 0 to 1: a pane of [`glass`] tinted and edged in `accent`,
/// which says what a drop does. It's one surface all the way, so nothing shows through where the two would cross.
pub(crate) fn drop_area(area: f32, accent: RGBA) -> [ConcreteLayer; 7] {
	let mix = |side: fn(&Pane) -> f32| side(&PANEL) + (side(&GLASS) - side(&PANEL)) * area;
	let fill = |end: usize| {
		let (panel, glass) = (PANEL.fill[end], GLASS.fill[end]);
		<RGBA as Animatable>::from_lanes(|lane| panel.lane(lane) + (glass.lane(lane) - panel.lane(lane)) * area)
	};
	let accent = |alpha: f32| RGBA {
		a: alpha * area,
		..accent
	};
	[
		soft_shadow(mix(|pane| pane.shadow)),
		tight_shadow(mix(|pane| pane.contact)),
		// The full blur all the way: a weaker one costs more, and the fill hides it as it turns solid.
		ConcreteLayer::default().backdrop_blur(GLASS_BLUR),
		pane_fill([fill(0), fill(1)]),
		solid(accent(0.08)),
		lit_edge([mix(|pane| pane.edge[0]), mix(|pane| pane.edge[1])]),
		solid(accent(0.8)).stroke(2.0),
	]
}

/// What covers a picture that's out of date: it blurs and darkens the picture, so the words over it read on any.
pub(crate) fn frost() -> [ConcreteLayer; 2] {
	[ConcreteLayer::default().backdrop_blur(GLASS_BLUR), solid(hex(0x0A0A0A, 0.6))]
}

/// The end of a [`glass`] bar that names it: a darker stretch of the glass, tinted with Byte Engine's green.
pub(crate) fn glass_name() -> [ConcreteLayer; 2] {
	[
		solid(hex(0x000000, 0.28)),
		ConcreteLayer::default().color(vertical(hex(ACCENT_RGB, 0.2), hex(ACCENT_RGB, 0.12))),
	]
}

/// The part of a [`glass`] bar that belongs to its chosen tab: the tab and the pane it opens into, a lighter stretch of
/// the glass. Both take the same even color, so no edge shows where they meet.
pub(crate) fn glass_tab() -> ConcreteLayer {
	solid(hex(0xFFFFFF, 0.07))
}

/// A field: a sunken well of its own when `framed`, otherwise clear over its parent's well; lifted faintly under the
/// pointer to show it takes input.
pub(crate) fn field(framed: bool, hovered: bool) -> [ConcreteLayer; 3] {
	if !framed {
		return row(false, hovered);
	}
	let [fill, shadow, edge] = well();
	if hovered {
		[solid(hex(0x101010, 1.0)), shadow, edge]
	} else {
		[fill, shadow, edge]
	}
}

/// A field while it takes typed text: a well of its own ringed in the accent color, or, as part of its parent's well,
/// tinted with it, since the parent's rounded edge would clip a ring.
pub(crate) fn typing(framed: bool) -> [ConcreteLayer; 3] {
	if !framed {
		return [solid(hex(ACCENT_RGB, 0.22)), top_highlight(0.0), hairline(0.0)];
	}
	let [fill, shadow, _] = well();
	[fill, shadow, ConcreteLayer::default().color(ACCENT.into()).stroke(1.0)]
}

/// The tint behind a value that typing replaces, as over selected text.
pub(crate) fn selected_text() -> ConcreteLayer {
	solid(hex(ACCENT_RGB, 0.4))
}

/// A key that stands on the surface around it: `fill` from its top to its bottom, with the shadow it casts, its lower
/// side turning away from the light, and its `edge`.
fn key(fill: [RGBA; 2], edge: [f32; 2]) -> [ConcreteLayer; 4] {
	[
		solid(hex(0x000000, 0.7)).drop_shadow([0.0, 1.5], 2.0),
		pane_fill(fill),
		solid(hex(0x000000, 0.3)).inset_shadow([0.0, -1.5], 1.0),
		lit_edge(edge),
	]
}

/// A key pushed in to the surface's level or under it: it casts no shadow, and the hole it sits in shades it instead.
fn sunken_key(fill: [RGBA; 2]) -> [ConcreteLayer; 4] {
	[solid(hex(0x000000, 0.0)), pane_fill(fill), cut_shade(1.5), cut_edge()]
}

/// The layers of a flat state, for a button that is a [`key`] in others.
pub(crate) fn flat([fill, shade, edge]: [ConcreteLayer; 3]) -> [ConcreteLayer; 4] {
	[solid(hex(0x000000, 0.0)), fill, shade, edge]
}

/// A key to press, such as a button: it brightens under the pointer, and sinks while it's `held`.
pub(crate) fn raised(hovered: bool, held: bool) -> [ConcreteLayer; 4] {
	if held {
		return sunken_key([hex(0x171717, 1.0), hex(0x1E1E1E, 1.0)]);
	}
	let [top, bottom] = if hovered { [0x3A3A3A, 0x2A2A2A] } else { [0x303030, 0x212121] };
	key([hex(top, 1.0), hex(bottom, 1.0)], [0.2, 0.04])
}

/// The cap of a keyboard's key, which names a shortcut: its front side shows under its top, as on the real thing.
pub(crate) fn keycap() -> [ConcreteLayer; 4] {
	let [cast, fill, _, edge] = key([hex(0x343434, 1.0), hex(0x262626, 1.0)], [0.2, 0.04]);
	[cast, fill, solid(hex(0x000000, 0.45)).inset_shadow([0.0, -2.0], 0.0), edge]
}

/// A key in Byte Engine's green, for the one action a panel exists for: a sunken well while it can't be taken, and
/// once it can, green at its top, shading down to its bottom, and shading less under the pointer.
pub(crate) fn accent_key(on: bool, hovered: bool, held: bool) -> [ConcreteLayer; 4] {
	if !on {
		return flat(well());
	}
	if held {
		return sunken_key([hex(0x238341, 1.0), hex(0x2FA650, 1.0)]);
	}
	// The green in shade, where the fill ends at the bottom edge; closer to the green under the pointer, so the key
	// brightens without passing it.
	let bottom = hex(if hovered { 0x39BF5C } else { 0x2FA650 }, 1.0);
	// No light on the edge: nothing on the key is lighter than the green.
	key([ACCENT, bottom], [0.0, 0.0])
}

/// A key that destroys: clear at rest, and a red key once it's `lit` under the pointer.
pub(crate) fn danger_key(lit: bool, held: bool) -> [ConcreteLayer; 4] {
	match (lit, held) {
		(false, _) => flat(row(false, false)),
		(true, false) => key([DANGER, hex(0xC93B44, 1.0)], [0.25, 0.0]),
		(true, true) => sunken_key([hex(0x9C2B33, 1.0), hex(0xB5343D, 1.0)]),
	}
}

/// A row: clear at rest, a faint lift under the pointer, and, while selected, tinted with the accent and edged in it,
/// as the docs site marks what's active, so the light text stays readable over the brand's own green.
pub(crate) fn row(selected: bool, hovered: bool) -> [ConcreteLayer; 3] {
	if selected {
		[
			ConcreteLayer::default().color(vertical(hex(ACCENT_RGB, 0.22), hex(ACCENT_RGB, 0.14))),
			top_highlight(0.08),
			selection_edge(),
		]
	} else {
		// A transparent fill keeps the row a surface the pointer can reach while it paints nothing.
		let fill = if hovered { hex(0xFFFFFF, 0.05) } else { hex(0xFFFFFF, 0.0) };
		[solid(fill), top_highlight(if hovered { 0.04 } else { 0.0 }), hairline(0.0)]
	}
}

/// A recessed well for a value.
pub(crate) fn well() -> [ConcreteLayer; 3] {
	[solid(hex(0x080808, 1.0)), cut_shade(1.5), cut_edge()]
}

/// The bar that shows where a scrolling panel stands: light enough to find, and quieter than the copy it sits beside.
pub(crate) fn scroll_bar() -> [ConcreteLayer; 1] {
	[solid(hex(0xFFFFFF, 0.24))]
}

/// An engraved line: a dark hairline over a lighter one, like a groove cut into the surface.
pub(crate) fn groove() -> [ConcreteLayer; 2] {
	[
		solid(hex(0x000000, 0.75)),
		solid(hex(0xFFFFFF, 0.08)).inset_shadow([0.0, -1.0], 0.0),
	]
}

/// A channel cut into the panel, as a switch or a slider runs in: dark and shadowed from above, with light catching its
/// bottom lip, and filled with the accent as far as `on`, from 0 off to 1 on.
pub(crate) fn channel(on: f32) -> [ConcreteLayer; 4] {
	[
		solid(hex(0x050505, 1.0)),
		// The accent fill, darker toward the top, where the channel's lip shades it.
		ConcreteLayer::default().color(vertical(hex(darker(ACCENT_RGB), on), hex(ACCENT_RGB, on))),
		cut_shade(2.0),
		cut_edge(),
	]
}

/// A knob of white glass, as a switch or a slider moves: the channel under it shines through toward its base, and
/// through all of it as it's `held`, from 0 to 1. Its edge catches the light, and it floats on a soft shadow.
pub(crate) fn knob(held: f32) -> [ConcreteLayer; 5] {
	let clear = |rest: f32, pressed: f32| rest + (pressed - rest) * held;
	[
		ConcreteLayer::default()
			.color(hex(0x000000, 0.35).into())
			.drop_shadow([0.0, 1.5], 4.0),
		ConcreteLayer::default().color(vertical(hex(0xFFFFFF, clear(0.98, 0.6)), hex(0xF2F2F2, clear(0.78, 0.3)))),
		// The light the glass gathers along its base, as a lens does.
		ConcreteLayer::default()
			.color(hex(0xFFFFFF, 0.85).into())
			.inset_shadow([0.0, -1.0], 1.5),
		top_highlight(1.0),
		ConcreteLayer::default().color(vertical(hex(0xFFFFFF, 0.95), hex(0xFFFFFF, 0.45))).stroke(0.75),
	]
}

/// A switch's track, `on` from 0 to 1: a cut in the panel whose floor fills with the accent.
pub(crate) fn track(on: f32) -> [ConcreteLayer; 4] {
	[
		solid(hex(0x1C1C1C, 1.0)),
		ConcreteLayer::default().color(vertical(hex(0x2FA650, on), hex(ACCENT_RGB, on))),
		solid(hex(0x000000, 0.5)).inset_shadow([0.0, 1.5], 2.5),
		cut_edge(),
	]
}

/// The shade over the window behind an open list, which leaves the list as the one thing to look at.
pub(crate) fn dim() -> ConcreteLayer {
	solid(hex(0x000000, 0.45))
}

/// The `0xRRGGBB` color `rgb` at two thirds of its brightness.
pub(crate) fn darker(rgb: u32) -> u32 {
	let channel = |shift: u32| ((rgb >> shift) & 0xFF) * 2 / 3;
	channel(16) << 16 | channel(8) << 8 | channel(0)
}

/// A one-pixel light line along the top edge, as if the surface caught light from above.
pub(crate) fn top_highlight(alpha: f32) -> ConcreteLayer {
	// An inset shadow moved down by one pixel paints only the strip its hole leaves uncovered: the top edge.
	ConcreteLayer::default()
		.color(hex(0xFFFFFF, alpha).into())
		.inset_shadow([0.0, 1.0], 0.0)
}

/// A dark one-pixel line around the edge; strokes paint inside the shape, so it stays crisp.
pub(crate) fn hairline(alpha: f32) -> ConcreteLayer {
	ConcreteLayer::default().color(hex(0x000000, alpha).into()).stroke(1.0)
}

/// A half-unit line of light around the edge, at `alpha` along the top and fading almost out toward the bottom, as
/// glass lit from above catches it.
pub(crate) fn rim(alpha: f32) -> ConcreteLayer {
	ConcreteLayer::default()
		.color(vertical(hex(0xFFFFFF, alpha), hex(0xFFFFFF, alpha * 0.2)))
		.stroke(0.5)
}

/// A top-to-bottom gradient over the whole element, whatever its height.
pub(crate) fn vertical(top: RGBA, bottom: RGBA) -> Color {
	LinearGradient::relative([0.0, 0.0], [0.0, 1.0], top, bottom).into()
}

pub(crate) fn solid(color: RGBA) -> ConcreteLayer {
	ConcreteLayer::default().color(color.into())
}

/// Converts a `0xRRGGBB` color, as design tools write it, and an alpha.
pub(crate) const fn hex(rgb: u32, alpha: f32) -> RGBA {
	RGBA::new(
		((rgb >> 16) & 0xFF) as f32 / 255.0,
		((rgb >> 8) & 0xFF) as f32 / 255.0,
		(rgb & 0xFF) as f32 / 255.0,
		alpha,
	)
}
