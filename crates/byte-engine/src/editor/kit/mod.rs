//! The editor's kit: the primitive components every editor panel is put together from, such as panels, buttons,
//! rows, and fields, in the look [`theme`] sets.
//!
//! Each component works under any application context, not only the editor's [`Shell`](crate::editor::Shell), so a
//! game's own tools can build panels that look like the editor's. A component is declared under its parent and
//! returned as a handle. The parent's loop waits on the handle for what the user does, such as
//! [`Button::clicked`], while the handle keeps its own look under the pointer; the parent tells it what to show, such
//! as [`Button::set_chosen`]. What the application's state means stays with the parent.

mod buttons;
mod controls;
mod counter;
mod drawer;
mod fields;
mod highlight;
mod menu;
mod scroll;
mod select;
mod surfaces;
pub(crate) mod theme;

pub(crate) use buttons::{Button, Face, Look};
pub(crate) use controls::{SWITCH, StepSlider, Switch};
pub(crate) use drawer::{Drawer, Side, TUCK};
pub(crate) use fields::{Field, Scrub, SearchField, group, group_key, shortened, value_room, value_width};
pub(crate) use highlight::Highlight;
pub(crate) use menu::menu;
pub(crate) use scroll::{make_way, scroll_bar, shade_end};
pub(crate) use select::{Ask, Choice, Select};
pub(crate) use surfaces::{
	BLOCK_GAP, Block, NAME_WIDTH, Name, badge, bar_name, block, footer, glass, icon, keycap, label, panel, rows_width, rule, text_style,
};

use crate::ui::layout::engine::EvaluationContext;
use crate::ui::primitive::Events;
use crate::utils::r#async::{FusedFuture, FutureExt as _, select};

/// What the pointer did to a pressable surface.
pub(crate) enum Press {
	Clicked,
	/// It entered the surface, or left it.
	Hovered(bool),
}

/// Waits for the pointer to click `element`, enter it, or leave it.
pub(crate) fn press<C: 'static>(element: &mut EvaluationContext<C>) -> impl FusedFuture<Output = Press> + '_ {
	async move {
		select! {
			_ = element.on(Events::Actuated) => Press::Clicked,
			_ = element.on(Events::PointerEntered) => Press::Hovered(true),
			_ = element.on(Events::PointerExited) => Press::Hovered(false),
		}
	}
	.fuse()
}
