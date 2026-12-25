/// The `Text` struct is the retained state of styled UI copy that participates in layout and rendering.
///
/// The engine owns every text element. Declare a label with [`crate::ui::ElementSlot::text`], or a single-line
/// field whose content the application owns with [`crate::ui::ElementSlot::text_field`]. Edit either one with
/// [`crate::ui::EvaluationContext::update_text`].
pub struct Text {
	pub(crate) content: String,
	pub(crate) settings: TextSettings,
	/// Set for a text field: the pointer can hit it and backward deletes are routed to it while it is focused.
	pub(crate) editable: bool,
	/// Set for text that only decorates, which screen readers skip.
	pub(crate) decorative: bool,
}

impl Text {
	pub(crate) fn new(content: String, editable: bool) -> Self {
		Self {
			content,
			settings: TextSettings::default(),
			editable,
			decorative: false,
		}
	}

	pub fn content(&self) -> &str {
		&self.content
	}

	pub fn settings(&self) -> &TextSettings {
		&self.settings
	}

	/// Whether the text lays out and draws as a column of upright characters.
	pub(crate) fn vertical(&self) -> bool {
		self.settings.vertical && !self.editable
	}
}

/// The `TextSettings` struct captures the font choices that keep UI text consistent across layout and rendering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextSettings {
	pub font_size: f32,
	/// The name of the [`Fonts`](crate::ui::Fonts) entry to draw with, or `None` for the default font.
	pub font: Option<&'static str>,
	/// Whether lines break to fit the width the parent offers, which the text then takes. A text field never wraps.
	pub wrap: bool,
	/// Whether the characters stand upright one under another. A text field is never vertical, and a vertical text never
	/// wraps.
	pub vertical: bool,
}

impl Default for TextSettings {
	fn default() -> Self {
		Self {
			font_size: 16.0,
			font: None,
			wrap: false,
			vertical: false,
		}
	}
}
