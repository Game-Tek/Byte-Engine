//! UI scale: the factor that turns a window's pixels into the layout units a UI lays out in, so a UI keeps its physical
//! size on every display. See [Scale](/docs/reference/gui#scale).
//!
//! The application keeps each window's pixel size and display scale, and the `ui.scale` setting, and gives a UI its
//! layout size through `crate::application::graphics::GraphicsApplication::layout_size`.

use crate::configuration::{Accepts, Read, Setting};
use crate::ui::Size;

/// Upper bound for `ui.scale`, preventing absurd scales from collapsing layouts or overflowing coordinates.
const MAX_UI_SCALE: f32 = 16.0;

/// The layout size of a window `pixels` large at a UI `scale`: the pixels divided by the scale, rounded to the nearest
/// whole unit and at least 1 each way. A scale that isn't a positive number counts as 1.
pub fn layout_size(pixels: Size, scale: f32) -> Size {
	let scale = if scale.is_finite() && scale > 0.0 {
		scale.min(MAX_UI_SCALE)
	} else {
		1.0
	};
	let unit = |pixels: f32| {
		if pixels.is_finite() {
			(pixels / scale).round().max(1.0)
		} else {
			1.0
		}
	};
	Size::new(unit(pixels.x()), unit(pixels.y()))
}

/// The `ui.` settings: `scale`, which multiplies the display scale every UI lays out with.
pub(crate) const SETTINGS: &[Setting<f32>] = &[Setting {
	name: "scale",
	accepts: Accepts::Number { min: 0.0 },
	value: |scale| Read::Number(f64::from(scale)),
	apply: |_, read| {
		let raw = read.number();
		if !raw.is_finite() || raw <= 0.0 || raw > f64::from(MAX_UI_SCALE) {
			return Err(format!(
				"The UI scale {raw} is outside the supported range (0, {MAX_UI_SCALE}]. The most likely cause is a typo or an extreme scale factor. Set `ui.scale` to a positive value up to {MAX_UI_SCALE}, such as 1."
			));
		}
		Ok(raw as f32)
	},
}];

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_window_lays_out_at_its_pixels_over_the_scale() {
		assert_eq!(layout_size(Size::new(3024, 1890), 2.0), Size::new(1512, 945));
		assert_eq!(
			layout_size(Size::new(1000, 600), 1.5),
			Size::new(667, 400),
			"a fractional scale rounds"
		);
		assert_eq!(
			layout_size(Size::new(1, 1), 2.0),
			Size::new(1, 1),
			"a layout is at least 1 each way"
		);
		assert_eq!(
			layout_size(Size::new(800, 600), 0.0),
			Size::new(800, 600),
			"a zero scale counts as 1"
		);
	}

	#[test]
	fn scale_setting_and_layout_size_reject_extreme_and_non_finite_values() {
		let apply = SETTINGS[0].apply;
		assert!((apply)(1.0, Read::Number(0.0)).is_err());
		assert!((apply)(1.0, Read::Number(-2.0)).is_err());
		assert!((apply)(1.0, Read::Number(f64::NAN)).is_err());
		assert!((apply)(1.0, Read::Number(3.4e38)).is_err());
		assert!((apply)(1.0, Read::Number(17.0)).is_err());
		assert_eq!((apply)(1.0, Read::Number(16.0)).unwrap(), 16.0);

		assert_eq!(
			layout_size(Size::new(1600, 800), 3.4e38),
			Size::new(100, 50),
			"extreme scales clamp to the maximum"
		);
		assert_eq!(layout_size(Size::new(f32::NAN, 600.0), 2.0), Size::new(1, 300));
	}
}
