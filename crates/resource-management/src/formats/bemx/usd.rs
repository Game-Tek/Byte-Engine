//! Builds the BEMX graph of a USD display color material.

use super::graph::{GraphError, Surface, Value};
use super::import::{ImportedGraphBuilder, ImportedMaterial};
use crate::types::AlphaMode;

/// Converts a color stored as 8-bit sRGB into the BEMX graph of a material with OpenUSD's `UsdPreviewSurface`
/// defaults: roughness 0.5, no metalness, full opacity, one side.
///
/// A USD mesh with only a `displayColor` draws with it, as an OpenUSD viewer does. The color names the material, so
/// [`display_color_name`] and this function agree on every material.
pub(crate) fn display_color_material(srgb: [u8; 3]) -> Result<ImportedMaterial, GraphError> {
	let mut graph = ImportedGraphBuilder::new();
	let [r, g, b] = srgb.map(|channel| srgb_to_linear(f32::from(channel) / 255.0));
	let base_color = graph.builder.constant(Value::Vector3([r, g, b]));
	let opacity = graph.builder.constant(Value::Float(1.0));
	let roughness = graph.builder.constant(Value::Float(0.5));
	let metalness = graph.builder.constant(Value::Float(0.0));

	graph.finish(
		Some(display_color_name(srgb)),
		Surface {
			base_color: Some(base_color),
			opacity: Some(opacity),
			metalness: Some(metalness),
			roughness: Some(roughness),
			normal: None,
			emission: None,
			occlusion: None,
			transmission: None,
			translucency: None,
			subsurface_radius: None,
			thickness: None,
			displacement: None,
		},
		false,
		AlphaMode::Opaque,
	)
}

/// Returns the name of the display color material of `srgb`, `display_color_<rrggbb>`.
pub(crate) fn display_color_name(srgb: [u8; 3]) -> String {
	format!("display_color_{:02x}{:02x}{:02x}", srgb[0], srgb[1], srgb[2])
}

/// Reads the color a [`display_color_name`] names, or `None` for any other name.
pub(crate) fn parse_display_color_name(name: &str) -> Option<[u8; 3]> {
	let hex = name.strip_prefix("display_color_")?;
	if hex.len() != 6 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
		return None;
	}
	let channel = |index: usize| u8::from_str_radix(&hex[index * 2..index * 2 + 2], 16).ok();
	Some([channel(0)?, channel(1)?, channel(2)?])
}

/// Encodes a linear color as 8-bit sRGB, with the IEC 61966-2-1 transfer function.
pub(crate) fn linear_to_srgb8(linear: [f32; 3]) -> [u8; 3] {
	linear.map(|value| {
		let value = value.clamp(0.0, 1.0);
		let encoded = if value <= 0.003_130_8 { value * 12.92 } else { 1.055 * value.powf(1.0 / 2.4) - 0.055 };
		(encoded * 255.0).round() as u8
	})
}

fn srgb_to_linear(value: f32) -> f32 {
	if value <= 0.040_45 { value / 12.92 } else { ((value + 0.055) / 1.055).powf(2.4) }
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn display_color_names_round_trip() {
		let color = linear_to_srgb8([0.18, 0.5, 1.0]);
		assert_eq!(color, [0x76, 0xbc, 0xff]);
		assert_eq!(display_color_name(color), "display_color_76bcff");
		assert_eq!(parse_display_color_name("display_color_76bcff"), Some(color));
		assert_eq!(parse_display_color_name("display_color_76bcf"), None);
		assert_eq!(parse_display_color_name("material_0"), None);
	}
}
