//! The green line around the selected entities in the viewport, and the stripes over their hidden parts, drawn by `editor/outline.besl` from the renderer's
//! [mask of marked entities](crate::rendering::MARKED_TARGET).

use crate::core::handle::Handle;
use crate::ghi;
use crate::ghi::context::ContextCreate as _;
use crate::rendering::render_pass::pixel_steps::PixelStep;
use crate::rendering::render_pass::simple_tile::Resource;
use crate::rendering::render_pass::{RenderFeature, RenderFeatureId, RenderPassBuilder};
use crate::rendering::{MARKED_TARGET, Sink};

/// The outline's render pipeline, under the game's assets.
const PIPELINE: &str = "byte_engine/editor/outline.pipeline";

/// The `Outline` struct says in which camera's view the editor outlines the entities the renderer marks.
#[derive(Default)]
pub(crate) struct Outline {
	camera: Option<Handle>,
}

impl Outline {
	/// Outlines the marked entities in the view of `camera`, or nowhere with `None`. Mark them first with
	/// [`crate::rendering::Renderer::mark_entities`].
	pub(crate) fn show(&mut self, camera: Option<Handle>) {
		self.camera = camera;
	}
}

impl RenderFeature for Outline {
	type Pass = OutlineStep;

	fn name(&self) -> &'static str {
		"editor-outline"
	}

	fn create_pass(&mut self, builder: &mut RenderPassBuilder) -> OutlineStep {
		// A scene pipeline that draws no mask leaves the step without anything to outline.
		let marked = builder.try_read_from(MARKED_TARGET);
		// The shader fetches texels by coordinate, so the sampler only completes the texture binding.
		let sampler = builder.context().build_sampler(ghi::resources::sampler::Builder::new());
		OutlineStep {
			resources: marked.map(|marked| {
				[Resource::combined_image_sampler(
					"marked",
					marked,
					sampler,
					ghi::Layouts::Read,
				)]
			}),
		}
	}
}

/// The `OutlineStep` struct is one sink's pixel step that draws the line over its finished image.
pub(crate) struct OutlineStep {
	resources: Option<[Resource; 1]>,
}

/// Registers the outline on `renderer`. Call it after the game's passes and before the gizmo, which draws over the line.
pub(crate) fn register(renderer: &mut crate::rendering::Renderer) -> RenderFeatureId<Outline> {
	renderer.add_pixel_step(PIPELINE, Outline::default())
}

impl PixelStep<Outline> for OutlineStep {
	fn output(&self) -> &'static str {
		"Editor Outline"
	}

	fn resources(&self) -> &[Resource] {
		self.resources.as_ref().map_or(&[], |resources| resources)
	}

	fn prepare(&mut self, feature: &mut Outline, _frame: &mut ghi::implementation::Frame, sink: &Sink) -> bool {
		self.resources.is_some() && feature.camera.is_some() && sink.camera() == feature.camera
	}
}

#[cfg(test)]
mod tests {
	use besl::vm::Texture;

	use crate::rendering::shaders::shader_vm_test::{PIXEL_TILE, compile_pixel_chain, empty_image, rgba, run_pixel};

	const SIDE: u32 = 32;
	const SCENE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

	/// Outlines a surface that covers each column down to `edge`, where the scene shows `shown` of it, over [`SCENE`].
	fn outline(edge: impl Fn(f32) -> f32, shown: f32) -> Texture {
		let program = compile_pixel_chain(&["../editor/outline.besl"]);
		let texels: Vec<[f32; 4]> = (0..SIDE * SIDE)
			.map(|index| {
				let (x, y) = ((index % SIDE) as f32 + 0.5, (index / SIDE) as f32);
				[(edge(x) - y).clamp(0.0, 1.0), shown, 1.0, 1.0]
			})
			.collect();
		let mut marked = Texture::from_texels(SIDE, SIDE, &texels);
		let mut scene = Texture::from_texels(SIDE, SIDE, &[SCENE; (SIDE * SIDE) as usize]);
		let mut result = empty_image(SIDE, SIDE);
		for y in 0..SIDE {
			for x in 0..SIDE {
				let mut descriptors = program.bindings();
				descriptors.bind_texture("source", &mut scene);
				descriptors.bind_texture("marked", &mut marked);
				descriptors.bind_output_image(0, &mut result);
				run_pixel(&program, &mut descriptors, [x, y], PIXEL_TILE, [SIDE, SIDE]);
			}
		}
		result
	}

	/// Returns how much of the line, in pixels, column `x` of `image` holds.
	fn line(image: &Texture, x: u32) -> f32 {
		// The line is the only thing that takes blue away.
		(0..SIDE).map(|y| (1.0 - rgba(image, [x, y])[2]) / 0.6).sum()
	}

	/// Verifies the line's outer edge stays as far from a sloped silhouette everywhere, without steps.
	#[test]
	fn outer_edge_follows_slopes_without_steps() {
		for slope in [0.0_f32, 0.08, 0.2, 0.45, 0.9] {
			let image = outline(|x| 6.3 + slope * x * 0.7, 1.0);
			let widths: Vec<f32> = (8..SIDE - 8).map(|x| line(&image, x)).collect();
			let least = widths.iter().copied().fold(f32::MAX, f32::min);
			let most = widths.iter().copied().fold(0.0, f32::max);
			assert!(
				most - least < 0.25,
				"slope {slope}: the line is {least} to {most} pixels wide"
			);
		}
	}

	/// Verifies the line is as wide as it says, and leaves the surface itself and the rest of the scene alone.
	#[test]
	fn line_surrounds_the_surface() {
		let image = outline(|_| 10.0, 1.0);
		for y in [0, 9, 14, SIDE - 1] {
			assert_eq!(rgba(&image, [16, y]), SCENE, "row {y}");
		}
		let width = line(&image, 16);
		assert!((width - 3.0).abs() < 0.05, "the line is {width} pixels wide");
	}

	/// Verifies the line is striped where something hides the surface, and fainter than where nothing does, along flat
	/// and steep silhouettes alike.
	#[test]
	fn line_around_hidden_parts_is_striped() {
		for slope in [0.0_f32, 0.3, 0.9, 1.1, 3.0] {
			let edge = |x: f32| 2.0 + slope * x;
			let (shown, hidden) = (outline(edge, 1.0), outline(edge, 0.0));
			// The pixels the line covers whole, by how much of it is left where it's hidden.
			let left: Vec<f32> = (0..SIDE * SIDE)
				.map(|index| [index % SIDE, index / SIDE])
				.filter(|&pixel| rgba(&shown, pixel)[2] < 0.401)
				.map(|pixel| (1.0 - rgba(&hidden, pixel)[2]) / 0.6)
				.collect();
			let share = |of: fn(f32) -> bool| left.iter().filter(|&&left| of(left)).count() as f32 / left.len() as f32;
			assert!(left.iter().all(|&left| left < 0.8), "slope {slope}");
			assert!(share(|left| left > 0.5) > 0.3, "slope {slope} has stripes");
			assert!(share(|left| left < 0.1) > 0.2, "slope {slope} has gaps");
		}
	}

	/// Verifies diagonal stripes cover the parts something hides, and never the parts that show.
	#[test]
	fn hidden_parts_are_filled_with_stripes() {
		let (shown, hidden) = (outline(|_| 20.0, 1.0), outline(|_| 20.0, 0.0));
		let blue = |x, y| rgba(&hidden, [x, y])[2];
		for y in 0..19 {
			assert!((0..SIDE).all(|x| rgba(&shown, [x, y]) == SCENE), "row {y} shows");
			let striped = (0..SIDE).filter(|&x| blue(x, y) < 0.9).count();
			assert!(
				(4..SIDE as usize / 2).contains(&striped),
				"row {y} has {striped} striped pixels"
			);
			// Each row's stripes lie one pixel beside those of the row above.
			assert!(
				(1..SIDE).all(|x| (blue(x, y) - blue(x - 1, y + 1)).abs() < 1e-4),
				"row {y} is diagonal"
			);
		}
	}
}
