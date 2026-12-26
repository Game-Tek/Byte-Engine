//! Pixel steps, and the runs that record consecutive steps as one pass.
//!
//! A pixel step is a post-scene pass that only changes each pixel of `main` from that pixel's own color, such as a
//! tone mapper. Implement [`PixelStep`] for one, with the [`RenderFeature`] that builds it, and register the feature
//! with `crate::rendering::renderer::Renderer::add_pixel_step`. When the render graph closes, the renderer groups
//! registered steps into runs: each run takes the longest fusion in the resource store that matches its steps, and
//! records as one tile pass that reads and writes `main` once. See
//! [pixel steps and fusion](/docs/reference/rendering#pixel-steps-and-fusion).

use std::borrow::Cow;

use ghi::context::ContextCreate as _;
use smallvec::SmallVec;

use super::{
	Installed, InstalledFeature, RenderFeature, RenderPassBuilder, RenderPassReturn, allocate_render_command, simple_tile,
};
use crate::rendering::Sink;

/// The `PixelStep` trait is one sink's step that only transforms each pixel of `main`, which runs alone or fused with
/// the steps registered next to it, without recording commands itself.
///
/// The step's pipeline is a `tile` pipeline whose shader is a
/// [pixel shader](/docs/reference/besl/interface#pixel-shaders). Build the step's buffers, images, and samplers in the
/// constructor [`RenderFeature::create_pass`] calls, then hand the renderer what its shader's layer binds with
/// [`Self::resources`]. `F` is the feature that builds the step, which every call borrows; its name is the one
/// `render.pass.<name>` enables or bypasses.
pub trait PixelStep<F> {
	/// Returns the render-target name of the replacement `main` when this step ends its run, which screenshots capture.
	fn output(&self) -> &'static str;

	/// Returns the format the step writes for `input`, the format of the `main` it reads. Most steps keep it.
	fn output_format(&self, input: ghi::Formats) -> ghi::Formats {
		input
	}

	/// Returns the resources the shader's layer binds, by BESL name; empty for a shader that takes no layer.
	///
	/// The renderer reads them once, when it binds the step's run.
	fn resources(&self) -> &[simple_tile::Resource];

	/// Updates the step's own GPU data for the frame, such as its parameter buffer, and reports whether it applies
	/// anything this frame.
	///
	/// The renderer calls it every frame, enabled or bypassed, so a step can keep draining its inputs. A step that
	/// returns `false`, such as fog with no fog to draw, leaves `main` unchanged.
	fn prepare(&mut self, _feature: &mut F, _frame: &mut ghi::implementation::Frame, _sink: &Sink) -> bool {
		true
	}
}

/// The `InstalledSteps` trait lets the renderer reach each sink's [`PixelStep`] of a registration by the sink's index.
pub(crate) trait InstalledSteps: InstalledFeature {
	/// Builds the step of `sink` through `builder`.
	fn create_step(&mut self, sink: usize, builder: &mut RenderPassBuilder);
	/// Returns the output name of the step of `sink`; see [`PixelStep::output`].
	fn output(&self, sink: usize) -> &'static str;
	/// Returns the format the step of `sink` writes for `input`; see [`PixelStep::output_format`].
	fn output_format(&self, sink: usize, input: ghi::Formats) -> ghi::Formats;
	/// Returns the resources the step of `sink` binds; see [`PixelStep::resources`].
	fn resources(&self, sink: usize) -> &[simple_tile::Resource];
	/// Prepares the step of `sink` and reports whether it applies anything this frame; see [`PixelStep::prepare`].
	fn prepare(&mut self, frame: &mut ghi::implementation::Frame, sink: &Sink) -> bool;
}

/// The `InstalledStep` struct is one step registration as the renderer keeps it: an [`Installed`] feature whose passes
/// are pixel steps, which the renderer records in runs rather than one by one.
pub(crate) struct InstalledStep<F: RenderFeature>(pub(crate) Installed<F>);

impl<F: RenderFeature> InstalledStep<F> {
	/// Returns the step of `sink`, which the renderer built before it builds the run that reads it.
	fn step(&self, sink: usize) -> &F::Pass {
		self.0.pass(sink).expect(
			"Pixel step is missing for the sink. The most likely cause is that the renderer built a run before building its steps.",
		)
	}
}

impl<F: RenderFeature> InstalledFeature for InstalledStep<F> {
	fn remove_sink(&mut self, sink: usize) {
		self.0.remove(sink);
	}

	fn update(&mut self, transforms: &crate::rendering::ShownTransforms) {
		self.0.update_feature(transforms);
	}

	fn needs_frame(&mut self) -> bool {
		// A step only transforms its input, so the feature answers for it.
		self.0.feature_needs_frame()
	}

	fn take_scene_dirty(&mut self) -> super::SceneDirty {
		self.0.take_feature_scene_dirty()
	}

	fn feature_mut(&mut self) -> &mut dyn std::any::Any {
		self.0.feature_any()
	}
}

impl<F: RenderFeature> InstalledSteps for InstalledStep<F>
where
	F::Pass: PixelStep<F>,
{
	fn create_step(&mut self, sink: usize, builder: &mut RenderPassBuilder) {
		self.0.create(sink, builder);
	}

	fn output(&self, sink: usize) -> &'static str {
		self.step(sink).output()
	}

	fn output_format(&self, sink: usize, input: ghi::Formats) -> ghi::Formats {
		self.step(sink).output_format(input)
	}

	fn resources(&self, sink: usize) -> &[simple_tile::Resource] {
		self.step(sink).resources()
	}

	fn prepare(&mut self, frame: &mut ghi::implementation::Frame, sink: &Sink) -> bool {
		self.0
			.pass_mut(sink.index())
			.is_some_and(|(feature, step)| step.prepare(feature, frame, sink))
	}
}

/// One fusion entry in the catalog: its `.fusion` resource ID and ordered step pipeline IDs.
pub(crate) use resource_management::resources::shading::pipeline::FusionCatalogEntry as Fusion;

/// Reads the baked fusion catalog from the store behind `resources` in a single request.
///
/// Missing or unreadable catalogs are logged and treated as empty, so every pixel step records on its own.
pub(crate) async fn load_fusions(resources: &resource_management::ResourceManager) -> Vec<Fusion> {
	use resource_management::resources::shading::pipeline::{FUSION_CATALOG_ID, FusionCatalog};

	match resources.request::<FusionCatalog>(FUSION_CATALOG_ID).await {
		Ok(catalog) => catalog.resource().fusions.clone(),
		Err(error) => {
			log::error!(
				"Failed to read the fusion catalog '{FUSION_CATALOG_ID}': {error} The most likely cause is a store baked without the fusion catalog. Bake with BELD or run with asset management enabled; until then every pixel step records on its own."
			);
			Vec::new()
		}
	}
}

/// Reports whether `registrations` contains at least two consecutive pixel steps that a fusion could combine.
pub(crate) fn has_adjacent_steps(registrations: &[(usize, Option<&str>)]) -> bool {
	registrations
		.windows(2)
		.any(|pair| pair[0].1.is_some() && pair[1].1.is_some())
}

/// The `Planned` enum is one entry of a sink's post-scene passes, as [`plan`] groups the registrations, by their
/// indices in the renderer's list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Planned {
	/// The registration at this index, a pass that records its own commands.
	Pass(usize),
	/// The step registrations at these indices, in order, recorded as one pass with the pipeline `pipeline`.
	Run { steps: SmallVec<[usize; 4]>, pipeline: String },
}

/// Groups `registrations`, each a registration index with the pipeline of its pixel step or `None` for a pass that
/// records its own commands, into the passes a sink records, in order.
///
/// Each run starts at the first step not in a run yet and takes the longest of `fusions` whose steps are the pipelines
/// of that step and the ones after it. A step that no fusion takes runs alone on its own pipeline.
pub(crate) fn plan(registrations: &[(usize, Option<&str>)], fusions: &[Fusion]) -> Vec<Planned> {
	let mut planned = Vec::with_capacity(registrations.len());
	let mut index = 0;
	while index < registrations.len() {
		let (_, Some(pipeline)) = registrations[index] else {
			planned.push(Planned::Pass(registrations[index].0));
			index += 1;
			continue;
		};
		// The steps that follow without a pass between them, which a fusion may take from the front.
		let following = registrations[index..]
			.iter()
			.map_while(|(_, pipeline)| *pipeline)
			.collect::<SmallVec<[&str; 8]>>();
		let fusion = fusions
			.iter()
			.filter(|fusion| fusion.steps.len() <= following.len() && fusion.steps.iter().zip(&following).all(|(a, b)| a == b))
			.max_by_key(|fusion| fusion.steps.len());
		let (length, pipeline) = fusion.map_or((1, pipeline), |fusion| (fusion.steps.len(), fusion.id.as_str()));
		planned.push(Planned::Run {
			steps: registrations[index..index + length].iter().map(|(step, _)| *step).collect(),
			pipeline: pipeline.to_string(),
		});
		index += length;
	}
	planned
}

/// The `PixelRun` struct records one sink's run of pixel steps as one tile pass over `main`.
///
/// The renderer builds it for each [`Planned::Run`] with [`Self::new`] and records it as a node of the sink's graph.
/// It holds no step: each frame the renderer prepares the run's step registrations and hands the
/// run the mask of the steps that apply.
pub(crate) struct PixelRun {
	name: Cow<'static, str>,
	/// The registrations of the run's steps, in order.
	steps: SmallVec<[usize; 4]>,
	pass: simple_tile::Pass,
}

impl PixelRun {
	/// Builds the steps of `steps`, each a registration index, its name, and its installed feature, in order, for
	/// `sink`, as one pass that runs `pipeline` and replaces `main`.
	///
	/// `pipeline` is the steps' fused pipeline, or the one step's own pipeline.
	pub(crate) fn new(
		builder: &mut RenderPassBuilder<'_>,
		sink: usize,
		steps: &mut [(usize, &'static str, &mut dyn InstalledSteps)],
		pipeline: &str,
	) -> Self {
		let source = builder.read_from("main");
		let input_format = builder.format_of("main");
		for (_, _, step) in steps.iter_mut() {
			step.create_step(sink, builder);
		}
		let name: Cow<'static, str> = match &*steps {
			[(_, name, _)] => Cow::Borrowed(name),
			// A fused run reports one metric for its steps, built once per sink when the graph closes.
			steps => Cow::Owned(steps.iter().map(|(_, name, _)| *name).collect::<Vec<_>>().join("+")),
		};
		let (_, _, last) = steps.last().expect("A run has at least one step");
		let output_format = steps
			.iter()
			.fold(input_format, |format, (_, _, step)| step.output_format(sink, format));
		let output = builder.create_main_render_target(
			ghi::resources::image::Builder::new(output_format, ghi::Uses::Image).name(last.output(sink)),
		);

		let sampler = builder.context().build_sampler(ghi::resources::sampler::Builder::new());
		// Every step's layer names its descriptors apart, so the run binds them all by name with its own.
		let resources = steps
			.iter()
			.flat_map(|(_, _, step)| step.resources(sink).iter().cloned())
			.chain([simple_tile::Resource::combined_image_sampler(
				"source",
				source,
				sampler,
				ghi::Layouts::Read,
			)])
			.collect::<SmallVec<[_; 8]>>();
		let pass = builder.tile_pipeline(name.clone(), pipeline, &[output.format()]).bind(
			name.clone(),
			&resources,
			&[simple_tile::Output::new("result", output)],
		);

		Self {
			name,
			steps: steps.iter().map(|(index, ..)| *index).collect(),
			pass,
		}
	}

	/// Returns the name the run reports under: its step's, or its steps' joined with `+` when fused.
	pub(crate) fn name(&self) -> &str {
		&self.name
	}

	/// Returns the registrations of the run's steps, in order.
	pub(crate) fn steps(&self) -> &[usize] {
		&self.steps
	}

	/// Prepares the run's commands, which apply the steps in `mask`, or returns `None`, which leaves `main` unchanged,
	/// when `mask` is empty or the pipeline is not ready.
	pub(crate) fn prepare<'a>(
		&mut self,
		mask: u32,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		// With no step to apply, or no pipeline yet, the run records nothing, which leaves `main` unchanged.
		let pass = (mask != 0).then(|| self.pass.ready(frame)).flatten()?;
		// Only a fused shader reads a step mask.
		let constant = (self.steps.len() > 1).then_some(mask);
		let extent = sink.extent();
		let label: &'a str = match &self.name {
			Cow::Borrowed(name) => name,
			Cow::Owned(name) => frame_allocator.alloc_str(name),
		};
		Some(allocate_render_command(frame_allocator, move |command_buffer| {
			use ghi::submission::command_buffer::CommonCommandBufferMode as _;
			command_buffer.region(
				|region_label| region_label.write_str(label),
				|command_buffer| pass.record_with_constant(command_buffer, extent, constant),
			);
		}))
	}
}

#[cfg(test)]
mod tests {
	use besl::vm::{Buffer, ExecutableProgram, Texture, Value};

	use super::{Fusion, Planned, plan};
	use crate::rendering::shaders::shader_vm_test::{PIXEL_TILE, compile, empty_image, link_pixel_chain, rgba, run_pixel};

	const CORRECTION: &str = "color-correction/correct.besl";
	const LUT: &str = "lut/apply.besl";
	const ACES: &str = "aces/tone-mapping.besl";

	/// The `Step` struct holds one step's resources for a VM run, with the slots of one linked program.
	struct Step {
		/// The step's parameter buffer and the layer that declares it.
		parameters: Buffer,
		layer: &'static str,
		/// The step's LUT, for the LUT step.
		lut: Option<Texture>,
	}

	/// Returns the name of the parameter buffer the layer `layer` declares.
	fn parameters_name(layer: &str) -> &'static str {
		match layer {
			"ColorCorrection" => "correction_parameters",
			_ => "lut_parameters",
		}
	}

	/// Creates `layer`'s resources for `program`: color correction's parameters, or a LUT that inverts each channel at
	/// 70% strength. Any values do, as long as the fused and the separate runs get the same ones.
	fn step(program: &ExecutableProgram, layer: &'static str) -> Step {
		let mut parameters = program.buffer(parameters_name(layer));
		let fields: &[(&str, [f32; 4])] = match layer {
			"ColorCorrection" => &[
				("to_working_x", [0.9, 0.1, 0.0, 0.0]),
				("to_working_y", [0.05, 0.9, 0.05, 0.0]),
				("to_working_z", [0.0, 0.1, 0.9, 0.0]),
				("from_working_x", [1.1, -0.1, 0.0, 0.0]),
				("from_working_y", [-0.05, 1.1, -0.05, 0.0]),
				("from_working_z", [0.0, -0.1, 1.1, 0.0]),
				("look", [1.3, 1.2, 0.5, 0.0]),
				("tone", [0.2, -0.1, 0.3, 0.2]),
				("split", [0.01, 0.0, -0.01, 0.0]),
			],
			_ => &[
				("domain_min", [0.0, 0.0, 0.0, 0.0]),
				("domain_scale", [1.0, 1.0, 1.0, 0.0]),
				("sampling", [0.5, 0.25, 0.7, 0.0]),
			],
		};
		for (name, value) in fields {
			parameters
				.write(*name, Value::Vec4F(*value))
				.expect("Expected the step's parameters to match its shader");
		}
		let lut = (layer == "Lut").then(|| {
			let mut lut = Texture::new_3d(2, 2, 2).expect("Expected a valid test LUT extent");
			for z in 0..2 {
				for y in 0..2 {
					for x in 0..2 {
						lut.write_3d([x, y, z], [1.0 - x as f32, 1.0 - y as f32, 1.0 - z as f32, 1.0])
							.expect("Expected a valid test LUT coordinate");
					}
				}
			}
			lut
		});
		Step { parameters, layer, lut }
	}

	/// Runs the chain of `steps`, each a step shader and the layer it takes, on one pixel of `color`, with the step mask
	/// `mask` when the chain is fused, and returns the written color.
	fn run_chain(steps: &[(&str, Option<&'static str>)], color: [f32; 4], mask: u32) -> [f32; 4] {
		let builtins = besl::Builtins::new();
		let program = compile(&link_pixel_chain(
			&builtins,
			&steps.iter().map(|(shader, _)| *shader).collect::<Vec<_>>(),
		));
		let mut resources = steps
			.iter()
			.filter_map(|(_, layer)| layer.map(|layer| step(&program, layer)))
			.collect::<Vec<_>>();
		let mut push_constant = (steps.len() > 1).then(|| {
			let mut push_constant = program.push_constant_buffer();
			push_constant
				.write("steps", Value::U32(mask))
				.expect("Expected a fused chain's step mask");
			push_constant
		});
		let mut source = Texture::from_texels(1, 1, &[color]);
		let mut result = empty_image(1, 1);
		let mut descriptors = program.bindings();
		descriptors.bind_texture("source", &mut source);
		descriptors.bind_output_image(0, &mut result);
		for resource in &mut resources {
			descriptors.bind_buffer(parameters_name(resource.layer), &mut resource.parameters);
			if let Some(lut) = &mut resource.lut {
				descriptors.bind_texture("lut_texture", lut);
			}
		}
		if let Some(push_constant) = &mut push_constant {
			descriptors.bind_push_constant(push_constant);
		}
		run_pixel(&program, &mut descriptors, [0, 0], PIXEL_TILE, [1, 1]);
		rgba(&result, [0, 0])
	}

	fn assert_close(actual: [f32; 4], expected: [f32; 4], case: &str) {
		assert!(
			actual.iter().zip(expected).all(|(a, e)| (a - e).abs() <= 1e-5),
			"{case}: the fused chain wrote {actual:?}, and the steps one after another {expected:?}."
		);
	}

	const COLORS: [[f32; 4]; 4] = [
		[0.18, 0.18, 0.18, 0.5],
		[0.8, 0.2, 0.05, 1.0],
		[0.02, 0.3, 0.6, 0.25],
		[4.0, 3.0, 2.5, 1.0],
	];

	#[test]
	fn a_fused_chain_matches_its_steps_run_one_after_another() {
		for color in COLORS {
			let corrected = run_chain(&[(CORRECTION, Some("ColorCorrection"))], color, 0);
			let looked = run_chain(&[(LUT, Some("Lut"))], corrected, 0);
			let mapped = run_chain(&[(ACES, None)], looked, 0);
			let fused = run_chain(
				&[(CORRECTION, Some("ColorCorrection")), (LUT, Some("Lut")), (ACES, None)],
				color,
				0b111,
			);
			assert_close(fused, mapped, "Correction, LUT, and ACES");
		}

		// A cleared step bit leaves that step out.
		for color in COLORS {
			let corrected = run_chain(&[(CORRECTION, Some("ColorCorrection"))], color, 0);
			let mapped = run_chain(&[(ACES, None)], corrected, 0);
			let fused = run_chain(
				&[(CORRECTION, Some("ColorCorrection")), (LUT, Some("Lut")), (ACES, None)],
				color,
				0b101,
			);
			assert_close(fused, mapped, "Correction and ACES with the LUT skipped");
		}
		let unchanged = run_chain(&[(CORRECTION, Some("ColorCorrection")), (ACES, None)], COLORS[1], 0);
		assert_close(unchanged, COLORS[1], "Every step skipped");
	}

	fn fusion(id: &str, steps: &[&str]) -> Fusion {
		Fusion {
			id: id.to_string(),
			steps: steps.iter().map(|step| step.to_string()).collect(),
		}
	}

	fn run(steps: std::ops::Range<usize>, pipeline: &str) -> Planned {
		Planned::Run {
			steps: steps.collect(),
			pipeline: pipeline.to_string(),
		}
	}

	/// Every fusion the engine ships links as one program, so its steps declare no name twice between them.
	#[test]
	fn every_engine_fusion_links_and_flattens_to_one_set() {
		let builtins = besl::Builtins::new();
		let assets = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets");
		let read_json = |path: &std::path::Path| -> serde_json::Value {
			serde_json::from_str(&std::fs::read_to_string(path).expect("a readable asset")).expect("an asset in JSON")
		};
		let fusions = std::fs::read_dir(assets.join("rendering/fusions"))
			.expect("the engine's fusions directory")
			.map(|entry| entry.expect("a fusion directory entry").path())
			.filter(|path| path.extension().is_some_and(|extension| extension == "fusion"))
			.collect::<Vec<_>>();
		assert!(!fusions.is_empty(), "the engine should ship fusions");
		for fusion in fusions {
			// A fusion lists step pipeline ids, `byte_engine/` and a path under `assets`; `link_pixel_chain` takes each
			// pipeline's shader, relative to `rendering/`.
			let shaders = read_json(&fusion)["steps"]
				.as_array()
				.expect("a fusion's steps")
				.iter()
				.map(|step| {
					let pipeline = step
						.as_str()
						.and_then(|id| id.strip_prefix("byte_engine/"))
						.expect("an engine pipeline id");
					let shader = read_json(&assets.join(pipeline))["kind"]["shader"]
						.as_str()
						.map(str::to_string);
					let shader = shader.expect("a tile step's shader id");
					shader
						.strip_prefix("byte_engine/rendering/")
						.expect("an engine shader")
						.to_string()
				})
				.collect::<Vec<_>>();
			let shaders = shaders.iter().map(String::as_str).collect::<Vec<_>>();
			let mut linked = link_pixel_chain(&builtins, &shaders);
			linked.flatten_descriptor_sets();
			assert!(linked.get_main().is_some(), "{fusion:?} should have a generated `main`");
		}
	}

	/// The longest matching fusion takes the steps, a pass between steps ends their run, a fusion matches only its
	/// steps in order, and a step no fusion takes runs alone.
	#[test]
	fn the_longest_matching_fusion_takes_the_steps() {
		let cases: [(&[Option<&str>], Vec<Fusion>, Vec<Planned>); 5] = [
			(
				&[Some("a"), Some("b"), Some("c")],
				vec![fusion("ab", &["a", "b"]), fusion("abc", &["a", "b", "c"])],
				vec![run(0..3, "abc")],
			),
			(
				&[Some("a"), None, Some("b")],
				vec![fusion("ab", &["a", "b"])],
				vec![run(0..1, "a"), Planned::Pass(1), run(2..3, "b")],
			),
			(
				&[Some("a"), Some("b"), Some("c"), Some("d")],
				vec![fusion("bc", &["b", "c"])],
				vec![run(0..1, "a"), run(1..3, "bc"), run(3..4, "d")],
			),
			(
				&[Some("a"), Some("b")],
				vec![fusion("ba", &["b", "a"]), fusion("ac", &["a", "c"])],
				vec![run(0..1, "a"), run(1..2, "b")],
			),
			(
				&[None, Some("a"), Some("b")],
				Vec::new(),
				vec![Planned::Pass(0), run(1..2, "a"), run(2..3, "b")],
			),
		];
		for (steps, fusions, expected) in cases {
			let registrations = steps.iter().copied().enumerate().collect::<Vec<_>>();
			assert_eq!(plan(&registrations, &fusions), expected, "{steps:?}");
		}
	}

	#[test]
	fn has_adjacent_steps_matches_only_when_two_steps_are_consecutive() {
		use super::has_adjacent_steps;
		let regs = |steps: &[Option<&'static str>]| steps.iter().copied().enumerate().collect::<Vec<_>>();
		assert!(!has_adjacent_steps(&regs(&[])));
		assert!(!has_adjacent_steps(&regs(&[Some("a")])));
		assert!(!has_adjacent_steps(&regs(&[Some("a"), None, Some("b"), None, Some("c")])));
		assert!(has_adjacent_steps(&regs(&[None, Some("a"), Some("b"), None])));

		let separated = regs(&[Some("a"), None, Some("b")]);
		let fusions = vec![fusion("ab", &["a", "b"])];
		assert!(!has_adjacent_steps(&separated));
		assert_eq!(plan(&separated, &fusions), plan(&separated, &[]));
	}
}
