use std::io::Read as _;

use ghi::{context::ContextCreate as _, submission::command_buffer::CommonCommandBufferMode as _};

use crate::rendering::{
	RenderFeature, RenderPass, Sink,
	render_pass::{RenderPassBuilder, RenderPassReturn, simple_tile},
	shaders::lookup_textures::create_lookup_texture,
};

const AREA_TEXTURE_WIDTH: u32 = 160;
const AREA_TEXTURE_HEIGHT: u32 = 560;
const AREA_TEXTURE_BYTE_COUNT: usize = AREA_TEXTURE_WIDTH as usize * AREA_TEXTURE_HEIGHT as usize * 2;
const SEARCH_TEXTURE_WIDTH: u32 = 64;
const SEARCH_TEXTURE_HEIGHT: u32 = 16;
const SEARCH_TEXTURE_BYTE_COUNT: usize = SEARCH_TEXTURE_WIDTH as usize * SEARCH_TEXTURE_HEIGHT as usize;
const AREA_TEXTURE: &str = include_str!("../../../../assets/rendering/smaa/area-texture.zlib.b64");
const SEARCH_TEXTURE: &str = include_str!("../../../../assets/rendering/smaa/search-texture.zlib.b64");

/// Decodes one vendored reference LUT while constructing the sink-local pass.
fn decode_lookup_texture(encoded: &str, expected_byte_count: usize, name: &str) -> Vec<u8> {
	let compact = encoded.bytes().filter(|byte| !byte.is_ascii_whitespace()).collect::<Vec<_>>();
	let compressed = base64::decode(compact).unwrap_or_else(|error| {
		panic!("Failed to decode the SMAA {name}. The most likely cause is a damaged vendored LUT: {error}")
	});
	let mut decoder = flate2::read::ZlibDecoder::new(compressed.as_slice());
	let mut pixels = Vec::with_capacity(expected_byte_count);
	decoder.read_to_end(&mut pixels).unwrap_or_else(|error| {
		panic!("Failed to decompress the SMAA {name}. The most likely cause is a damaged vendored LUT: {error}")
	});

	assert_eq!(
		pixels.len(),
		expected_byte_count,
		"Invalid SMAA {name} size. The most likely cause is a LUT that does not match the reference texture dimensions."
	);
	pixels
}

/// The `SmaaPass` struct provides complete spatial SMAA 1x for one render sink.
///
/// Install it after the scene pass that finalizes the desired `main` color input.
/// The pass uses the reference area and search maps for orthogonal and diagonal
/// patterns, applies corner handling, and resolves into a separate `main` target.
/// It intentionally excludes temporal reprojection and multisample modes.
pub struct SmaaPass {
	edge_pass: simple_tile::Pass,
	/// The edge pass's push constant: 1 when the sink has a `depth` target that lowers the threshold at depth edges.
	predicated: u32,
	resolve_pass: simple_tile::Pass,
	/// The GPU counters of the edge and resolve stages, reported as `stage.smaa-edges` and `stage.smaa-resolve`.
	counters: [ghi::CounterHandle; 2],
}

/// The `SmaaSharedResources` struct holds the immutable SMAA area and search lookup textures and linear sampler shared
/// across every sink's [`SmaaPass`].
#[derive(Clone, Copy)]
struct SmaaSharedResources {
	area_texture: ghi::ImageHandle,
	search_texture: ghi::ImageHandle,
	sampler: ghi::SamplerHandle,
}

impl SmaaPass {
	/// Creates a sink-local SMAA pass and remaps `main` for later passes.
	pub fn new(render_pass_builder: &mut RenderPassBuilder<'_>) -> Self {
		let shared = Self::upload_shared(render_pass_builder);
		Self::with_shared(render_pass_builder, shared)
	}

	/// Decodes and uploads the immutable SMAA area and search lookup textures and creates their shared sampler.
	fn upload_shared(render_pass_builder: &mut RenderPassBuilder<'_>) -> SmaaSharedResources {
		let (context, pending) = render_pass_builder.context_and_pending();
		let area_pixels = decode_lookup_texture(AREA_TEXTURE, AREA_TEXTURE_BYTE_COUNT, "area texture");
		let area_texture = create_lookup_texture(
			context,
			pending,
			ghi::resources::image::Builder::new(ghi::Formats::RG8UNORM, ghi::Uses::Image)
				.name("SMAA Area Texture")
				.extent(utils::Extent::rectangle(AREA_TEXTURE_WIDTH, AREA_TEXTURE_HEIGHT)),
			&area_pixels,
		);
		let search_pixels = decode_lookup_texture(SEARCH_TEXTURE, SEARCH_TEXTURE_BYTE_COUNT, "search texture");
		let search_texture = create_lookup_texture(
			context,
			pending,
			ghi::resources::image::Builder::new(ghi::Formats::R8UNORM, ghi::Uses::Image)
				.name("SMAA Search Texture")
				.extent(utils::Extent::rectangle(SEARCH_TEXTURE_WIDTH, SEARCH_TEXTURE_HEIGHT)),
			&search_pixels,
		);
		let sampler = context.build_sampler(ghi::resources::sampler::Builder::new());
		SmaaSharedResources {
			area_texture,
			search_texture,
			sampler,
		}
	}

	/// Creates a sink-local SMAA pass bound to previously uploaded shared lookup textures and sampler.
	fn with_shared(render_pass_builder: &mut RenderPassBuilder<'_>, shared: SmaaSharedResources) -> Self {
		let source = render_pass_builder.read_from("main");
		// Depth edges lower the edge threshold. A sink without depth binds `main` in its place and turns the test off.
		let depth = render_pass_builder.try_read_from("depth");
		let predicated = u32::from(depth.is_some());
		let depth = depth.unwrap_or(source);
		let main_format = render_pass_builder.format_of("main");
		// Both passes write tile outputs. The builder gives `main`'s replacement the uses that needs, and the edges take
		// them here.
		let output = render_pass_builder
			.create_main_render_target(ghi::resources::image::Builder::new(main_format, ghi::Uses::Image).name("SMAA Output"));

		let edge_uses = simple_tile::output_uses(&*render_pass_builder.context());
		let edges = render_pass_builder.create_render_target(
			ghi::resources::image::Builder::new(ghi::Formats::RG8UNORM, ghi::Uses::Image | edge_uses).name("SMAA Edges"),
		);

		let edge_pipeline = render_pass_builder.tile_pipeline(
			"SMAA Edge Detection",
			"byte_engine/rendering/smaa/edge-detection.pipeline",
			&[ghi::Formats::RG8UNORM],
		);
		let resolve_pipeline = render_pass_builder.tile_pipeline(
			"SMAA Blend and Neighborhood",
			"byte_engine/rendering/smaa/blend-weights.pipeline",
			&[output.format()],
		);

		let edge_pass = edge_pipeline.bind(
			"SMAA Edge Descriptor Set",
			&[
				simple_tile::Resource::combined_image_sampler("source", source, shared.sampler, ghi::Layouts::Read),
				simple_tile::Resource::combined_image_sampler("depth", depth, shared.sampler, ghi::Layouts::Read),
			],
			&[simple_tile::Output::new("edges", ghi::BaseImageHandle::from(edges))],
		);
		let resolve_pass = resolve_pipeline.bind(
			"SMAA Resolve Descriptor Set",
			&[
				simple_tile::Resource::combined_image_sampler("source", source, shared.sampler, ghi::Layouts::Read),
				simple_tile::Resource::combined_image_sampler("edges", edges, shared.sampler, ghi::Layouts::Read),
				simple_tile::Resource::combined_image_sampler(
					"area_texture",
					shared.area_texture,
					shared.sampler,
					ghi::Layouts::Read,
				),
				simple_tile::Resource::combined_image_sampler(
					"search_texture",
					shared.search_texture,
					shared.sampler,
					ghi::Layouts::Read,
				),
			],
			&[simple_tile::Output::new("result", output)],
		);

		let counters = ["smaa-edges", "smaa-resolve"].map(|name| render_pass_builder.create_gpu_counter(name));

		Self {
			edge_pass,
			predicated,
			resolve_pass,
			counters,
		}
	}
}

/// The `Smaa` struct registers subpixel morphological antialiasing, sharing its immutable lookup textures across every
/// sink's [`SmaaPass`].
///
/// Register it with `crate::rendering::Renderer::add_render_pass`, or with
/// `crate::application::graphics::GraphicsApplication::setup_smaa_render_pass`.
#[derive(Default)]
pub struct Smaa {
	shared: Option<SmaaSharedResources>,
}

impl Smaa {
	/// Creates an SMAA render feature whose lookup textures and sampler upload once on the first sink.
	///
	/// Register the returned feature with `crate::rendering::Renderer::add_render_pass`.
	pub fn new() -> Self {
		Self::default()
	}
}

impl RenderFeature for Smaa {
	type Pass = SmaaPass;

	fn name(&self) -> &'static str {
		"smaa"
	}

	fn create_pass(&mut self, builder: &mut RenderPassBuilder) -> SmaaPass {
		let shared = *self.shared.get_or_insert_with(|| SmaaPass::upload_shared(builder));
		SmaaPass::with_shared(builder, shared)
	}
}

impl RenderPass<Smaa> for SmaaPass {
	fn prepare<'a>(
		&mut self,
		_feature: &mut Smaa,
		frame: &mut ghi::implementation::Frame,
		sink: &Sink,
		frame_allocator: &'a bumpalo::Bump,
	) -> Option<RenderPassReturn<'a>> {
		let edge_pass = self.edge_pass.ready(frame)?;
		let resolve_pass = self.resolve_pass.ready(frame)?;
		let extent = sink.extent();
		let [edge_counter, resolve_counter] = self.counters;
		let predicated = self.predicated;

		Some(crate::rendering::render_pass::allocate_render_command(
			frame_allocator,
			move |command_buffer| {
				command_buffer.region(
					|label| label.write_str("SMAA"),
					|command_buffer| {
						command_buffer.counter(edge_counter, |command_buffer| {
							edge_pass.record_with_constant(command_buffer, extent, Some(predicated))
						});
						command_buffer.counter(resolve_counter, |command_buffer| resolve_pass.record(command_buffer, extent));
					},
				);
			},
		))
	}
}

#[cfg(test)]
mod tests {
	use besl::vm::{DescriptorBindings, Texture};

	use super::*;
	use crate::rendering::shaders::shader_vm_test::{
		PIXEL_TILE, assert_rgba_close, compile_source, empty_image, rgba, tile_config, tile_lanes,
	};

	const EDGE_SHADER: &str = include_str!("../../../../assets/rendering/smaa/edge-detection.besl");
	const RESOLVE_SHADER: &str = include_str!("../../../../assets/rendering/smaa/blend-weights.besl");
	/// Runs every lane of the SMAA tile whose top-left pixel is `origin`, over outputs of `extent`.
	fn run_tile(
		program: &besl::vm::ExecutableProgram,
		descriptors: &mut DescriptorBindings<'_>,
		origin: [u32; 2],
		extent: [u32; 2],
	) -> Result<(), besl::vm::VmError> {
		let position = [origin[0] / PIXEL_TILE, origin[1] / PIXEL_TILE];
		program.run_workgroup(
			descriptors,
			&tile_config(position, PIXEL_TILE, extent),
			&tile_lanes(position, PIXEL_TILE),
		)
	}

	/// Runs SMAA edge detection over the `width` by `height` image `texels`, which fits one tile, predicated on `depth`
	/// when there is one, as a sink with a `depth` target runs it, and returns the edges.
	fn edges(texels: &[[f32; 4]], width: u32, depth: Option<&[[f32; 4]]>) -> Texture {
		let height = texels.len() as u32 / width;
		let mut source = Texture::from_texels(width, height, texels);
		let mut result = empty_image(width, height);
		let program = compile_source(EDGE_SHADER);
		let mut push_constant = program.push_constant_buffer();
		push_constant
			.write("predicated", besl::vm::Value::U32(u32::from(depth.is_some())))
			.expect("SMAA edge push constant");
		// A sink without depth binds another image in depth's place, which the shader never reads.
		let mut depth = match depth {
			Some(depth) => Texture::from_texels(width, height, depth),
			None => Texture::from_texels(1, 1, &[[0.0; 4]]),
		};
		let mut descriptors = program.bindings();
		descriptors.bind_texture("source", &mut source);
		descriptors.bind_texture("depth", &mut depth);
		descriptors.bind_push_constant(&mut push_constant);
		descriptors.bind_output_image(0, &mut result);
		run_tile(&program, &mut descriptors, [0, 0], [width, height])
			.expect("Failed to execute the SMAA edge tile. The most likely cause is invalid shared-cache synchronization.");
		result
	}

	/// Executes the fused reference-weight and neighborhood resolve for one tile over outputs of `extent`.
	fn run_resolve_tile(
		source: &mut Texture,
		edges: &mut Texture,
		area: &mut Texture,
		search: &mut Texture,
		result: &mut Texture,
		origin: [u32; 2],
		extent: [u32; 2],
	) {
		let program = compile_source(RESOLVE_SHADER);
		let mut descriptors = program.bindings();
		descriptors.bind_texture("source", source);
		descriptors.bind_texture("edges", edges);
		descriptors.bind_texture("area_texture", area);
		descriptors.bind_texture("search_texture", search);
		descriptors.bind_output_image(0, result);
		run_tile(&program, &mut descriptors, origin, extent)
			.expect("Failed to execute the fused SMAA tile. The most likely cause is invalid shared-cache synchronization.");
	}

	/// Builds one VM edge texel in the production RG8 layout: the west flag in red and the north flag in green.
	fn edge_texel(west: bool, north: bool) -> [f32; 4] {
		[f32::from(u8::from(west)), f32::from(u8::from(north)), 0.0, 0.0]
	}

	/// Expands a normalized byte LUT into the VM's RGBA texture representation.
	fn vm_lookup_texture(bytes: &[u8], width: u32, height: u32, channels: usize) -> Texture {
		let mut texture = Texture::new(width, height).expect("Failed to create an SMAA VM LUT fixture.");
		for index in 0..(width as usize * height as usize) {
			let red = bytes[index * channels] as f32 / 255.0;
			let green = if channels > 1 {
				bytes[index * channels + 1] as f32 / 255.0
			} else {
				0.0
			};
			texture
				.write([(index as u32) % width, (index as u32) / width], [red, green, 0.0, 1.0])
				.expect("Failed to initialize an SMAA VM LUT texel.");
		}
		texture
	}

	/// Resolves a square image of `extent` with the reference lookup textures, running every tile that covers it.
	fn resolve_with_reference_lookups(extent: u32, source_texels: &[[f32; 4]], edge_texels: &[[f32; 4]]) -> Texture {
		let area_bytes = decode_lookup_texture(AREA_TEXTURE, AREA_TEXTURE_BYTE_COUNT, "area texture");
		let search_bytes = decode_lookup_texture(SEARCH_TEXTURE, SEARCH_TEXTURE_BYTE_COUNT, "search texture");
		let mut source = Texture::from_texels(extent, extent, source_texels);
		let mut edges = Texture::from_texels(extent, extent, edge_texels);
		let mut area = vm_lookup_texture(&area_bytes, AREA_TEXTURE_WIDTH, AREA_TEXTURE_HEIGHT, 2);
		let mut search = vm_lookup_texture(&search_bytes, SEARCH_TEXTURE_WIDTH, SEARCH_TEXTURE_HEIGHT, 1);
		let mut result = empty_image(extent, extent);
		for y in (0..extent).step_by(PIXEL_TILE as usize) {
			for x in (0..extent).step_by(PIXEL_TILE as usize) {
				run_resolve_tile(
					&mut source,
					&mut edges,
					&mut area,
					&mut search,
					&mut result,
					[x, y],
					[extent, extent],
				);
			}
		}
		result
	}

	/// Calculates a stable FNV-1a fingerprint for vendored reference data.
	fn fnv1a(bytes: &[u8]) -> u64 {
		bytes.iter().fold(0xcbf29ce484222325, |hash, byte| {
			(hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
		})
	}

	/// Edge detection rejects constant regions, keeps dominant edges on each axis, judges steps as a tone mapper shows
	/// them, and finds hue edges that luma alone can't.
	#[test]
	fn smaa_edge_besl_vm_rejects_constant_regions_and_keeps_dominant_edges() {
		let gray = |values: [f32; 5]| values.map(|value| [value, value, value, 1.0]);
		// A grey and a warm color with the same luma 0.3, which luma edge detection can't tell apart.
		let (grey, warm) = ([0.3, 0.3, 0.3, 1.0], [0.6, 0.2108, 0.3, 1.0]);
		for (row, expected) in [
			(gray([0.4; 5]), 0.0),
			(gray([0.0, 0.0, 1.0, 0.8, 0.8]), 1.0),
			// Steps are judged as a tone mapper shows them: a dim shadow step is an edge, a wide highlight step is not.
			(gray([0.01, 0.01, 0.04, 0.04, 0.04]), 1.0),
			(gray([8.0, 8.0, 10.0, 10.0, 10.0]), 0.0),
			([grey, grey, warm, warm, warm], 1.0),
		] {
			assert_rgba_close(rgba(&edges(&row, 5, None), [2, 0]), [expected, 0.0, 0.0, 0.0], 0.0);
		}

		let (black, white) = ([0.0, 0.0, 0.0, 1.0], [1.0; 4]);
		let north_only = [[black; 3], [white; 3], [white; 3]].concat();
		assert_rgba_close(rgba(&edges(&north_only, 3, None), [1, 1]), [0.0, 1.0, 0.0, 0.0], 0.0);
		let both = [[black; 3], [black, white, white], [black, white, white]].concat();
		assert_rgba_close(rgba(&edges(&both, 3, None), [1, 1]), [1.0, 1.0, 0.0, 0.0], 0.0);
	}

	#[test]
	fn smaa_edge_besl_vm_lowers_the_threshold_only_at_depth_edges() {
		// Perceptual greys 0.447 and 0.487: a 0.04 step, between the depth-edge threshold 0.03 and the usual 0.05.
		let faint = [0.25, 0.25, 0.3113, 0.3113, 0.3113].map(|value| [value, value, value, 1.0]);
		let depths = |values: [f32; 5]| values.map(|value| [value, 0.0, 0.0, 1.0]);
		for (depth, expected) in [
			(None, 0.0),
			(Some(depths([0.5; 5])), 0.0),
			(Some(depths([0.5, 0.5, 0.2, 0.2, 0.2])), 1.0),
			// Background pixels at reverse-Z depth 0 don't form a depth edge with each other.
			(Some(depths([0.0; 5])), 0.0),
		] {
			let edges = edges(&faint, 5, depth.as_ref().map(|depth| depth.as_slice()));
			assert_rgba_close(rgba(&edges, [2, 0]), [expected, 0.0, 0.0, 0.0], 0.0);
		}
	}

	#[test]
	fn smaa_reference_luts_keep_their_canonical_payloads() {
		let area = decode_lookup_texture(AREA_TEXTURE, AREA_TEXTURE_BYTE_COUNT, "area texture");
		let search = decode_lookup_texture(SEARCH_TEXTURE, SEARCH_TEXTURE_BYTE_COUNT, "search texture");

		assert_eq!(fnv1a(&area), 0x247a58bbba65292d);
		assert_eq!(fnv1a(&search), 0x21c1fcf0aa631065);
	}

	/// The fused resolve blends a black center toward its white neighbors along a diagonal staircase, through the
	/// diagonal lookup, and along an orthogonal line, through the area lookup.
	#[test]
	fn smaa_fused_resolve_besl_vm_blends_diagonal_and_orthogonal_edges() {
		let mut diagonal = [[0.0; 4]; 81];
		for offset in -3_i32..=3 {
			diagonal[((4 - offset) * 9 + 4 + offset) as usize] = edge_texel(true, true);
		}
		let mut orthogonal = [[0.0; 4]; 81];
		for x in 1..=7 {
			orthogonal[4 * 9 + x] = edge_texel(false, true);
		}
		orthogonal[4 * 9 + 1] = edge_texel(true, true);
		orthogonal[4 * 9 + 8] = edge_texel(true, false);
		let mut source_texels = [[1.0, 1.0, 1.0, 1.0]; 81];
		source_texels[4 * 9 + 4] = [0.0, 0.0, 0.0, 1.0];
		for (name, edge_texels) in [("diagonal", diagonal), ("orthogonal", orthogonal)] {
			let resolved = rgba(&resolve_with_reference_lookups(9, &source_texels, &edge_texels), [4, 4]);
			assert!(
				resolved[..3].iter().all(|channel| *channel > 0.0) && resolved[3] == 1.0,
				"The fused {name} resolve must blend the black center toward its white neighbors: {resolved:?}"
			);
		}
	}

	#[test]
	fn smaa_fused_resolve_besl_vm_copies_unblended_partial_tiles() {
		let mut source_texels = [[0.0, 0.0, 0.0, 1.0]; 17 * 9];
		for y in 0..9 {
			for x in 0..17 {
				source_texels[y * 17 + x] = [x as f32 / 16.0, y as f32 / 8.0, (x + y) as f32 / 24.0, 1.0];
			}
		}
		let mut source = Texture::from_texels(17, 9, &source_texels);
		let mut edges = empty_image(17, 9);
		let mut area = Texture::from_texels(1, 1, &[[0.0, 0.0, 0.0, 1.0]]);
		let mut search = Texture::from_texels(1, 1, &[[0.0, 0.0, 0.0, 1.0]]);
		let mut result = empty_image(17, 9);
		// The second tile holds only the last column, so both partial tiles run.
		for origin in [[0, 0], [16, 0]] {
			run_resolve_tile(&mut source, &mut edges, &mut area, &mut search, &mut result, origin, [17, 9]);
		}
		for y in 0..9 {
			for x in 0..17 {
				assert_rgba_close(rgba(&result, [x, y]), source_texels[(y * 17 + x) as usize], 0.0);
			}
		}
	}

	/// Verifies that resolving a rectangle and its transpose gives transposed results. SMAA treats both axes alike, so
	/// a corner pixel, which has a north and a west edge, must blend by its west weights as it does by its north ones.
	#[test]
	fn smaa_fused_resolve_besl_vm_resolves_transposed_rectangles_transposed() {
		const EXTENT: u32 = 16;
		/// Builds the source and edges of a gray `width` by `height` rectangle at [4, 4] on black.
		fn rectangle(width: u32, height: u32) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
			let inside = |x: u32, y: u32| (4..4 + width).contains(&x) && (4..4 + height).contains(&y);
			let mut source_texels = Vec::with_capacity((EXTENT * EXTENT) as usize);
			let mut edge_texels = Vec::with_capacity((EXTENT * EXTENT) as usize);
			for y in 0..EXTENT {
				for x in 0..EXTENT {
					let west = x > 0 && inside(x, y) != inside(x - 1, y);
					let north = y > 0 && inside(x, y) != inside(x, y - 1);
					edge_texels.push(edge_texel(west, north));
					let value = if inside(x, y) { 0.5 } else { 0.0 };
					source_texels.push([value, value, value, 1.0]);
				}
			}
			(source_texels, edge_texels)
		}

		for (width, height) in [(5, 3), (6, 2), (8, 4)] {
			let (source_texels, edge_texels) = rectangle(width, height);
			let wide = resolve_with_reference_lookups(EXTENT, &source_texels, &edge_texels);
			let (source_texels, edge_texels) = rectangle(height, width);
			let tall = resolve_with_reference_lookups(EXTENT, &source_texels, &edge_texels);
			for y in 0..EXTENT {
				for x in 0..EXTENT {
					let (wide_value, tall_value) = (rgba(&wide, [x, y])[0], rgba(&tall, [y, x])[0]);
					assert!(
						(wide_value - tall_value).abs() <= 0.0005,
						"Pixel [{x}, {y}] of a {width}x{height} rectangle resolved to {wide_value}, but the same pixel of its \
						 transpose resolved to {tall_value}. The most likely cause is a corner pixel that dropped its west \
						 weights. Check that smaa/blend-weights.besl skips the west search only when a diagonal owns the pixel."
					);
				}
			}
		}
	}
}
