//! Shared fixtures for executing production rendering shaders through the BESL VM.

use besl::vm::{Buffer, DescriptorBindings, ExecutableProgram, ExecutionConfig, Lane, Texture, TileInvocation};

const TEST_INSTRUCTION_LIMIT: usize = 4_000_000;
const TEST_CALL_DEPTH_LIMIT: usize = 128;

/// A column-major identity matrix in the BESL VM representation.
pub(crate) const IDENTITY_MATRIX: [f32; 16] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];

/// Converts a row-major matrix to the column-major element order the BESL VM multiplies with.
pub(crate) fn column_major(matrix: maths_rs::Mat4f) -> [f32; 16] {
	std::array::from_fn(|index| matrix[(index % 4) * 4 + index / 4])
}

/// Reads one checked-in rendering shader. `asset` is its path under `assets/rendering`, such as `bloom/extract.besl`.
///
/// Link the result, alone or with a test's own declarations, through [`link_program`] or [`with_engine_modules`],
/// which attach the modules its `use` declarations name.
pub(crate) fn asset_source(asset: &str) -> String {
	let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
		.join("assets/rendering")
		.join(asset);
	std::fs::read_to_string(&path).unwrap_or_else(|error| {
		panic!(
			"Failed to read {}: {error}. The most likely cause is a test naming a shader that does not exist.",
			path.display()
		)
	})
}

/// Parses `source`, a checked-in shader or a test's stand-in for one, and attaches the modules from the asset root
/// it names, read from the engine's `assets` directory as `byte_engine/...`, as baking attaches them.
///
/// Next, pass the result to [`besl::lex`]. The modules are kept for the rest of the test run.
pub(crate) fn with_engine_modules(source: &str) -> besl::parser::Node<'static> {
	let source: &'static str = source.to_string().leak();
	let failed = |error: besl::CompilationError| -> ! {
		panic!(
			"Failed to load the modules of a test shader: {error:?}. The most likely cause is a `use` that names a module file that does not exist."
		)
	};
	let read = |file: &str| {
		let file = file.strip_prefix("byte_engine/")?;
		std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets").join(file)).ok()
	};
	let modules: &'static [besl::LoadedModule] =
		Vec::leak(besl::ModuleLoader::load(source, read).unwrap_or_else(|error| failed(error)));
	let mut program = besl::parse(source).unwrap_or_else(|error| {
		panic!("Failed to parse a test shader: {error:?}. The most likely cause is invalid BESL syntax.")
	});
	besl::attach_modules(&mut program, modules).unwrap_or_else(|error| failed(error));
	program
}

/// Links one checked-in BESL shader, with the modules it names, through the frontend production baking uses.
///
/// Returns the program rather than its `main`, because the program owns every function it calls. Pass the result to
/// [`compile`].
pub(crate) fn link_program<'b>(builtins: &'b besl::Builtins, source: &str, name: &str) -> besl::Program<'b> {
	let program = besl::lex(builtins, with_engine_modules(source)).unwrap_or_else(|error| {
		panic!("Failed to link {name}: {error:?}. The most likely cause is invalid syntax in the checked-in BESL asset.")
	});
	program.get_main().unwrap_or_else(|| {
		panic!("Missing {name} entry point. The most likely cause is that the checked-in BESL asset has no `main` function.")
	});
	program
}

/// Links the pixel chain of the checked-in pixel shaders `steps`, each a path under `assets/rendering` such as
/// `lut/apply.besl`, through the generator baking uses, with the engine's common module.
///
/// One step links as a step bakes alone; several link as their fusion bakes, with the step mask in its push constant
/// `steps`. The generated `main` reads `main` through the texture `source` and writes output 0. Pass the result to
/// [`compile`].
pub(crate) fn link_pixel_chain<'b>(builtins: &'b besl::Builtins, steps: &[&str]) -> besl::Program<'b> {
	use resource_management::shader::pixel_chain::{self, ChainFile};

	let assets = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets");
	let sources = steps.iter().map(|step| asset_source(step)).collect::<Vec<_>>();
	let sources = sources.iter().map(String::as_str).collect::<Vec<_>>();
	let read = |file: ChainFile<'_>| match file {
		ChainFile::Root(path) => std::fs::read_to_string(assets.join(path.strip_prefix("byte_engine/")?)).ok(),
		ChainFile::BesideStep(index, path) => {
			std::fs::read_to_string(assets.join("rendering").join(steps[index]).parent()?.join(path)).ok()
		}
		ChainFile::Step(_) | ChainFile::Missing => None,
	};
	let (wrapper, modules) = pixel_chain::assemble(&sources, read)
		.unwrap_or_else(|error| panic!("Failed to generate the pixel chain of {steps:?}: {error}"));
	// The linked program borrows its sources for the rest of the test run.
	let wrapper: &'static str = wrapper.leak();
	let modules: &'static [besl::LoadedModule] = Vec::leak(modules);
	let mut program = pixel_chain::program(wrapper, modules)
		.unwrap_or_else(|error| panic!("Failed to parse the pixel chain of {steps:?}: {error}"));
	program.add(crate::rendering::shaders::common_shader_generator::common_shader_module().to_vec());
	besl::lex(builtins, program).unwrap_or_else(|error| {
		panic!(
			"Failed to link the pixel chain of {steps:?}: {error:?}. The most likely cause is invalid syntax in a step shader."
		)
	})
}

/// Compiles the exact production shader entry point for a VM runtime test.
pub(crate) fn compile(program: &besl::Program) -> ExecutableProgram {
	ExecutableProgram::compile(program).expect(
		"Failed to compile a production shader with the BESL VM. The most likely cause is missing VM support for shader syntax.",
	)
}

/// Links the checked-in shader `source` with the engine's common module and compiles it for the VM.
pub(crate) fn compile_source(source: &str) -> ExecutableProgram {
	compile(&crate::rendering::render_pass::simple_compute::compile_test_program(
		&besl::Builtins::new(),
		source,
	))
}

/// Links the pixel chain of `steps`, as [`link_pixel_chain`] does, and compiles it for the VM.
pub(crate) fn compile_pixel_chain(steps: &[&str]) -> ExecutableProgram {
	compile(&link_pixel_chain(&besl::Builtins::new(), steps))
}

/// Overwrites `buffer` with the raw bytes of a `#[repr(C)]` `Pod` value whose layout matches the shader buffer's.
pub(crate) fn write_pod<T: bytemuck::Pod>(buffer: &mut Buffer, value: &T) {
	buffer.write_bytes(bytemuck::bytes_of(value)).expect(
		"Failed to write a Pod value into a VM buffer. The most likely cause is a layout size mismatch between the Rust struct and the BESL buffer.",
	);
}

/// Overwrites an array `buffer` with the raw bytes of a slice of `#[repr(C)]` `Pod` elements whose layout matches the
/// shader buffer's.
pub(crate) fn write_pod_slice<T: bytemuck::Pod>(buffer: &mut Buffer, values: &[T]) {
	buffer.write_bytes(bytemuck::cast_slice(values)).expect(
		"Failed to write a Pod slice into a VM buffer. The most likely cause is a layout size or element count mismatch between the Rust slice and the BESL buffer.",
	);
}

/// Creates a zero-initialized image used as a shader output target.
pub(crate) fn empty_image(width: u32, height: u32) -> Texture {
	Texture::new(width, height).expect("Failed to create a VM image. The most likely cause is a zero-sized test fixture.")
}

/// Returns the limits production shader fixtures run within, so a runaway shader fails its test instead of hanging
/// it.
///
/// Pass it, with a [`Lane`] for each invocation, to [`ExecutableProgram::run_lane`] or
/// [`ExecutableProgram::run_workgroup`]. For a tile shader, use [`tile_config`].
pub(crate) fn config() -> ExecutionConfig {
	ExecutionConfig {
		instruction_limit: TEST_INSTRUCTION_LIMIT,
		call_depth_limit: TEST_CALL_DEPTH_LIMIT,
		..ExecutionConfig::default()
	}
}

/// Returns the limits of [`config`] for a workgroup that runs tile `position` of a tile shader, `tile` pixels wide,
/// over outputs of `extent`.
///
/// Bind each output image with [`DescriptorBindings::bind_output_image`], and run the lanes of [`tile_lanes`].
pub(crate) fn tile_config(position: [u32; 2], tile: u32, extent: [u32; 2]) -> ExecutionConfig {
	ExecutionConfig {
		tile: Some(TileInvocation {
			size: tile,
			position,
			extent,
		}),
		..config()
	}
}

/// The tile of the production tile shaders that run one lane per pixel, as their `.besl.bead` files declare it.
pub(crate) const PIXEL_TILE: u32 = 16;

/// Returns the `width` x `width` lanes of tile shader tile `position`, in row-major order, for
/// [`ExecutableProgram::run_workgroup`] with the tile's [`tile_config`].
pub(crate) fn tile_lanes(position: [u32; 2], width: u32) -> Vec<Lane> {
	(0..width * width)
		.map(|lane| Lane {
			thread_idx: lane,
			thread_id: [position[0] * width + lane % width, position[1] * width + lane / width],
			..Lane::default()
		})
		.collect()
}

/// Returns the position of every tile of a `tile`-pixel grid over outputs of `extent`, row by row.
pub(crate) fn tiles(tile: u32, extent: [u32; 2]) -> impl Iterator<Item = [u32; 2]> {
	(0..extent[1].div_ceil(tile)).flat_map(move |y| (0..extent[0].div_ceil(tile)).map(move |x| [x, y]))
}

/// Executes the invocation of a tile shader with one lane per pixel that writes `pixel`, over outputs of `extent` in
/// `tile`-pixel tiles.
pub(crate) fn run_pixel(
	program: &ExecutableProgram,
	descriptors: &mut DescriptorBindings<'_>,
	pixel: [u32; 2],
	tile: u32,
	extent: [u32; 2],
) {
	let lane = Lane {
		thread_idx: (pixel[1] % tile) * tile + pixel[0] % tile,
		thread_id: pixel,
		..Lane::default()
	};
	let config = tile_config([pixel[0] / tile, pixel[1] / tile], tile, extent);
	program.run_lane(descriptors, &config, lane).expect(
		"Failed to execute a production tile shader with the BESL VM. The most likely cause is missing runtime support or an invalid fixture binding.",
	);
}

/// Executes one bounded shader invocation at the requested two-dimensional thread coordinate.
pub(crate) fn run_at(program: &ExecutableProgram, descriptors: &mut DescriptorBindings<'_>, thread_id: [u32; 2]) {
	let lane = Lane {
		thread_id,
		..Lane::default()
	};
	program.run_lane(descriptors, &config(), lane).expect(
		"Failed to execute a production shader with the BESL VM. The most likely cause is missing runtime support or an invalid fixture binding.",
	);
}

/// Reads one float RGBA texel from a VM texture.
pub(crate) fn rgba(texture: &Texture, coordinate: [u32; 2]) -> [f32; 4] {
	texture.fetch(coordinate).expect(
		"Failed to read a VM texel. The most likely cause is an out-of-bounds assertion coordinate or an integer image read as float RGBA.",
	)
}

/// Compares finite RGBA values component by component with a caller-selected tolerance.
pub(crate) fn assert_rgba_close(actual: [f32; 4], expected: [f32; 4], tolerance: f32) {
	for (channel, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
		assert!(
			actual.is_finite() && (actual - expected).abs() <= tolerance,
			"Unexpected VM shader output in channel {channel}: expected {expected}, found {actual}. The most likely cause is a shader regression or incorrect VM semantics."
		);
	}
}

/// The tile of the image-transform shaders, as their `.besl.bead` files declare it.
const IMAGE_TRANSFORM_TILE: u32 = 16;

/// Runs a one-texel pixel chain of steps that take no layer, as [`link_pixel_chain`] links them, and returns the
/// written color.
///
/// Image-transform steps share this: it binds a 1x1 `source` and a 1x1 result to output 0, then reads the single
/// output texel back.
pub(crate) fn run_image_transform_vm(program: &ExecutableProgram, source_color: [f32; 4]) -> [f32; 4] {
	let mut source = Texture::from_texels(1, 1, &[source_color]);
	let mut result = empty_image(1, 1);
	let mut descriptors = program.bindings();
	descriptors.bind_texture("source", &mut source);
	descriptors.bind_output_image(0, &mut result);
	run_pixel(program, &mut descriptors, [0, 0], IMAGE_TRANSFORM_TILE, [1, 1]);
	rgba(&result, [0, 0])
}
