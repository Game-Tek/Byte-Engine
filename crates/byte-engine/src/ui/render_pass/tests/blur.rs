//! Tests of the backdrop blur chain in the BESL VM.

use super::*;

fn blur_filter_push_constant(executable: &ExecutableProgram, push: UiBlurFilterPush) -> Buffer {
	let mut push_constant = executable.push_constant_buffer();
	for (name, value) in [
		("filter_data", Value::Vec4F(push.filter_data)),
		("origin", Value::Vec2U(push.origin)),
		("extent", Value::Vec2U(push.extent)),
		("pair_weights_0_3", Value::Vec4F(push.pair_weights_0_3)),
		("pair_weights_4_7", Value::Vec4F(push.pair_weights_4_7)),
		("pair_weights_8_10", Value::Vec4F(push.pair_weights_8_10_pad)),
		("pair_offsets_0_3", Value::Vec4F(push.pair_offsets_0_3)),
		("pair_offsets_4_7", Value::Vec4F(push.pair_offsets_4_7)),
		("pair_offsets_8_10", Value::Vec4F(push.pair_offsets_8_10_pad)),
	] {
		push_constant.write(name, value).unwrap();
	}
	push_constant
}

fn blur_kernel_variance(kernel: UiBlurKernel) -> f32 {
	(0..UI_BLUR_GAUSSIAN_PAIR_COUNT)
		.map(|i| {
			let first = (i * 2 + 1) as f32;
			let (w, o) = (kernel.pair_weights[i], kernel.pair_offsets[i]);
			2.0 * (w * (first + 1.0 - o) * first * first + w * (o - first) * (first + 1.0) * (first + 1.0))
		})
		.sum()
}

fn blur_composite_vm() -> UiFragmentVm {
	UiFragmentVm::new(
		&[masked(
			UiPrimitive {
				bounds: [0.0, 0.0, 8.0, 4.0],
				a: [0.0, 0.0, 8.0, 4.0],
				header: UI_KIND_BLUR,
				data0: shape_bits(2.0, false, false),
				..UiPrimitive::default()
			},
			1,
		)],
		&[UiClipMaskEntry::NONE, UiClipMaskEntry { rect: [0.0, 0.0, 8.0, 4.0], ..UiClipMaskEntry::NONE }],
		None,
	)
}

fn run_blur_composite_window_vm(
	composite: &mut UiFragmentVm,
	full_blurred: &mut Texture,
	half_blurred: &mut Texture,
	pixel_position: [f32; 2],
	window: [u32; 2],
	resolution_mix: f32,
	feather_edges: [f32; 4],
) -> [f32; 4] {
	composite
		.primitives
		.write(Place::from(0).member("color"), Value::Vec4F16([1.0, 0.0, 0.0, resolution_mix].map(half::f16::from_f32)))
		.unwrap();
	composite.masks.write(Place::from(1).member("edges"), Value::Vec4F(feather_edges)).unwrap();
	composite.run(
		UiVaryings {
			pixel_position,
			backdrop_position: Some([pixel_position[0] - window[0] as f32, pixel_position[1] - window[1] as f32]),
			..UiVaryings::default()
		},
		&mut [("full_blurred_texture", 0, full_blurred), ("half_blurred_texture", 0, half_blurred)],
	)
}

fn run_blur_composite_vm(
	full_texels: &[[f32; 4]],
	full_extent: [u32; 2],
	half_texels: &[[f32; 4]],
	half_extent: [u32; 2],
	pixel_position: [f32; 2],
	resolution_mix: f32,
	feather_edges: [f32; 4],
) -> [f32; 4] {
	let mut full = Texture::from_texels(full_extent[0], full_extent[1], full_texels);
	let mut half = Texture::from_texels(half_extent[0], half_extent[1], half_texels);
	run_blur_composite_window_vm(&mut blur_composite_vm(), &mut full, &mut half, pixel_position, [0, 0], resolution_mix, feather_edges)
}

fn dispatch_blur_stage(
	executable: &ExecutableProgram,
	source: &mut Texture,
	result: &mut Texture,
	push_constant: &mut Buffer,
	coords: impl IntoIterator<Item = [u32; 2]>,
) {
	let mut descriptors = executable.bindings();
	descriptors.bind_texture("source_texture", source);
	descriptors.bind_image("result_texture", result);
	descriptors.bind_push_constant(push_constant);
	for coord in coords {
		run_at(executable, &mut descriptors, coord);
	}
}

fn region_coords(extent: Extent) -> impl Iterator<Item = [u32; 2]> {
	(0..extent.height()).flat_map(move |y| (0..extent.width()).map(move |x| [x, y]))
}

fn run_blur_downsample_region_vm(executable: &ExecutableProgram, source: &mut Texture, result: &mut Texture, region: UiPixelRegion) {
	let mut push = blur_region_push_constant(executable, region.origin, region.push_extent());
	dispatch_blur_stage(executable, source, result, &mut push, region_coords(region.extent));
}

fn run_blur_filter_region_vm(
	executable: &ExecutableProgram,
	source: &mut Texture,
	result: &mut Texture,
	kernel: UiBlurKernel,
	direction: [f32; 2],
	region: UiPixelRegion,
) {
	let mut push = blur_filter_push_constant(executable, kernel.push(direction, region));
	dispatch_blur_stage(executable, source, result, &mut push, region_coords(region.extent));
}

fn full_blur_region(extent: Extent) -> UiPixelRegion {
	UiPixelRegion { origin: [0, 0], extent }
}

struct BlurChainVm {
	downsample: ExecutableProgram,
	filter: ExecutableProgram,
	composite: UiFragmentVm,
}

impl BlurChainVm {
	fn new() -> Self {
		Self {
			downsample: compile_ui_blur_shader(UI_BLUR_DOWNSAMPLE_BESL),
			filter: compile_ui_blur_shader(UI_BLUR_FILTER_BESL),
			composite: blur_composite_vm(),
		}
	}

	fn chain(
		&self,
		source: &mut Texture,
		full: Option<(UiBlurKernel, UiBlurPathRegions)>,
		half: Option<(UiBlurKernel, UiBlurHalfPathRegions)>,
		[full_extent, half_extent]: [Extent; 2],
		image: impl Fn(Extent) -> Texture,
	) -> (Texture, Texture) {
		let (mut full_output, mut half_output) = (image(full_extent), image(half_extent));
		if let Some((kernel, regions)) = full {
			let mut scratch = image(full_extent);
			run_blur_filter_region_vm(&self.filter, source, &mut scratch, kernel, [1.0, 0.0], regions.horizontal);
			run_blur_filter_region_vm(&self.filter, &mut scratch, &mut full_output, kernel, [0.0, 1.0], regions.vertical);
		}
		if let Some((kernel, regions)) = half {
			let (mut half_source, mut scratch) = (image(half_extent), image(half_extent));
			run_blur_downsample_region_vm(&self.downsample, source, &mut half_source, regions.downsample);
			run_blur_filter_region_vm(&self.filter, &mut half_source, &mut scratch, kernel, [1.0, 0.0], regions.filter.horizontal);
			run_blur_filter_region_vm(&self.filter, &mut scratch, &mut half_output, kernel, [0.0, 1.0], regions.filter.vertical);
		}
		(full_output, half_output)
	}

	fn scanline(&mut self, texels: &[[f32; 4]], extent: Extent, radius: f32, display_scale: f32) -> Vec<[f32; 4]> {
		let (width, height) = (extent.width(), extent.height());
		let row = height / 2;
		if radius <= 0.0 {
			return texels[(row * width) as usize..((row + 1) * width) as usize].to_vec();
		}
		let sigma = blur_sigma((radius * display_scale).clamp(0.0, 64.0));
		let resolution_mix = blur_resolution_mix(sigma);
		let half_extent = blur_half_extent(extent);
		let whole = |e: Extent| UiBlurPathRegions { horizontal: full_blur_region(e), vertical: full_blur_region(e) };
		let half_regions = UiBlurHalfPathRegions { downsample: full_blur_region(half_extent), filter: whole(half_extent) };
		let (mut full_output, mut half_output) = self.chain(
			&mut Texture::from_texels(width, height, texels),
			blur_uses_full_resolution(resolution_mix).then(|| (UiBlurKernel::gaussian(sigma), whole(extent))),
			blur_uses_half_resolution(resolution_mix).then(|| (UiBlurKernel::gaussian(blur_half_sigma(sigma)), half_regions)),
			[extent, half_extent],
			|e| empty_image(e.width(), e.height()),
		);
		(0..width)
			.map(|x| run_blur_composite_window_vm(&mut self.composite, &mut full_output, &mut half_output, [x as f32 + 0.5, row as f32 + 0.5], [0, 0], resolution_mix, [0.0; 4]))
			.collect()
	}
}

#[derive(Clone, Copy)]
enum BlurChainPattern {
	Impulse,
	ThinLine,
	Checkerboard,
	Constant,
}

fn blur_chain_fixture(pattern: BlurChainPattern, extent: Extent) -> Vec<[f32; 4]> {
	let mut texels = vec![[0.0, 0.0, 0.0, 1.0]; (extent.width() * extent.height()) as usize];
	for y in 0..extent.height() {
		for x in 0..extent.width() {
			texels[(y * extent.width() + x) as usize] = match pattern {
				BlurChainPattern::Impulse if x == extent.width() / 2 && y == extent.height() / 2 => [1.0; 4],
				BlurChainPattern::ThinLine if x == extent.width() / 2 => [1.0; 4],
				BlurChainPattern::Checkerboard if (x + y) % 2 == 0 => [1.0; 4],
				BlurChainPattern::Constant => [0.25, 0.5, 0.75, 1.0],
				_ => [0.0, 0.0, 0.0, 1.0],
			};
		}
	}
	texels
}

#[test]
fn backdrop_blur_downsample_besl_vm_uses_binomial_prefilter() {
	let executable = compile_ui_blur_shader(UI_BLUR_DOWNSAMPLE_BESL);
	let mut texels = [[0.0; 4]; 6];
	for i in 0..4 {
		texels[i + 1][i] = 1.0;
	}
	let mut source = Texture::from_texels(6, 1, &texels);
	let mut result = empty_image(3, 1);
	let mut push = blur_region_push_constant(&executable, [1, 0], [1, 1]);
	dispatch_blur_stage(&executable, &mut source, &mut result, &mut push, [[0, 0], [1, 0]]);
	assert_rgba_close(rgba(&result, [1, 0]), [0.125, 0.375, 0.375, 0.125], 1e-6);
	assert_rgba_close(rgba(&result, [0, 0]), [0.0; 4], 1e-6);
	assert_rgba_close(rgba(&result, [2, 0]), [0.0; 4], 1e-6);
}

#[test]
fn backdrop_blur_filter_push_layout_matches_the_production_shader() {
	assert_eq!((size_of::<UiBlurFilterPush>(), align_of::<UiBlurFilterPush>()), (128, 16));
	let executable = compile_ui_blur_shader(UI_BLUR_FILTER_BESL);
	let layout = executable.push_constant_layout().unwrap();
	assert_eq!(layout.size(), 128);
	for (name, expected_offset) in [
		("filter_data", offset_of!(UiBlurFilterPush, filter_data)),
		("origin", offset_of!(UiBlurFilterPush, origin)),
		("extent", offset_of!(UiBlurFilterPush, extent)),
		("pair_weights_0_3", offset_of!(UiBlurFilterPush, pair_weights_0_3)),
		("pair_weights_4_7", offset_of!(UiBlurFilterPush, pair_weights_4_7)),
		("pair_weights_8_10", offset_of!(UiBlurFilterPush, pair_weights_8_10_pad)),
		("pair_offsets_0_3", offset_of!(UiBlurFilterPush, pair_offsets_0_3)),
		("pair_offsets_4_7", offset_of!(UiBlurFilterPush, pair_offsets_4_7)),
		("pair_offsets_8_10", offset_of!(UiBlurFilterPush, pair_offsets_8_10_pad)),
	] {
		let actual = layout.members().iter().find(|m| m.name() == name).unwrap().offset();
		assert_eq!(actual, expected_offset, "offset for `{name}`");
	}
}

#[test]
fn backdrop_blur_filter_besl_vm_preserves_constants_and_direction() {
	let executable = compile_ui_blur_shader(UI_BLUR_FILTER_BESL);
	let kernel = UiBlurKernel::gaussian(5.0);
	let region = UiPixelRegion { origin: [1, 1], extent: Extent::rectangle(1, 1) };
	let constant = [0.25, 0.5, 0.75, 1.0];
	let mut source = Texture::from_texels(5, 5, &[constant; 25]);
	let mut result = empty_image(5, 5);
	let mut push = blur_filter_push_constant(&executable, kernel.push([1.0, 0.0], region));
	dispatch_blur_stage(&executable, &mut source, &mut result, &mut push, [[0, 0], [1, 0]]);
	assert_rgba_close(rgba(&result, [1, 1]), constant, 1e-5);
	assert_rgba_close(rgba(&result, [2, 1]), [0.0; 4], 1e-5);

	let (width, center) = (65, 32);
	let mut impulse = vec![[0.0; 4]; width as usize * 3];
	impulse[(width + center) as usize] = [1.0; 4];
	let mut source = Texture::from_texels(width, 3, &impulse);
	let mut result = empty_image(width, 3);
	let mut push = blur_filter_push_constant(&executable, kernel.push([1.0, 0.0], full_blur_region(Extent::rectangle(width, 3))));
	dispatch_blur_stage(&executable, &mut source, &mut result, &mut push, [[center - 1, 1], [center, 0]]);
	assert!(rgba(&result, [center - 1, 1])[0] > 0.0);
	assert_eq!(rgba(&result, [center, 0])[0], 0.0);
}

#[test]
fn backdrop_blur_filter_besl_vm_has_no_secondary_lobe_at_effective_radius_36() {
	let executable = compile_ui_blur_shader(UI_BLUR_FILTER_BESL);
	let (width, center) = (65, 32);
	let sigma = blur_half_sigma(blur_sigma(36.0));
	let kernel = UiBlurKernel::gaussian(sigma);
	let mut impulse = vec![[0.0; 4]; width as usize];
	impulse[center as usize] = [1.0; 4];
	let mut source = Texture::from_texels(width, 1, &impulse);
	let mut result = empty_image(width, 1);
	run_blur_filter_region_vm(&executable, &mut source, &mut result, kernel, [1.0, 0.0], full_blur_region(Extent::rectangle(width, 1)));

	let profile: Vec<_> = (0..width).map(|x| rgba(&result, [x, 0])[0]).collect();
	let norm = 1.0 + 2.0 * (1..=kernel.support).map(|d| (-0.5 * (d as f32 / sigma).powi(2)).exp()).sum::<f32>();
	for d in 0..=UI_BLUR_GAUSSIAN_SUPPORT {
		let (pos, neg) = (profile[(center + d) as usize], profile[(center - d) as usize]);
		let expected = if d <= kernel.support { (-0.5 * (d as f32 / sigma).powi(2)).exp() / norm } else { 0.0 };
		assert!((pos - neg).abs() < 2e-6 && (pos - expected).abs() < 2e-5, "distance {d}");
		if d > 0 {
			assert!(profile[(center + d - 1) as usize] >= pos);
		}
	}
	assert!((profile.iter().sum::<f32>() - 1.0).abs() < 2e-5);
}

#[test]
fn backdrop_blur_gaussian_coefficients_are_normalized_and_preserve_variance() {
	for sigma in [0.0, blur_sigma(0.25), 4.0, 5.0, 6.0, blur_half_sigma(blur_sigma(64.0))] {
		let kernel = UiBlurKernel::gaussian(sigma);
		let energy = kernel.center_weight + 2.0 * kernel.pair_weights.iter().sum::<f32>();
		assert!((energy - 1.0).abs() <= 2e-6, "energy {energy} at sigma {sigma}");
		assert!(kernel.center_weight.is_finite() && kernel.center_weight >= 0.0);
		for (i, (w, o)) in kernel.pair_weights.iter().zip(kernel.pair_offsets).enumerate() {
			let first = (i * 2 + 1) as f32;
			assert!(w.is_finite() && *w >= 0.0 && o.is_finite() && (first..=first + 1.0).contains(&o));
		}
		let variance = blur_kernel_variance(kernel);
		if sigma == 0.0 {
			assert_eq!(variance, 0.0);
		} else {
			assert!((variance - sigma * sigma).abs() / (sigma * sigma) < 0.02, "sigma {sigma}");
		}
	}
	for display_scale in [1.0f32, 2.0] {
		for radius in [0.25, 1.0, 4.0, 18.0, 32.0, 64.0] {
			let sigma = blur_sigma((radius * display_scale).clamp(0.0, 64.0));
			let mix = blur_resolution_mix(sigma);
			for (used, observed, tol) in [
				(blur_uses_full_resolution(mix), blur_kernel_variance(UiBlurKernel::gaussian(sigma)), 0.02),
				(blur_uses_half_resolution(mix), 4.0 * blur_kernel_variance(UiBlurKernel::gaussian(blur_half_sigma(sigma))) + 2.75, 0.05),
			] {
				assert!(!used || (observed - sigma * sigma).abs() / (sigma * sigma) < tol, "r={radius} s={display_scale}");
			}
		}
	}
}

#[test]
fn backdrop_blur_composite_besl_vm_samples_full_resolution_lattice() {
	let nan = [f32::NAN; 4];
	let (red, green, blue) = ([1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]);
	for (full, half, pixel, mix, feather, expected) in [
		(&[red, green][..], blue, [1.5, 0.5], 0.0, [0.0; 4], green),
		(&[green], nan, [0.5, 0.5], 0.0, [0.0; 4], green),
		(&[nan], blue, [0.5, 0.5], 1.0, [0.0; 4], blue),
		(&[red], blue, [0.5, 0.5], 0.5, [0.0; 4], [0.5, 0.0, 0.5, 1.0]),
		(&[red], blue, [2.0, 2.0], 0.0, [4.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.5]),
	] {
		assert_rgba_close(run_blur_composite_vm(full, [full.len() as u32, 1], &[half], [1, 1], pixel, mix, feather), expected, 1e-6);
	}
}

#[test]
fn backdrop_blur_composite_besl_vm_keeps_awkward_widths_on_the_fixed_half_lattice() {
	for full_width in [2_801u32, 2_802, 2_803] {
		let half_width = full_width.div_ceil(UI_BLUR_HALF_DOWNSCALE);
		let full = vec![[0.0; 4]; full_width as usize];
		let half: Vec<_> = (0..half_width).map(|i| [i as f32 / (half_width - 1) as f32, 0.0, 0.0, 1.0]).collect();
		let pixel = [full_width as f32 * 0.5, 0.5];
		let output = run_blur_composite_vm(&full, [full_width, 1], &half, [half_width, 1], pixel, 1.0, [0.0; 4]);
		let expected = (pixel[0] * 0.5 - 0.5) / (half_width - 1) as f32;
		assert!((output[0] - expected).abs() < 2e-5, "width {full_width}");
	}
}

#[test]
#[allow(clippy::excessive_nesting)]
fn backdrop_blur_production_besl_chain_sweep_preserves_positive_filtering() {
	let mut chain = BlurChainVm::new();
	let extent = Extent::rectangle(49, 5);
	let radii = [0.0, 0.25, 1.0, 4.0, 18.0, 32.0, 64.0];
	for pattern in [BlurChainPattern::Impulse, BlurChainPattern::ThinLine, BlurChainPattern::Checkerboard, BlurChainPattern::Constant] {
		let texels = blur_chain_fixture(pattern, extent);
		let row = extent.height() / 2;
		let input = &texels[(row * extent.width()) as usize..((row + 1) * extent.width()) as usize];
		let input_var = input.windows(2).map(|p| (p[1][0] - p[0][0]).abs()).sum::<f32>();
		for display_scale in [1.0, 2.0] {
			for radius in radii {
				let output = chain.scanline(&texels, extent, radius, display_scale);
				for color in &output {
					assert!(color.iter().take(3).all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
				}
				let output_var = output.windows(2).map(|p| (p[1][0] - p[0][0]).abs()).sum::<f32>();
				assert!(output_var <= input_var + 1e-4, "r={radius} s={display_scale}");
				if matches!(pattern, BlurChainPattern::Constant) {
					for color in output {
						assert_rgba_close(color, [0.25, 0.5, 0.75, 1.0], 2e-5);
					}
				} else if radius == 0.0 {
					assert_eq!(output, input);
				} else {
					assert!(output.iter().zip(input).any(|(a, s)| (a[0] - s[0]).abs() > 1e-5));
				}
			}
		}
	}
}

#[test]
fn backdrop_blur_production_chain_changes_continuously_across_radius_sweep() {
	let mut chain = BlurChainVm::new();
	let extent = Extent::rectangle(49, 1);
	let texels = blur_chain_fixture(BlurChainPattern::ThinLine, extent);
	let mut sample = |r| chain.scanline(&texels, extent, r, 1.0)[extent.width() as usize / 2][0];

	let at_zero = sample(0.0);
	assert!((at_zero - sample(1e-6)).abs() < 1e-6);

	let (mut prev, mut plateaus, mut max_step) = (at_zero, 0, 0.0f32);
	for step in 1..=512 {
		let cur = sample(step as f32 * 0.125);
		let delta = (cur - prev).abs();
		assert!(cur.is_finite());
		max_step = max_step.max(delta);
		plateaus += usize::from(delta <= 1e-7);
		prev = cur;
	}
	assert!(max_step < 0.4, "jump {max_step}");
	assert!(plateaus <= 1, "plateaus {plateaus}");

	let sigma_scale = blur_sigma(1.0);
	for crossover_sigma in [4.0f32, 6.0] {
		let r = (crossover_sigma / sigma_scale).powi(2);
		assert!((sample(r - 0.001) - sample(r + 0.001)).abs() < 5e-4, "sigma {crossover_sigma}");
	}
}

#[test]
fn backdrop_blur_production_chain_in_its_window_matches_viewport_sized_images() {
	let mut chain = BlurChainVm::new();
	let viewport = Extent::rectangle(201, 171);
	let sigma = blur_sigma(8.0);
	let mix = blur_resolution_mix(sigma);
	assert!(mix > 0.0 && mix < 1.0);
	let (full_kernel, half_kernel) = (UiBlurKernel::gaussian(sigma), UiBlurKernel::gaussian(blur_half_sigma(sigma)));
	let scene = |x: u32, y: u32| [x as f32 * 0.01, y as f32 * 0.02, ((x * y) % 7) as f32 * 0.1, 1.0];

	for bounds in [[160.25, 134.5, 201.0, 171.0], [61.25, 31.5, 88.75, 52.25]] {
		let full_regions = blur_full_dispatch_regions(bounds, viewport, full_kernel.support);
		let half_regions = blur_half_dispatch_regions(bounds, viewport, half_kernel.support);
		let backdrop = blur_backdrop_reads((full_regions, full_kernel.support), half_regions, mix, viewport);

		let mut run = |size: Extent, window: [u32; 2]| {
			let half_window = window.map(|o| o / UI_BLUR_HALF_DOWNSCALE);
			let half_size = blur_half_extent(size);
			let mut texels = vec![[f32::NAN; 4]; (size.width() * size.height()) as usize];
			for y in 0..size.height() {
				for x in 0..size.width() {
					let screen = [x + window[0], y + window[1]];
					if backdrop.contains(UiPixelRegion { origin: screen, extent: Extent::square(1) }) {
						texels[(y * size.width() + x) as usize] = scene(screen[0], screen[1]);
					}
				}
			}
			let stale = |e: Extent| Texture::from_texels(e.width(), e.height(), &vec![[f32::NAN; 4]; (e.width() * e.height()) as usize]);
			let half = UiBlurHalfPathRegions {
				downsample: half_regions.downsample.relative_to(half_window),
				filter: half_regions.filter.relative_to(half_window),
			};
			let (mut full_out, mut half_out) = chain.chain(
				&mut Texture::from_texels(size.width(), size.height(), &texels),
				Some((full_kernel, full_regions.relative_to(window))),
				Some((half_kernel, half)),
				[size, half_size],
				stale,
			);
			let mut shaded = Vec::new();
			for y in bounds[1] as u32..bounds[3].ceil() as u32 {
				for x in bounds[0] as u32..bounds[2].ceil() as u32 {
					let pixel = [x as f32 + 0.5, y as f32 + 0.5];
					if pixel[0] >= bounds[0] && pixel[0] < bounds[2] && pixel[1] >= bounds[1] && pixel[1] < bounds[3] {
						shaded.push(run_blur_composite_window_vm(&mut chain.composite, &mut full_out, &mut half_out, pixel, window, mix, [0.0; 4]));
					}
				}
			}
			shaded
		};

		let expected = run(viewport, [0, 0]);
		let image = blur_image_extent(Extent::square(0), [backdrop.extent.width(), backdrop.extent.height()], viewport);
		assert!(image.width() < viewport.width() && image.height() < viewport.height(), "{image:?}");
		let actual = run(image, blur_window(backdrop, viewport, image));
		assert!(!actual.is_empty());
		for (a, e) in actual.into_iter().zip(expected) {
			assert!(a.iter().all(|c| c.is_finite()), "{a:?}");
			assert_rgba_close(a, e, 1e-5);
		}
	}
}
