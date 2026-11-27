//! Tests of the backdrop blur chain in the BESL VM.

use super::*;

// Mirrors the aligned host record through named VM fields so production
// shader tests validate both the coefficients and the reflected interface.
pub(super) fn blur_filter_push_constant(executable: &ExecutableProgram, push: UiBlurFilterPush) -> Buffer {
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
		push_constant.write(name, value).unwrap_or_else(|error| {
			panic!(
				"Failed to initialize blur filter field `{name}`: {error}. The most likely cause is a changed push constant type."
			)
		});
	}
	push_constant
}

// Reconstructs the integer Gaussian taps represented by the bilinear pairs
// so tests can compare the actual discrete variance with the requested one.
pub(super) fn blur_kernel_variance(kernel: UiBlurKernel) -> f32 {
	let mut second_moment = 0.0;
	for pair_index in 0..UI_BLUR_GAUSSIAN_PAIR_COUNT {
		let first = (pair_index * 2 + 1) as f32;
		let weight = kernel.pair_weights[pair_index];
		let offset = kernel.pair_offsets[pair_index];
		let first_weight = weight * (first + 1.0 - offset);
		let second_weight = weight * (offset - first);
		second_moment += 2.0 * (first_weight * first * first + second_weight * (first + 1.0) * (first + 1.0));
	}
	second_moment
}

// Executes the production composite shader with a full-coverage rectangle.
// A square backdrop blur primitive under one feather mask, which is all the composite tests vary.
pub(super) fn blur_composite_vm() -> UiFragmentVm {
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
		&[
			UiClipMaskEntry::NONE,
			UiClipMaskEntry {
				rect: [0.0, 0.0, 8.0, 4.0],
				..UiClipMaskEntry::NONE
			},
		],
		None,
	)
}

pub(super) fn run_blur_composite_vm(
	full_texels: &[[f32; 4]],
	full_extent: [u32; 2],
	half_texels: &[[f32; 4]],
	half_extent: [u32; 2],
	pixel_position: [f32; 2],
	resolution_mix: f32,
	feather_edges: [f32; 4],
) -> [f32; 4] {
	let mut full_blurred = Texture::from_texels(full_extent[0], full_extent[1], full_texels);
	let mut half_blurred = Texture::from_texels(half_extent[0], half_extent[1], half_texels);
	run_blur_composite_window_vm(
		&mut blur_composite_vm(),
		&mut full_blurred,
		&mut half_blurred,
		pixel_position,
		[0, 0],
		resolution_mix,
		feather_edges,
	)
}

// Executes one backdrop blur fragment whose blur images start at the screen pixel `window`.
pub(super) fn run_blur_composite_window_vm(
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
		// A rectangle blur paints no color, so the color's alpha carries its resolution mix, at half precision.
		.write(
			Place::from(0).member("color"),
			Value::Vec4F16([0.0, 0.0, 0.0, resolution_mix].map(half::f16::from_f32)),
		)
		.expect("Failed to set the blur resolution mix. The most likely cause is a changed primitive record layout.");
	composite
		.masks
		.write(Place::from(1).member("edges"), Value::Vec4F(feather_edges))
		.expect("Failed to set the feather edges. The most likely cause is a changed clip mask layout.");
	composite.run(
		UiVaryings {
			pixel_position,
			backdrop_position: Some([pixel_position[0] - window[0] as f32, pixel_position[1] - window[1] as f32]),
			..UiVaryings::default()
		},
		&mut [
			("full_blurred_texture", 0, full_blurred),
			("half_blurred_texture", 0, half_blurred),
		],
	)
}

// Executes one regional production downsample dispatch into a caller-owned
// image so tests can seed untouched texels with stale sentinels.
pub(super) fn run_blur_downsample_region_vm(
	executable: &ExecutableProgram,
	source: &mut Texture,
	result: &mut Texture,
	region: UiPixelRegion,
) {
	let mut push_constant = blur_region_push_constant(executable, region.origin, region.push_extent());
	let mut descriptors = executable.bindings();
	descriptors.bind_texture("source_texture", source);
	descriptors.bind_image("result_texture", result);
	descriptors.bind_push_constant(&mut push_constant);
	for y in 0..region.extent.height() {
		for x in 0..region.extent.width() {
			run_at(executable, &mut descriptors, [x, y]);
		}
	}
}

// Executes one regional production Gaussian dispatch using the same packed
// coefficients and local-thread convention as command recording.
pub(super) fn run_blur_filter_region_vm(
	executable: &ExecutableProgram,
	source: &mut Texture,
	result: &mut Texture,
	kernel: UiBlurKernel,
	direction: [f32; 2],
	region: UiPixelRegion,
) {
	let mut push_constant = blur_filter_push_constant(executable, kernel.push(direction, region));
	let mut descriptors = executable.bindings();
	descriptors.bind_texture("source_texture", source);
	descriptors.bind_image("result_texture", result);
	descriptors.bind_push_constant(&mut push_constant);
	for y in 0..region.extent.height() {
		for x in 0..region.extent.width() {
			run_at(executable, &mut descriptors, [x, y]);
		}
	}
}

pub(super) fn full_blur_region(extent: Extent) -> UiPixelRegion {
	UiPixelRegion { origin: [0, 0], extent }
}

/// Runs the production stages a pass records for one blur of `source` and returns the full and half resolution
/// outputs. `full` and `half` hold a path's kernel and its regions, or `None` for a path the blur skips. The images the
/// stages write start as `image` makes them, at `extents`, the full and half resolution sizes.
pub(super) fn run_blur_chain_vm(
	[downsample, filter]: [&ExecutableProgram; 2],
	source: &mut Texture,
	full: Option<(UiBlurKernel, UiBlurPathRegions)>,
	half: Option<(UiBlurKernel, UiBlurHalfPathRegions)>,
	[full_extent, half_extent]: [Extent; 2],
	image: impl Fn(Extent) -> Texture,
) -> (Texture, Texture) {
	let (mut full_output, mut half_output) = (image(full_extent), image(half_extent));
	if let Some((kernel, regions)) = full {
		let mut scratch = image(full_extent);
		run_blur_filter_region_vm(filter, source, &mut scratch, kernel, [1.0, 0.0], regions.horizontal);
		run_blur_filter_region_vm(filter, &mut scratch, &mut full_output, kernel, [0.0, 1.0], regions.vertical);
	}
	if let Some((kernel, regions)) = half {
		let (mut half_source, mut scratch) = (image(half_extent), image(half_extent));
		run_blur_downsample_region_vm(downsample, source, &mut half_source, regions.downsample);
		let [horizontal, vertical] = [regions.filter.horizontal, regions.filter.vertical];
		run_blur_filter_region_vm(filter, &mut half_source, &mut scratch, kernel, [1.0, 0.0], horizontal);
		run_blur_filter_region_vm(filter, &mut scratch, &mut half_output, kernel, [0.0, 1.0], vertical);
	}
	(full_output, half_output)
}

// Runs every production BESL stage selected for one radius and returns the
// composited center scanline. Radius zero follows production's skipped path.
pub(super) fn run_adaptive_blur_scanline_vm(
	downsample: &ExecutableProgram,
	filter: &ExecutableProgram,
	composite: &mut UiFragmentVm,
	texels: &[[f32; 4]],
	extent: Extent,
	radius: f32,
	display_scale: f32,
) -> Vec<[f32; 4]> {
	let width = extent.width();
	let height = extent.height();
	if radius <= 0.0 {
		let row = height / 2;
		return texels[(row * width) as usize..((row + 1) * width) as usize].to_vec();
	}

	let sigma = blur_sigma((radius * display_scale).clamp(0.0, 64.0));
	let resolution_mix = blur_resolution_mix(sigma);
	let half_extent = blur_half_extent(extent);
	// Every stage covers its whole image.
	let whole = |extent: Extent| {
		let region = full_blur_region(extent);
		UiBlurPathRegions {
			horizontal: region,
			vertical: region,
		}
	};
	let half_regions = UiBlurHalfPathRegions {
		downsample: full_blur_region(half_extent),
		filter: whole(half_extent),
	};
	let (mut full_output, mut half_output) = run_blur_chain_vm(
		[downsample, filter],
		&mut Texture::from_texels(width, height, texels),
		blur_uses_full_resolution(resolution_mix).then(|| (UiBlurKernel::gaussian(sigma), whole(extent))),
		blur_uses_half_resolution(resolution_mix).then(|| (UiBlurKernel::gaussian(blur_half_sigma(sigma)), half_regions)),
		[extent, half_extent],
		|extent| empty_image(extent.width(), extent.height()),
	);

	let row = height / 2;
	(0..width)
		.map(|x| {
			run_blur_composite_window_vm(
				composite,
				&mut full_output,
				&mut half_output,
				[x as f32 + 0.5, row as f32 + 0.5],
				[0, 0],
				resolution_mix,
				[0.0; 4],
			)
		})
		.collect()
}

#[derive(Clone, Copy)]
pub(super) enum BlurChainPattern {
	Impulse,
	ThinLine,
	Checkerboard,
	Constant,
}

// Builds bounded semantic inputs that expose ringing, energy drift, and
// failure to preserve constant colors without requiring a full-size frame.
pub(super) fn blur_chain_fixture(pattern: BlurChainPattern, extent: Extent) -> Vec<[f32; 4]> {
	let mut texels = vec![[0.0, 0.0, 0.0, 1.0]; (extent.width() * extent.height()) as usize];
	for y in 0..extent.height() {
		for x in 0..extent.width() {
			let color = match pattern {
				BlurChainPattern::Impulse if x == extent.width() / 2 && y == extent.height() / 2 => [1.0; 4],
				BlurChainPattern::ThinLine if x == extent.width() / 2 => [1.0; 4],
				BlurChainPattern::Checkerboard if (x + y) % 2 == 0 => [1.0; 4],
				BlurChainPattern::Constant => [0.25, 0.5, 0.75, 1.0],
				_ => [0.0, 0.0, 0.0, 1.0],
			};
			texels[(y * extent.width() + x) as usize] = color;
		}
	}
	texels
}

/// Verifies the half-resolution prefilter uses the positive binomial marginal and guards extra lanes.
#[test]
pub(super) fn backdrop_blur_downsample_besl_vm_uses_binomial_prefilter() {
	let executable = compile_ui_blur_shader(UI_BLUR_DOWNSAMPLE_BESL);
	let mut texels = [[0.0; 4]; 6];
	texels[1] = [1.0, 0.0, 0.0, 0.0];
	texels[2] = [0.0, 1.0, 0.0, 0.0];
	texels[3] = [0.0, 0.0, 1.0, 0.0];
	texels[4] = [0.0, 0.0, 0.0, 1.0];
	let mut source = Texture::from_texels(6, 1, &texels);
	let mut result = empty_image(3, 1);
	let mut push_constant = blur_region_push_constant(&executable, [1, 0], [1, 1]);
	let mut descriptors = executable.bindings();
	descriptors.bind_texture("source_texture", &mut source);
	descriptors.bind_image("result_texture", &mut result);
	descriptors.bind_push_constant(&mut push_constant);
	run_at(&executable, &mut descriptors, [0, 0]);
	run_at(&executable, &mut descriptors, [1, 0]);

	assert_rgba_close(rgba(&result, [1, 0]), [0.125, 0.375, 0.375, 0.125], 1e-6);
	assert_rgba_close(rgba(&result, [0, 0]), [0.0; 4], 1e-6);
	assert_rgba_close(rgba(&result, [2, 0]), [0.0; 4], 1e-6);
}

#[test]
pub(super) fn backdrop_blur_filter_push_layout_matches_the_production_shader() {
	assert_eq!((size_of::<UiBlurFilterPush>(), align_of::<UiBlurFilterPush>()), (128, 16));
	let executable = compile_ui_blur_shader(UI_BLUR_FILTER_BESL);
	let layout = executable
		.push_constant_layout()
		.expect("Missing production blur push constants. The most likely cause is a changed filter interface.");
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
		let member = layout.members().iter().find(|member| member.name() == name);
		let actual = member
			.unwrap_or_else(|| panic!("Missing reflected blur field `{name}`"))
			.offset();
		assert_eq!(actual, expected_offset, "Unexpected reflected offset for `{name}`");
	}
}

/// Verifies the production Gaussian preserves constants, selects one axis, and guards extra lanes.
#[test]
pub(super) fn backdrop_blur_filter_besl_vm_preserves_constants_and_direction() {
	let executable = compile_ui_blur_shader(UI_BLUR_FILTER_BESL);
	let region = UiPixelRegion {
		origin: [1, 1],
		extent: Extent::rectangle(1, 1),
	};
	let mut push_constant = blur_filter_push_constant(&executable, UiBlurKernel::gaussian(5.0).push([1.0, 0.0], region));
	let constant = [0.25, 0.5, 0.75, 1.0];
	let mut source = Texture::from_texels(5, 5, &[constant; 25]);
	let mut result = empty_image(5, 5);
	let mut descriptors = executable.bindings();
	descriptors.bind_texture("source_texture", &mut source);
	descriptors.bind_image("result_texture", &mut result);
	descriptors.bind_push_constant(&mut push_constant);
	run_at(&executable, &mut descriptors, [0, 0]);
	run_at(&executable, &mut descriptors, [1, 0]);
	assert_rgba_close(rgba(&result, [1, 1]), constant, 1e-5);
	assert_rgba_close(rgba(&result, [2, 1]), [0.0; 4], 1e-5);

	let width = 65;
	let center = width / 2;
	let mut impulse = vec![[0.0; 4]; width as usize * 3];
	impulse[(width + center) as usize] = [1.0; 4];
	let mut source = Texture::from_texels(width, 3, &impulse);
	let mut result = empty_image(width, 3);
	let region = UiPixelRegion {
		origin: [0, 0],
		extent: Extent::rectangle(width, 3),
	};
	let mut push_constant = blur_filter_push_constant(&executable, UiBlurKernel::gaussian(5.0).push([1.0, 0.0], region));
	let mut descriptors = executable.bindings();
	descriptors.bind_texture("source_texture", &mut source);
	descriptors.bind_image("result_texture", &mut result);
	descriptors.bind_push_constant(&mut push_constant);
	run_at(&executable, &mut descriptors, [center - 1, 1]);
	run_at(&executable, &mut descriptors, [center, 0]);

	assert!(rgba(&result, [center - 1, 1])[0] > 0.0);
	assert_eq!(rgba(&result, [center, 0])[0], 0.0);
}

/// Verifies the effective-radius-36 production profile has one Gaussian peak without secondary bands.
#[test]
pub(super) fn backdrop_blur_filter_besl_vm_has_no_secondary_lobe_at_effective_radius_36() {
	let executable = compile_ui_blur_shader(UI_BLUR_FILTER_BESL);
	let width = 65;
	let center = width / 2;
	let sigma = blur_half_sigma(blur_sigma(36.0));
	let kernel = UiBlurKernel::gaussian(sigma);
	let region = UiPixelRegion {
		origin: [0, 0],
		extent: Extent::rectangle(width, 1),
	};
	let mut push_constant = blur_filter_push_constant(&executable, kernel.push([1.0, 0.0], region));
	let mut impulse = vec![[0.0; 4]; width as usize];
	impulse[center as usize] = [1.0; 4];
	let mut source = Texture::from_texels(width, 1, &impulse);
	let mut result = empty_image(width, 1);
	let mut descriptors = executable.bindings();
	descriptors.bind_texture("source_texture", &mut source);
	descriptors.bind_image("result_texture", &mut result);
	descriptors.bind_push_constant(&mut push_constant);
	for x in 0..width {
		run_at(&executable, &mut descriptors, [x, 0]);
	}

	let profile = (0..width).map(|x| rgba(&result, [x, 0])[0]).collect::<Vec<_>>();
	// The kernel is cut off past its support and renormalized over what remains.
	let normalization = 1.0
		+ 2.0
			* (1..=kernel.support)
				.map(|distance| (-0.5 * (distance as f32 / sigma).powi(2)).exp())
				.sum::<f32>();
	for distance in 0..=UI_BLUR_GAUSSIAN_SUPPORT {
		let positive = profile[(center + distance) as usize];
		let negative = profile[(center - distance) as usize];
		let expected = if distance <= kernel.support {
			(-0.5 * (distance as f32 / sigma).powi(2)).exp() / normalization
		} else {
			0.0
		};

		assert!(
			(positive - negative).abs() < 2e-6,
			"Asymmetric Gaussian at distance {distance}"
		);
		assert!(
			(positive - expected).abs() < 2e-5,
			"Unexpected Gaussian tap at distance {distance}"
		);
		if distance > 0 {
			assert!(profile[(center + distance - 1) as usize] >= positive);
		}
	}
	let energy = profile.iter().sum::<f32>();

	assert!((energy - 1.0).abs() < 2e-5, "Production Gaussian energy drifted to {energy}");
}

/// Verifies the Gaussian pairs keep their energy, and the variance the full and half resolution paths add up to
/// matches the radius at one and two times display scale.
#[test]
pub(super) fn backdrop_blur_gaussian_coefficients_are_normalized_and_preserve_variance() {
	for sigma in [0.0, blur_sigma(0.25), 4.0, 5.0, 6.0, blur_half_sigma(blur_sigma(64.0))] {
		let kernel = UiBlurKernel::gaussian(sigma);
		let energy = kernel.center_weight + 2.0 * kernel.pair_weights.iter().sum::<f32>();

		assert!(
			(energy - 1.0).abs() <= 2e-6,
			"Gaussian energy drifted to {energy} at sigma {sigma}"
		);
		assert!(kernel.center_weight.is_finite() && kernel.center_weight >= 0.0);
		for (pair_index, (weight, offset)) in kernel.pair_weights.iter().zip(kernel.pair_offsets).enumerate() {
			let first = (pair_index * 2 + 1) as f32;
			assert!(weight.is_finite() && *weight >= 0.0);
			assert!(offset.is_finite() && (first..=first + 1.0).contains(&offset));
		}
		let variance = blur_kernel_variance(kernel);
		if sigma == 0.0 {
			assert_eq!(variance, 0.0);
		} else {
			let relative_error = (variance - sigma * sigma).abs() / (sigma * sigma);
			assert!(
				relative_error < 0.02,
				"Gaussian variance error {relative_error} at sigma {sigma}"
			);
		}
	}
	for display_scale in [1.0f32, 2.0] {
		for radius in [0.25, 1.0, 4.0, 18.0, 32.0, 64.0] {
			let sigma = blur_sigma((radius * display_scale).clamp(0.0, 64.0));
			let resolution_mix = blur_resolution_mix(sigma);
			// The half path's prefilter and downsample add their own variance, in full resolution pixels.
			for (used, observed, tolerance) in [
				(
					blur_uses_full_resolution(resolution_mix),
					blur_kernel_variance(UiBlurKernel::gaussian(sigma)),
					0.02,
				),
				(
					blur_uses_half_resolution(resolution_mix),
					4.0 * blur_kernel_variance(UiBlurKernel::gaussian(blur_half_sigma(sigma))) + 2.75,
					0.05,
				),
			] {
				let relative_error = (observed - sigma * sigma).abs() / (sigma * sigma);
				assert!(
					!used || relative_error < tolerance,
					"Variance error {relative_error} at radius {radius} and scale {display_scale}"
				);
			}
		}
	}
}

/// Verifies the composite samples the full resolution texture's exact pixel lattice, never reads a path it doesn't
/// use, blends both paths by the mix, and keeps the feather's coverage.
#[test]
pub(super) fn backdrop_blur_composite_besl_vm_samples_full_resolution_lattice() {
	let nan = [f32::NAN; 4];
	let (red, green, blue) = ([1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]);
	// The full and half resolution texels, the pixel, the mix, the feather edges, and the color expected.
	for (full, half, pixel, mix, feather, expected) in [
		(&[red, green][..], blue, [1.5, 0.5], 0.0, [0.0; 4], green),
		(&[green], nan, [0.5, 0.5], 0.0, [0.0; 4], green),
		(&[nan], blue, [0.5, 0.5], 1.0, [0.0; 4], blue),
		(&[red], blue, [0.5, 0.5], 0.5, [0.0; 4], [0.5, 0.0, 0.5, 1.0]),
		(&[red], blue, [2.0, 2.0], 0.0, [4.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.5]),
	] {
		let output = run_blur_composite_vm(full, [full.len() as u32, 1], &[half], [1, 1], pixel, mix, feather);
		assert_rgba_close(output, expected, 1e-6);
	}
}

#[test]
pub(super) fn backdrop_blur_composite_besl_vm_keeps_awkward_widths_on_the_fixed_half_lattice() {
	for full_width in [2_801u32, 2_802, 2_803] {
		let half_width = full_width.div_ceil(UI_BLUR_HALF_DOWNSCALE);
		let full = vec![[0.0; 4]; full_width as usize];
		let half = (0..half_width)
			.map(|index| [index as f32 / (half_width - 1) as f32, 0.0, 0.0, 1.0])
			.collect::<Vec<_>>();
		let pixel_position = [full_width as f32 * 0.5, 0.5];
		let expected_coordinate = pixel_position[0] * 0.5 - 0.5;
		let output = run_blur_composite_vm(&full, [full_width, 1], &half, [half_width, 1], pixel_position, 1.0, [0.0; 4]);
		let expected = expected_coordinate / (half_width - 1) as f32;

		assert!(
			(output[0] - expected).abs() < 2e-5,
			"Half-lattice phase drift at width {full_width}"
		);
	}
}

/// Verifies every adaptive path executes the production shaders over representative UI signals.
#[test]
// The sweep keeps all radius, scale, and sampled-color assertions in one production-chain regression.
#[allow(clippy::excessive_nesting)]
pub(super) fn backdrop_blur_production_besl_chain_sweep_preserves_positive_filtering() {
	let downsample = compile_ui_blur_shader(UI_BLUR_DOWNSAMPLE_BESL);
	let filter = compile_ui_blur_shader(UI_BLUR_FILTER_BESL);
	let mut composite = blur_composite_vm();
	let extent = Extent::rectangle(49, 5);
	let radii = [0.0, 0.25, 1.0, 4.0, 18.0, 32.0, 64.0];
	for pattern in [
		BlurChainPattern::Impulse,
		BlurChainPattern::ThinLine,
		BlurChainPattern::Checkerboard,
		BlurChainPattern::Constant,
	] {
		let texels = blur_chain_fixture(pattern, extent);
		let row = extent.height() / 2;
		let input = &texels[(row * extent.width()) as usize..((row + 1) * extent.width()) as usize];
		let input_variation = input.windows(2).map(|pair| (pair[1][0] - pair[0][0]).abs()).sum::<f32>();
		for display_scale in [1.0, 2.0] {
			for radius in radii {
				let output =
					run_adaptive_blur_scanline_vm(&downsample, &filter, &mut composite, &texels, extent, radius, display_scale);
				for color in &output {
					for channel in color.iter().take(3) {
						assert!(
							channel.is_finite() && (0.0..=1.0).contains(channel),
							"Adaptive blur introduced an invalid color at radius {radius} and scale {display_scale}"
						);
					}
				}
				let output_variation = output.windows(2).map(|pair| (pair[1][0] - pair[0][0]).abs()).sum::<f32>();

				assert!(
					output_variation <= input_variation + 1e-4,
					"Positive blur increased scanline variation at radius {radius} and scale {display_scale}"
				);
				if matches!(pattern, BlurChainPattern::Constant) {
					for color in output {
						assert_rgba_close(color, [0.25, 0.5, 0.75, 1.0], 2e-5);
					}
				} else if radius == 0.0 {
					assert_eq!(output, input);
				} else {
					assert!(
						output
							.iter()
							.zip(input)
							.any(|(actual, source)| (actual[0] - source[0]).abs() > 1e-5)
					);
				}
			}
		}
	}
}

#[test]
pub(super) fn backdrop_blur_production_chain_changes_continuously_across_radius_sweep() {
	let downsample = compile_ui_blur_shader(UI_BLUR_DOWNSAMPLE_BESL);
	let filter = compile_ui_blur_shader(UI_BLUR_FILTER_BESL);
	let mut composite = blur_composite_vm();
	let extent = Extent::rectangle(49, 1);
	let texels = blur_chain_fixture(BlurChainPattern::ThinLine, extent);
	let mut sample_center = |radius| {
		run_adaptive_blur_scanline_vm(&downsample, &filter, &mut composite, &texels, extent, radius, 1.0)
			[extent.width() as usize / 2][0]
	};

	let at_zero = sample_center(0.0);
	let near_zero = sample_center(1e-6);

	assert!((at_zero - near_zero).abs() < 1e-6, "Blur popped when leaving radius zero");

	let mut previous = at_zero;
	let mut plateau_steps = 0;
	let mut largest_step = 0.0f32;
	for step in 1..=512 {
		let current = sample_center(step as f32 * 0.125);
		let delta = (current - previous).abs();

		assert!(current.is_finite());
		largest_step = largest_step.max(delta);
		plateau_steps += usize::from(delta <= 1e-7);
		previous = current;
	}

	assert!(
		largest_step < 0.4,
		"Radius sweep contained a visible output jump of {largest_step}"
	);
	assert!(plateau_steps <= 1, "Radius sweep retained {plateau_steps} quantized plateaus");

	let sigma_scale = blur_sigma(1.0);
	for crossover_sigma in [4.0f32, 6.0] {
		let crossover_radius = (crossover_sigma / sigma_scale).powi(2);
		let before = sample_center(crossover_radius - 0.001);
		let after = sample_center(crossover_radius + 0.001);

		assert!(
			(before - after).abs() < 5e-4,
			"Resolution crossover at sigma {crossover_sigma} introduced a discontinuity"
		);
	}
}

/// Verifies a blur on images that hold only its window matches the same blur on viewport-sized images, both
/// against the far corner of an odd viewport, where sampling clamps to the edge, and inside it at an odd origin.
#[test]
pub(super) fn backdrop_blur_production_chain_in_its_window_matches_viewport_sized_images() {
	let downsample = compile_ui_blur_shader(UI_BLUR_DOWNSAMPLE_BESL);
	let filter = compile_ui_blur_shader(UI_BLUR_FILTER_BESL);
	let mut composite = blur_composite_vm();
	let viewport = Extent::rectangle(201, 171);
	// Between the two quality ranges, so both paths run and blend.
	let sigma = blur_sigma(8.0);
	let resolution_mix = blur_resolution_mix(sigma);
	assert!(resolution_mix > 0.0 && resolution_mix < 1.0);
	let full_kernel = UiBlurKernel::gaussian(sigma);
	let half_kernel = UiBlurKernel::gaussian(blur_half_sigma(sigma));
	let scene = |x: u32, y: u32| [x as f32 * 0.01, y as f32 * 0.02, ((x * y) % 7) as f32 * 0.1, 1.0];

	for bounds in [[160.25, 134.5, 201.0, 171.0], [61.25, 31.5, 88.75, 52.25]] {
		let full_regions = blur_full_dispatch_regions(bounds, viewport, full_kernel.support);
		let half_regions = blur_half_dispatch_regions(bounds, viewport, half_kernel.support);
		let backdrop = blur_backdrop_reads((full_regions, full_kernel.support), half_regions, resolution_mix, viewport);

		// Runs the chain on images of `size` whose first texel is the screen pixel `window`, then shades the quad.
		let mut run = |size: Extent, window: [u32; 2]| {
			let half_window = window.map(|origin| origin / UI_BLUR_HALF_DOWNSCALE);
			let half_size = blur_half_extent(size);
			let mut texels = vec![[f32::NAN; 4]; (size.width() * size.height()) as usize];
			for y in 0..size.height() {
				for x in 0..size.width() {
					let screen = [x + window[0], y + window[1]];
					if backdrop.contains(UiPixelRegion {
						origin: screen,
						extent: Extent::square(1),
					}) {
						texels[(y * size.width() + x) as usize] = scene(screen[0], screen[1]);
					}
				}
			}
			let stale = |extent: Extent| {
				let texels = vec![[f32::NAN; 4]; (extent.width() * extent.height()) as usize];
				Texture::from_texels(extent.width(), extent.height(), &texels)
			};
			let half = UiBlurHalfPathRegions {
				downsample: half_regions.downsample.relative_to(half_window),
				filter: half_regions.filter.relative_to(half_window),
			};
			let (mut full_output, mut half_output) = run_blur_chain_vm(
				[&downsample, &filter],
				&mut Texture::from_texels(size.width(), size.height(), &texels),
				Some((full_kernel, full_regions.relative_to(window))),
				Some((half_kernel, half)),
				[size, half_size],
				stale,
			);

			let mut shaded = Vec::new();
			for y in bounds[1] as u32..bounds[3].ceil() as u32 {
				for x in bounds[0] as u32..bounds[2].ceil() as u32 {
					// Only pixels whose centers lie on the quad are shaded.
					let pixel = [x as f32 + 0.5, y as f32 + 0.5];
					if pixel[0] < bounds[0] || pixel[0] >= bounds[2] || pixel[1] < bounds[1] || pixel[1] >= bounds[3] {
						continue;
					}
					shaded.push(run_blur_composite_window_vm(
						&mut composite,
						&mut full_output,
						&mut half_output,
						pixel,
						window,
						resolution_mix,
						[0.0; 4],
					));
				}
			}
			shaded
		};

		let expected = run(viewport, [0, 0]);
		let image = blur_image_extent(
			Extent::square(0),
			[backdrop.extent.width(), backdrop.extent.height()],
			viewport,
		);
		assert!(
			image.width() < viewport.width() && image.height() < viewport.height(),
			"{image:?}"
		);
		let actual = run(image, blur_window(backdrop, viewport, image));
		assert!(!actual.is_empty());
		for (actual, expected) in actual.into_iter().zip(expected) {
			assert!(actual.iter().all(|channel| channel.is_finite()), "{actual:?}");
			assert_rgba_close(actual, expected, 1e-5);
		}
	}
}
