//! Speaker gains for every placement and layout: distance attenuation, equal-power stereo panning, and 5.1 vector base
//! amplitude panning.
//!
//! These are pure functions, called once per playback when its placement changes and never per sample. The rules
//! they follow are in `docs/reference/audio.mdx`, under Spatialization.

use std::f32::consts::FRAC_PI_4;

use ahi::audio_hardware_interface::ChannelLayout;
use math::Vector;

pub(crate) use super::microphone::Front;

/// OpenAL 1.1's default reference distance, in meters: closer sources play at full gain.
const REFERENCE_DISTANCE: f32 = 1.0;
/// OpenAL 1.1's default rolloff factor.
const ROLLOFF_FACTOR: f32 = 1.0;
/// Horizontal distance below which a source has no direction and is heard straight ahead.
const DIRECTIONLESS_DISTANCE: f32 = 1e-4;
/// The gain of each side for a source centered by equal-power panning, `cos(π / 4)`.
const CENTER_GAIN: f32 = std::f32::consts::FRAC_1_SQRT_2;
/// The gain of each of five speakers playing one sound at unit power, `1 / √5`.
const FIVE_SPEAKER_GAIN: f32 = 0.447_213_6;

/// WAVE-order speaker indices of a 5.1 frame.
const FRONT_LEFT: u8 = 0;
const FRONT_RIGHT: u8 = 1;
const FRONT_CENTER: u8 = 2;
const SIDE_LEFT: u8 = 4;
const SIDE_RIGHT: u8 = 5;

/// The five full-range 5.1 speakers, clockwise from straight ahead, with their directions in the horizontal plane as
/// `(x, z)` = `(sin, cos)` of their ITU-R BS.775 azimuths: 0°, 30°, 110°, 250°, and 330°.
const FIVE_POINT_ONE_RING: [(u8, [f32; 2]); 5] = [
	(FRONT_CENTER, [0.0, 1.0]),
	(FRONT_RIGHT, [0.5, 0.866_025_4]),
	(SIDE_RIGHT, [0.939_692_6, -0.342_020_15]),
	(SIDE_LEFT, [-0.939_692_6, -0.342_020_15]),
	(FRONT_LEFT, [-0.5, 0.866_025_4]),
];

/// The `Placement` enum is where a playback is heard from, so the mixer can pick its speaker gains.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Placement {
	/// Heard the same wherever the microphone is, such as music or interface sounds.
	NonDiegetic,
	/// A positioned source in a scene without a microphone, heard nowhere.
	Silent,
	/// A positioned source `distance` meters from its microphone, panned toward the horizontal unit `direction`,
	/// `(x, z)` with +X right and +Z ahead, which [`Placement::at`] takes past the microphone's front.
	At { distance: f32, direction: [f32; 2] },
	/// A sound volume heard from all around at `gain`, its stereo sample's left channel arriving from `left`, a
	/// horizontal unit direction `(x, z)` in its microphone's space, and its right channel from the opposite side. A
	/// volume in a scene without a microphone is around at gain 0, so it keeps both of its channels.
	Around { gain: f32, left: [f32; 2] },
}

impl Placement {
	/// Returns where a point source at `position` in its microphone's space, +X right, +Y up, +Z ahead, in meters, is
	/// heard by a microphone whose front is `front`: its distance from the microphone, and its direction past the
	/// front.
	pub(crate) fn at(position: [f32; 3], front: Front) -> Self {
		if !position.iter().all(|component| component.is_finite()) {
			return Self::Silent;
		}
		let [x, _, z] = position;
		// Only the part of the lateral offset outside the front pans, so a source inside it is heard straight ahead.
		let past = (x.abs() - front.half_width(z)).max(0.0).copysign(x);
		let distance = <Vector>::from_array(position).length();
		if !distance.is_finite() {
			return Self::Silent;
		}
		Self::At {
			distance,
			direction: direction([past, 0.0, z]),
		}
	}

	/// Returns whether the playback follows its transform, so its placement can move while it plays.
	pub(crate) const fn is_positioned(self) -> bool {
		!matches!(self, Self::NonDiegetic)
	}
}

/// The `Taps` struct holds up to `N` sends of one playback without allocating, so the mixer keeps them inline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Taps<T, const N: usize> {
	taps: [T; N],
	len: u8,
}

impl<T: Copy + Default, const N: usize> Taps<T, N> {
	/// Holds `taps`, at most `N` of them.
	pub(crate) fn new(taps: &[T]) -> Self {
		let mut held = Self {
			taps: [T::default(); N],
			len: 0,
		};
		for tap in taps {
			held.push(*tap);
		}
		held
	}

	pub(crate) fn push(&mut self, tap: T) {
		self.taps[usize::from(self.len)] = tap;
		self.len += 1;
	}

	pub(crate) fn as_slice(&self) -> &[T] {
		&self.taps[..usize::from(self.len)]
	}
}

/// The `PanTap` struct sends one input channel of a playback to one speaker at one gain.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct PanTap {
	/// The input channel: 0 for a point source or a mono sample, 0 or 1 for a stereo sample played as stereo.
	pub(crate) input: u8,
	/// The speaker, in the layout's WAVE order.
	pub(crate) speaker: u8,
	pub(crate) gain: f32,
}

/// The most taps one playback mixes with: a mono sound volume on 5.1 plays on all five full-range speakers.
pub(crate) const PAN_CAPACITY: usize = 5;

/// The speaker gains of one playback. A point source or a non-diegetic playback has at most two taps, so mixing it
/// costs two multiply-adds per frame on any layout; a sound volume has up to [`PAN_CAPACITY`].
pub(crate) type Pan = Taps<PanTap, PAN_CAPACITY>;

impl Pan {
	/// Sends each `(input, speaker, gain)` in `taps`.
	fn of(taps: &[(u8, u8, f32)]) -> Self {
		let mut pan = Self::new(&[]);
		for &(input, speaker, gain) in taps {
			pan.push(PanTap { input, speaker, gain });
		}
		pan
	}

	/// Returns this pan with every gain multiplied by `volume`, dropping the taps a zero volume silences.
	pub(crate) fn scaled(self, volume: f32) -> Self {
		if !volume.is_finite() || volume <= 0.0 {
			return Self::new(&[]);
		}
		let mut scaled = self;
		for tap in &mut scaled.taps {
			tap.gain *= volume;
		}
		scaled
	}
}

/// Returns how many input channels a playback mixes from: a point source or a mono output mixes the sample's channels
/// averaged into one, and a non-diegetic or volume stereo sample on a stereo or 5.1 output keeps both.
pub(crate) const fn mix_inputs(layout: ChannelLayout, placement: Placement, sample_channels: usize) -> usize {
	let point = matches!(placement, Placement::At { .. } | Placement::Silent);
	if point || sample_channels == 1 || matches!(layout, ChannelLayout::Mono) {
		1
	} else {
		2
	}
}

/// Returns the speaker gains of a playback heard from `placement` on `layout`, whose sample has `sample_channels`
/// channels, before its volume.
pub(crate) fn pan(layout: ChannelLayout, placement: Placement, sample_channels: usize) -> Pan {
	match placement {
		Placement::Silent => Pan::of(&[]),
		Placement::NonDiegetic => match (layout, mix_inputs(layout, placement, sample_channels)) {
			(ChannelLayout::Mono, _) => Pan::of(&[(0, 0, 1.0)]),
			(ChannelLayout::Stereo, 1) => Pan::of(&[(0, FRONT_LEFT, CENTER_GAIN), (0, FRONT_RIGHT, CENTER_GAIN)]),
			(ChannelLayout::FivePointOne, 1) => Pan::of(&[(0, FRONT_CENTER, 1.0)]),
			// Stereo samples keep their sides: left to front left, right to front right, on both layouts.
			(ChannelLayout::Stereo | ChannelLayout::FivePointOne, _) => Pan::of(&[(0, FRONT_LEFT, 1.0), (1, FRONT_RIGHT, 1.0)]),
		},
		Placement::At { distance, direction } => {
			let gain = attenuation(distance);
			match layout {
				ChannelLayout::Mono => Pan::of(&[(0, 0, gain)]),
				ChannelLayout::Stereo => {
					let [left, right] = equal_power(direction[0]);
					Pan::of(&[(0, FRONT_LEFT, left * gain), (0, FRONT_RIGHT, right * gain)])
				}
				ChannelLayout::FivePointOne => {
					let [(first, first_gain), (second, second_gain)] = vbap_five_point_one(direction);
					Pan::of(&[(0, first, first_gain * gain), (0, second, second_gain * gain)])
				}
			}
		}
		Placement::Around { gain, .. } if !gain.is_finite() || gain <= 0.0 => Pan::of(&[]),
		Placement::Around { gain, left } => match (layout, mix_inputs(layout, placement, sample_channels)) {
			(ChannelLayout::Mono, _) => Pan::of(&[(0, 0, gain)]),
			// A mono sample comes from all around: every full-range speaker at the same gain, at unit power.
			(ChannelLayout::Stereo, 1) => Pan::of(&[(0, FRONT_LEFT, CENTER_GAIN * gain), (0, FRONT_RIGHT, CENTER_GAIN * gain)]),
			(ChannelLayout::FivePointOne, 1) => {
				Pan::of(&FIVE_POINT_ONE_RING.map(|(speaker, _)| (0, speaker, FIVE_SPEAKER_GAIN * gain)))
			}
			// Each channel pans from its side's direction, the right side opposite the left.
			(ChannelLayout::Stereo, _) => {
				let [left_to_left, left_to_right] = equal_power(left[0]);
				let [right_to_left, right_to_right] = equal_power(-left[0]);
				Pan::of(&[
					(0, FRONT_LEFT, left_to_left * gain),
					(0, FRONT_RIGHT, left_to_right * gain),
					(1, FRONT_LEFT, right_to_left * gain),
					(1, FRONT_RIGHT, right_to_right * gain),
				])
			}
			(ChannelLayout::FivePointOne, _) => {
				let [(a, a_gain), (b, b_gain)] = vbap_five_point_one(left);
				let [(c, c_gain), (d, d_gain)] = vbap_five_point_one([-left[0], -left[1]]);
				Pan::of(&[
					(0, a, a_gain * gain),
					(0, b, b_gain * gain),
					(1, c, c_gain * gain),
					(1, d, d_gain * gain),
				])
			}
		},
	}
}

/// Returns OpenAL 1.1's inverse distance clamped gain at `distance` meters, with no maximum distance.
pub(crate) fn attenuation(distance: f32) -> f32 {
	if !distance.is_finite() {
		return 0.0;
	}
	let distance = distance.max(REFERENCE_DISTANCE);
	REFERENCE_DISTANCE / (REFERENCE_DISTANCE + ROLLOFF_FACTOR * (distance - REFERENCE_DISTANCE))
}

/// Returns the left and right gains of equal-power panning at lateral position `p`, from -1 (left) to 1 (right).
pub(crate) fn equal_power(p: f32) -> [f32; 2] {
	let p = if p.is_finite() { p.clamp(-1.0, 1.0) } else { 0.0 };
	let angle = (p + 1.0) * FRAC_PI_4;
	[angle.cos(), angle.sin()]
}

/// Returns the two speakers around the horizontal unit `direction`, `(x, z)` with +X right and +Z ahead, and their
/// gains by two-dimensional vector base amplitude panning (Pulkki, 1997), normalized so their squares add to one.
///
/// The pair is the one whose arc holds the direction: clockwise of its first speaker and anticlockwise of its second,
/// both told by the sign of a cross product, so no angle is computed.
pub(crate) fn vbap_five_point_one(direction: [f32; 2]) -> [(u8, f32); 2] {
	if !direction[0].is_finite() || !direction[1].is_finite() {
		return [(FRONT_CENTER, 1.0), (FRONT_RIGHT, 0.0)];
	}
	// The sine of the clockwise angle from `from` to `to`.
	let clockwise = |from: [f32; 2], to: [f32; 2]| from[1] * to[0] - from[0] * to[1];
	let pair = (0..FIVE_POINT_ONE_RING.len())
		.find(|&index| {
			let (_, start) = FIVE_POINT_ONE_RING[index];
			let (_, end) = FIVE_POINT_ONE_RING[(index + 1) % FIVE_POINT_ONE_RING.len()];
			clockwise(start, direction) >= 0.0 && clockwise(direction, end) > 0.0
		})
		.unwrap_or(0);
	let (first, [first_x, first_z]) = FIVE_POINT_ONE_RING[pair];
	let (second, [second_x, second_z]) = FIVE_POINT_ONE_RING[(pair + 1) % FIVE_POINT_ONE_RING.len()];

	// Solve `p = g1·l1 + g2·l2` for the gains, the inverse of the matrix of the pair's speaker directions.
	let [source_x, source_z] = direction;
	let determinant = first_x * second_z - second_x * first_z;
	let first_gain = ((source_x * second_z - second_x * source_z) / determinant).max(0.0);
	let second_gain = ((first_x * source_z - source_x * first_z) / determinant).max(0.0);
	let norm = first_gain.hypot(second_gain);
	if !norm.is_finite() || norm <= f32::EPSILON {
		return [(FRONT_CENTER, 1.0), (FRONT_RIGHT, 0.0)];
	}
	[(first, first_gain / norm), (second, second_gain / norm)]
}

/// Returns the source's horizontal unit direction `(x, z)` in the microphone's plane; a source with no horizontal
/// offset is heard straight ahead. Its `x` is the lateral position equal-power panning takes.
fn direction([x, _, z]: [f32; 3]) -> [f32; 2] {
	let horizontal = x.hypot(z);
	if !horizontal.is_finite() || horizontal < DIRECTIONLESS_DISTANCE {
		[0.0, 1.0]
	} else {
		[x / horizontal, z / horizontal]
	}
}

#[cfg(test)]
mod tests {
	use math::assert_float_eq;

	use super::*;

	/// The horizontal direction at `degrees` clockwise from straight ahead.
	fn toward(degrees: f32) -> [f32; 2] {
		let (x, z) = degrees.to_radians().sin_cos();
		[x, z]
	}

	#[test]
	fn attenuation_follows_the_inverse_distance_clamped_model() {
		assert_eq!(attenuation(0.0), 1.0);
		assert_eq!(attenuation(0.5), 1.0);
		assert_eq!(attenuation(1.0), 1.0);
		assert_float_eq!(attenuation(2.0), 0.5);
		assert_float_eq!(attenuation(10.0), 0.1);
	}

	#[test]
	fn equal_power_panning_keeps_unit_power_and_centers_at_minus_three_decibels() {
		let [left, right] = equal_power(0.0);

		assert_float_eq!(left, CENTER_GAIN);
		assert_float_eq!(right, CENTER_GAIN);
		assert_float_eq!(equal_power(-1.0)[0], 1.0);
		assert_float_eq!(equal_power(1.0)[1], 1.0);
		for step in -10..=10 {
			let [left, right] = equal_power(step as f32 / 10.0);
			assert_float_eq!(left * left + right * right, 1.0);
		}
	}

	#[test]
	fn vbap_at_a_speaker_plays_only_that_speaker() {
		for (speaker, degrees) in [
			(FRONT_CENTER, 0.0),
			(FRONT_RIGHT, 30.0),
			(SIDE_RIGHT, 110.0),
			(SIDE_LEFT, 250.0),
			(FRONT_LEFT, 330.0),
		] {
			let gains = vbap_five_point_one(toward(degrees));
			let on_speaker: f32 = gains
				.iter()
				.filter(|(index, _)| *index == speaker)
				.map(|(_, gain)| *gain)
				.sum();
			let elsewhere: f32 = gains
				.iter()
				.filter(|(index, _)| *index != speaker)
				.map(|(_, gain)| *gain)
				.sum();

			assert_float_eq!(on_speaker, 1.0, "speaker {speaker} at {degrees}° got {gains:?}");
			assert_float_eq!(elsewhere, 0.0, "speaker {speaker} at {degrees}° leaked {gains:?}");
		}
	}

	#[test]
	fn vbap_keeps_unit_power_at_every_azimuth() {
		for degrees in (0..360).step_by(5) {
			let [(_, first), (_, second)] = vbap_five_point_one(toward(degrees as f32));

			assert_float_eq!(first * first + second * second, 1.0, "{degrees}°");
		}
	}

	#[test]
	fn vbap_plays_a_source_behind_on_the_side_speakers() {
		let gains = vbap_five_point_one(toward(180.0));

		assert_eq!([gains[0].0, gains[1].0], [SIDE_RIGHT, SIDE_LEFT]);
		assert_float_eq!(gains[0].1, gains[1].1);
	}

	#[test]
	fn non_diegetic_playbacks_follow_the_layout_table() {
		let center = |layout, channels| pan(layout, Placement::NonDiegetic, channels);

		assert_eq!(center(ChannelLayout::Mono, 2), Pan::of(&[(0, 0, 1.0)]));
		assert_eq!(
			center(ChannelLayout::Stereo, 1),
			Pan::of(&[(0, 0, CENTER_GAIN), (0, 1, CENTER_GAIN)])
		);
		assert_eq!(center(ChannelLayout::FivePointOne, 1), Pan::of(&[(0, 2, 1.0)]));
		assert_eq!(center(ChannelLayout::FivePointOne, 2), Pan::of(&[(0, 0, 1.0), (1, 1, 1.0)]));
		assert_eq!(mix_inputs(ChannelLayout::Mono, Placement::NonDiegetic, 2), 1);
		assert_eq!(mix_inputs(ChannelLayout::Stereo, Placement::at([0.0; 3], Front::POINT), 2), 1);
	}

	#[test]
	fn positioned_sources_pan_by_direction_and_fade_by_distance() {
		let right = pan(ChannelLayout::Stereo, Placement::at([2.0, 0.0, 0.0], Front::POINT), 1);

		assert_float_eq!(right.as_slice()[0].gain, 0.0);
		assert_float_eq!(right.as_slice()[1].gain, 0.5);

		let ahead = pan(ChannelLayout::FivePointOne, Placement::at([0.0, 0.0, 10.0], Front::POINT), 2);
		let center: f32 = ahead
			.as_slice()
			.iter()
			.filter(|tap| tap.speaker == FRONT_CENTER)
			.map(|tap| tap.gain)
			.sum();

		assert_float_eq!(center, 0.1);

		// Straight above has no horizontal direction, so it's heard straight ahead.
		let above = pan(ChannelLayout::Stereo, Placement::at([0.0, 1.0, 0.0], Front::POINT), 1);

		assert_float_eq!(above.as_slice()[0].gain, CENTER_GAIN);
		assert_float_eq!(above.as_slice()[1].gain, CENTER_GAIN);
		assert_eq!(pan(ChannelLayout::Stereo, Placement::Silent, 1).as_slice(), &[]);
	}

	#[test]
	fn a_front_centers_sources_inside_its_angle_and_pans_the_rest_by_how_far_out_they_lie() {
		let front = Front::new(std::f32::consts::FRAC_PI_2);
		let direction = |position| match Placement::at(position, front) {
			Placement::At { direction, .. } => direction,
			placement => panic!("expected a point source, got {placement:?}"),
		};

		// Inside the 90° front, even near its edge, a source is heard straight ahead.
		assert_float_eq!(direction([2.9, 0.0, 3.0])[0], 0.0);
		// Past its edge, only the offset outside it pans: 1 m out at 3 m ahead.
		let past = direction([4.0, 0.0, 3.0]);
		assert_float_eq!(past[0], 1.0 / 10.0_f32.sqrt());
		// Level with the microphone, a source is fully on its side; behind, it pans by its own azimuth.
		assert_float_eq!(direction([-2.0, 0.0, 0.0])[0], -1.0);
		assert_float_eq!(direction([1.0, 0.0, -1.0])[0], std::f32::consts::FRAC_1_SQRT_2);
		// The distance stays the microphone's.
		let Placement::At { distance, .. } = Placement::at([4.0, 0.0, 3.0], front) else {
			unreachable!()
		};
		assert_float_eq!(distance, 5.0);
	}

	/// The gain `pan` sends from `input` to `speaker`.
	fn send(pan: &Pan, input: u8, speaker: u8) -> f32 {
		pan.as_slice()
			.iter()
			.filter(|tap| tap.input == input && tap.speaker == speaker)
			.map(|tap| tap.gain)
			.sum()
	}

	#[test]
	fn a_stereo_volume_turns_its_channels_with_the_microphone() {
		// Facing the volume's +Z, its left side is the microphone's left.
		let facing = pan(
			ChannelLayout::Stereo,
			Placement::Around {
				gain: 1.0,
				left: [-1.0, 0.0],
			},
			2,
		);

		assert_float_eq!(send(&facing, 0, FRONT_LEFT), 1.0);
		assert_float_eq!(send(&facing, 1, FRONT_RIGHT), 1.0);
		assert_float_eq!(send(&facing, 0, FRONT_RIGHT), 0.0);

		// Turned around, the volume's left side is behind the microphone's right.
		let turned = pan(
			ChannelLayout::Stereo,
			Placement::Around {
				gain: 0.5,
				left: [1.0, 0.0],
			},
			2,
		);

		assert_float_eq!(send(&turned, 0, FRONT_RIGHT), 0.5);
		assert_float_eq!(send(&turned, 1, FRONT_LEFT), 0.5);

		// On 5.1 a side straight ahead plays on the center speaker and the other side's straight behind, between the
		// side speakers.
		let ahead = pan(
			ChannelLayout::FivePointOne,
			Placement::Around {
				gain: 1.0,
				left: [0.0, 1.0],
			},
			2,
		);

		assert_float_eq!(send(&ahead, 0, FRONT_CENTER), 1.0);
		assert_float_eq!(send(&ahead, 1, SIDE_LEFT), send(&ahead, 1, SIDE_RIGHT));
	}

	#[test]
	fn a_mono_volume_plays_on_every_full_range_speaker_at_unit_power() {
		let around = Placement::Around {
			gain: 1.0,
			left: [-1.0, 0.0],
		};
		let surround = pan(ChannelLayout::FivePointOne, around, 1);
		let power: f32 = surround.as_slice().iter().map(|tap| tap.gain * tap.gain).sum();

		assert_eq!(surround.as_slice().len(), 5);
		assert_float_eq!(power, 1.0);
		assert_eq!(
			pan(ChannelLayout::Stereo, around, 1),
			Pan::of(&[(0, 0, CENTER_GAIN), (0, 1, CENTER_GAIN)])
		);
		assert_eq!(mix_inputs(ChannelLayout::Stereo, around, 2), 2);
		assert_eq!(
			pan(
				ChannelLayout::Stereo,
				Placement::Around {
					gain: 0.0,
					left: [-1.0, 0.0]
				},
				2
			)
			.as_slice(),
			&[]
		);
	}

	#[test]
	fn degenerate_and_non_finite_spatial_inputs_never_produce_nan() {
		for bad in [
			[f32::NAN, 0.0, 0.0],
			[0.0, f32::INFINITY, 0.0],
			[1e30, 1e30, 1e30],
		] {
			assert_eq!(Placement::at(bad, Front::POINT), Placement::Silent);
		}
		assert_eq!(attenuation(f32::NAN), 0.0);
		assert_eq!(attenuation(f32::INFINITY), 0.0);

		for p in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
			let [l, r] = equal_power(p);
			assert!(l.is_finite() && r.is_finite());
		}

		for dir in [[0.0, 0.0], [f32::NAN, f32::NAN], [f32::INFINITY, 0.0]] {
			let [(_, g0), (_, g1)] = vbap_five_point_one(dir);
			assert!(g0.is_finite() && g1.is_finite());
			assert_float_eq!(g0 * g0 + g1 * g1, 1.0);
		}

		for layout in [ChannelLayout::Mono, ChannelLayout::Stereo, ChannelLayout::FivePointOne] {
			let p = pan(
				layout,
				Placement::Around {
					gain: f32::NAN,
					left: [f32::NAN, 0.0],
				},
				2,
			);
			assert!(p.as_slice().is_empty());
		}
	}
}
