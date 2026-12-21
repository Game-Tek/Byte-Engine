//! Prepared runtime audio graph plans and processors.

use super::*;

/// The `CompiledAudioGraph` struct carries validated sample and processing
/// settings from graph creation to resource loading.
#[derive(Debug, Clone)]
pub(crate) struct CompiledAudioGraph {
	pub(crate) resource_id: String,
	/// The channel its playback joins, or `None` for `master`; the authored graph's, set when it's published.
	pub(crate) channel: Option<Cow<'static, str>>,
	pub(crate) plan: AudioGraphRenderPlan,
}

impl CompiledAudioGraph {
	/// Separates the resource request from the render plan retained while that
	/// resource loads.
	pub(crate) fn into_parts(self) -> (String, AudioGraphRenderPlan) {
		// The channel was read when the playback was routed, so the plan doesn't carry it.
		(self.resource_id, self.plan)
	}
}

/// The `AudioGraphRenderPlan` struct preserves validated playback and
/// processing state while the graph's sample resource loads.
#[derive(Debug, Clone)]
pub(crate) struct AudioGraphRenderPlan {
	pub(crate) playback_mode: SamplePlaybackMode,
	pub(crate) playback_rate: PlaybackRate,
	pub(crate) processors: AudioProcessors,
	pub(crate) muted: bool,
	pub(crate) muted_drain_latency: usize,
}

/// Selects what happens when the graph's sample reaches its final frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SamplePlaybackMode {
	Once,
	Loop,
}

/// The `PlaybackRate` struct keeps one authored varispeed rate as an exact
/// rational value for drift-free source-phase accumulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlaybackRate {
	pub(crate) numerator: u64,
	pub(crate) denominator: u64,
}

impl PlaybackRate {
	pub(crate) const UNITY: Self = Self {
		numerator: 1,
		denominator: 1,
	};

	/// Converts the exact binary value of a validated positive `f32` rate into
	/// its smallest power-of-two fraction.
	pub(super) fn from_rate(rate: f32) -> Self {
		debug_assert!(rate.is_finite() && rate > 0.0);
		let bits = rate.to_bits();
		let significand = u64::from((bits & 0x7f_ffff) | 0x80_0000);
		let binary_exponent = ((bits >> 23) & 0xff) as i32 - 127 - 23;
		let (mut numerator, mut denominator) = if binary_exponent >= 0 {
			(significand << binary_exponent, 1)
		} else {
			(significand, 1_u64 << -binary_exponent)
		};
		let common_power_of_two = numerator.trailing_zeros().min(denominator.trailing_zeros());
		numerator >>= common_power_of_two;
		denominator >>= common_power_of_two;
		Self { numerator, denominator }
	}
}

/// Describes one allocation-free processor in a compiled graph.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum AudioProcessor {
	Gain(f32),
	PitchShift(f32),
	Custom(CustomAudioFunction),
}

impl AudioProcessor {
	/// Returns the output tail that must elapse after the source ends.
	pub(super) fn latency(&self) -> usize {
		match self {
			Self::Gain(_) => 0,
			Self::PitchShift(_) => pitch_shift::PITCH_SHIFT_LATENCY,
			Self::Custom(_) => 0,
		}
	}

	/// Prepares this processor for a sample of `channels` channels before it crosses to the audio worker.
	pub(crate) fn prepare(self, channels: usize) -> RuntimeAudioProcessor {
		match self {
			Self::Gain(gain) => RuntimeAudioProcessor::Gain(gain),
			// Each channel keeps its own phase-vocoder state.
			Self::PitchShift(ratio) => RuntimeAudioProcessor::PitchShift(
				(0..channels).map(|_| pitch_shift::PitchShiftProcessor::new(ratio)).collect(),
			),
			Self::Custom(function) => RuntimeAudioProcessor::Custom(function.create()),
		}
	}
}

/// Allocation-free runtime block processor prepared for the audio worker.
pub(crate) enum RuntimeAudioProcessor {
	Gain(f32),
	PitchShift(Box<[pitch_shift::PitchShiftProcessor]>),
	Custom(RuntimeCustomFunction),
}

impl RuntimeAudioProcessor {
	/// Processes one block of `channels` equal planar runs, one per channel of the sample, in place.
	pub(crate) fn process(
		&mut self,
		context: &mut AudioProcessContext,
		time: AudioGraphTime,
		samples: &mut [f32],
		channels: usize,
	) {
		match self {
			Self::Gain(gain) => {
				for sample in samples {
					*sample *= *gain;
				}
			}
			Self::PitchShift(shifters) => {
				debug_assert_eq!(channels, shifters.len());
				let frames = samples.len() / channels;
				for (shifter, run) in shifters.iter_mut().zip(samples.chunks_exact_mut(frames.max(1))) {
					shifter.process(&mut context.pitch_shift, run);
				}
			}
			Self::Custom(function) => function(time, samples, channels),
		}
	}
}

/// The `AudioProcessContext` struct holds state that every playback on one
/// audio worker can reuse, such as FFT plans.
///
/// The audio worker owns one context and lends it to each
/// [`RuntimeAudioProcessor::process`] call, so processors do not keep their
/// own copy of that state.
pub(crate) struct AudioProcessContext {
	pub(super) pitch_shift: pitch_shift::PitchShiftPlans,
}

impl AudioProcessContext {
	/// Builds the reusable processing state. Call this off the audio thread, because it plans FFTs.
	pub(crate) fn new() -> Self {
		Self {
			pitch_shift: pitch_shift::PitchShiftPlans::new(),
		}
	}
}

impl AudioGraphRenderPlan {
	/// Allocates stateful processors for a sample of `channels` channels on the loader task before playback.
	pub(crate) fn prepare(mut self, channels: usize) -> PreparedAudioGraphRenderPlan {
		// Keep latency accounting off the audio worker. Muted plans already
		// carry the latency of processors removed during compilation.
		let drain_latency = self.muted_drain_latency + self.processors.iter().map(AudioProcessor::latency).sum::<usize>();
		// The mixer can apply a terminal gain while adding the graph block to
		// the destination, avoiding a separate traversal of that block.
		let output_gain = match self.processors.last() {
			Some(AudioProcessor::Gain(gain)) => {
				let gain = *gain;
				self.processors.pop();
				gain
			}
			Some(AudioProcessor::PitchShift(_) | AudioProcessor::Custom(_)) | None => 1.0,
		};
		PreparedAudioGraphRenderPlan {
			playback_mode: self.playback_mode,
			playback_rate: self.playback_rate,
			processors: self
				.processors
				.into_iter()
				.map(|processor| processor.prepare(channels))
				.collect(),
			output_gain,
			muted: self.muted,
			drain_latency,
		}
	}
}

/// The `PreparedAudioGraphRenderPlan` struct owns initialized processing state
/// ready to move to the audio worker.
pub(crate) struct PreparedAudioGraphRenderPlan {
	pub(crate) playback_mode: SamplePlaybackMode,
	pub(crate) playback_rate: PlaybackRate,
	pub(crate) processors: RuntimeAudioProcessors,
	pub(crate) output_gain: f32,
	pub(crate) muted: bool,
	pub(crate) drain_latency: usize,
}
