//! Run with `cargo bench -p byte-engine --bench audio_graph`.

use ahi::audio_hardware_interface::ChannelLayout;
use byte_engine::audio::{
	audio_system::{AudioGraphBenchRunner, BenchPlacement},
	graph::fns,
};
use divan::{Bencher, counter::ItemsCount};

const PERIOD_SIZE: usize = 256;

#[derive(Clone, Copy)]
enum AudioGraphBenchmark {
	DirectUnity,
	Resample44100To48000,
	CustomProcessor,
	PitchShiftUp,
	PitchShiftDown,
	StereoMusic,
	PositionedStereo,
	PositionedFivePointOne,
	PairCrossingRamp,
	AmbientVolume,
}

struct AudioGraphBenchmarkState {
	runner: AudioGraphBenchRunner,
	crossing: Option<[BenchPlacement; 2]>,
	period: usize,
}

impl AudioGraphBenchmarkState {
	fn new(benchmark: AudioGraphBenchmark) -> Self {
		use AudioGraphBenchmark::*;
		let (layout, channels, placement) = match benchmark {
			DirectUnity | Resample44100To48000 | CustomProcessor | PitchShiftUp | PitchShiftDown => {
				(ChannelLayout::Mono, 1, BenchPlacement::NonDiegetic)
			}
			StereoMusic => (ChannelLayout::Stereo, 2, BenchPlacement::NonDiegetic),
			PositionedStereo => (ChannelLayout::Stereo, 2, BenchPlacement::Point([3.0, 0.0, 4.0])),
			PositionedFivePointOne | PairCrossingRamp => {
				(ChannelLayout::FivePointOne, 1, BenchPlacement::Point([3.0, 0.0, 4.0]))
			}
			AmbientVolume => (
				ChannelLayout::FivePointOne,
				2,
				BenchPlacement::Around {
					gain: 1.0,
					left: [-0.6, 0.8],
				},
			),
		};
		let samples = (0..65_536 * channels)
			.map(|index| (index as f32 * 0.017).sin() * 0.25)
			.collect::<Vec<_>>()
			.into_boxed_slice();
		let base = fns::r#loop(fns::sample("benchmark"));
		let (source_rate, graph) = match benchmark {
			Resample44100To48000 => (44_100, base),
			CustomProcessor => (
				48_000,
				fns::custom(base, |_, samples, _| {
					for sample in samples {
						*sample = sample.mul_add(0.75, 0.01);
					}
				}),
			),
			PitchShiftUp => (48_000, fns::pitch_shift(base, 1.5)),
			PitchShiftDown => (48_000, fns::pitch_shift(base, 0.5)),
			_ => (48_000, base),
		};
		let crossing = matches!(benchmark, PairCrossingRamp)
			.then_some([BenchPlacement::Point([3.0, 0.0, 4.0]), BenchPlacement::Point([4.0, 0.0, -3.0])]);
		Self {
			runner: AudioGraphBenchRunner::new(layout, channels, source_rate, PERIOD_SIZE, samples, graph, placement),
			crossing,
			period: 0,
		}
	}

	fn render_period(&mut self) {
		if let Some(crossing) = self.crossing {
			self.period += 1;
			self.runner.retarget(crossing[self.period % 2], 1);
		}
		self.runner.render_period();
	}
}

fn main() {
	divan::main();
}

fn benchmark(bencher: Bencher, benchmark: AudioGraphBenchmark) {
	let mut state = AudioGraphBenchmarkState::new(benchmark);
	bencher
		.counter(ItemsCount::new(PERIOD_SIZE))
		.bench_local(|| state.render_period());
}

#[divan::bench]
fn direct_unity(bencher: Bencher) {
	benchmark(bencher, AudioGraphBenchmark::DirectUnity);
}

#[divan::bench]
fn resample_44100_to_48000(bencher: Bencher) {
	benchmark(bencher, AudioGraphBenchmark::Resample44100To48000);
}

#[divan::bench]
fn custom_processor(bencher: Bencher) {
	benchmark(bencher, AudioGraphBenchmark::CustomProcessor);
}

#[divan::bench]
fn pitch_shift_up_1_5x(bencher: Bencher) {
	benchmark(bencher, AudioGraphBenchmark::PitchShiftUp);
}

#[divan::bench]
fn pitch_shift_down_0_5x(bencher: Bencher) {
	benchmark(bencher, AudioGraphBenchmark::PitchShiftDown);
}

#[divan::bench]
fn stereo_music_on_stereo(bencher: Bencher) {
	benchmark(bencher, AudioGraphBenchmark::StereoMusic);
}

#[divan::bench]
fn positioned_stereo_on_stereo(bencher: Bencher) {
	benchmark(bencher, AudioGraphBenchmark::PositionedStereo);
}

#[divan::bench]
fn positioned_mono_on_5_1(bencher: Bencher) {
	benchmark(bencher, AudioGraphBenchmark::PositionedFivePointOne);
}

#[divan::bench]
fn pair_crossing_ramp_on_5_1(bencher: Bencher) {
	benchmark(bencher, AudioGraphBenchmark::PairCrossingRamp);
}

#[divan::bench]
fn ambient_volume_stereo_on_5_1(bencher: Bencher) {
	benchmark(bencher, AudioGraphBenchmark::AmbientVolume);
}
