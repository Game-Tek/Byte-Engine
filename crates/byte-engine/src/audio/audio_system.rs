use ahi::{
	self, Device, Silent,
	audio_hardware_interface::{
		AudioDeviceError, AudioHardwareInterface, AudioPlayError, ChannelLayout, HardwareParameters, Streams, WritePlayFunction,
	},
};

use super::{
	channel::{CHANNEL_CAPACITY, MASTER_CHANNEL},
	generator::{Generator, PlaybackSettings, PlaybackState},
	graph::{
		AudioGraphTime, AudioProcessContext, PlaybackRate, PreparedAudioGraphRenderPlan, RuntimeAudioProcessors,
		SamplePlaybackMode,
	},
	sample_loader::{AUDIO_SAMPLE_RELEASE_CAPACITY, AudioSampleLease, AudioSampleLeaseId, STREAM_PAGES},
	spatial::{self, Pan, Placement, Taps},
	voice::{VOICE_CAPACITY, Voice},
};

/// The `DefaultAudioSystem` struct mixes generators and audio graph playbacks into the platform audio device's
/// speaker layout.
///
/// It is normally created by
/// `crate::application::graphics::GraphicsApplication::setup_default_audio` rather than directly, which feeds it the
/// playbacks the application's router starts. After setup, publish a [`Generator`] through
/// `crate::application::graphics::GraphicsApplication::generator_factory` so
/// the worker can mix it into the hardware stream, or publish an
/// [`super::graph::AudioGraph`] or an [`super::graph::AudioGraphAsset`] on a scene.
pub struct DefaultAudioSystem {
	output: Output,
	layout: ChannelLayout,
	mixer: Mixer,
	/// What each voice plays, indexed by [`Voice::slot`].
	voices: Box<[VoiceSlot]>,
	/// The linear volume of each channel; `master`'s is first.
	channel_volumes: [f32; CHANNEL_CAPACITY],
	/// One period of speaker frames, for streams the mix can't add into directly.
	mix_buffer: Vec<f32>,
	last_reported_underrun_count: usize,
	released_sample_leases: Vec<AudioSampleLeaseId>,
	/// Voices that ended since the router last collected them.
	finished_voices: Vec<Voice>,
}

/// The `Output` enum is where mixed periods go: the platform device, or a silent clock at the device's pace once
/// there is none, so sounds still end at their real length.
enum Output {
	Device(Device),
	Silent(Silent),
}

impl Output {
	fn play(&mut self, wpf: impl WritePlayFunction) -> Result<usize, AudioPlayError> {
		match self {
			Self::Device(device) => device.play(wpf),
			Self::Silent(silent) => silent.play(wpf),
		}
	}

	fn wait_for_playback_space(&self) {
		match self {
			Self::Device(device) => device.wait_for_playback_space(),
			Self::Silent(silent) => silent.wait_for_playback_space(),
		}
	}

	fn get_underrun_count(&self) -> usize {
		match self {
			Self::Device(device) => device.get_underrun_count(),
			Self::Silent(_) => 0,
		}
	}
}

/// The `VoiceSlot` struct keeps what the router asked of one voice, whether its graph is still loading or playing.
#[derive(Clone, Copy)]
struct VoiceSlot {
	generation: u32,
	live: bool,
	channel: u8,
	placement: Placement,
	/// The voice's index in the mixer's graphs once its sample is resident.
	player: Option<u8>,
}

impl VoiceSlot {
	const EMPTY: Self = Self {
		generation: 0,
		live: false,
		channel: MASTER_CHANNEL,
		placement: Placement::NonDiegetic,
		player: None,
	};

	fn holds(&self, voice: Voice) -> bool {
		self.live && self.generation == voice.generation
	}
}

impl DefaultAudioSystem {
	/// Opens the default audio device in `layout`, or in the device's own layout when it's `None`, and preallocates
	/// its playback and mix storage. Without a device, or when not `audible`, it mixes into a silent output at the same
	/// pace, so playbacks keep their timing but nothing reaches the speakers.
	///
	/// Applications normally call
	/// `crate::application::graphics::GraphicsApplication::setup_default_audio` instead, which passes `audible = false`
	/// for unattended runs. Custom audio workers can add sources next and repeatedly call [`Self::render_available`].
	pub fn new(layout: Option<ChannelLayout>, audible: bool) -> Self {
		let params = match layout {
			Some(layout) => HardwareParameters::new().layout(layout),
			None => HardwareParameters::new(),
		};
		let device = if audible { Device::new(params).map(Some) } else { Ok(None) };
		let output = match device {
			Ok(Some(device)) => Output::Device(device),
			Ok(None) => Output::Silent(Silent::new(params).expect("A silent output opens with any parameters.")),
			Err(error) => {
				log::warn!(
					"Audio output could not open, so sounds play silently. The most likely cause is that the machine has no audio device or the default one is busy: {error} Connect or enable an audio device and restart the application."
				);
				Output::Silent(Silent::new(params).expect("A silent output opens with any parameters."))
			}
		};
		let (period_size, layout, sample_rate) = match &output {
			Output::Device(device) => (device.get_period_size(), device.get_layout(), device.get_sample_rate()),
			Output::Silent(silent) => (silent.get_period_size(), silent.get_layout(), silent.get_sample_rate()),
		};
		log::info!("Audio output opened in {layout} at {sample_rate} Hz, {period_size} frames per period.");

		Self {
			output,
			layout,
			mixer: Mixer {
				sample_rate,
				sources: Vec::with_capacity(64),
				generator_gains: Gains::new(spatial::pan(layout, Placement::NonDiegetic, 1)),
				audio_graphs: Vec::with_capacity(VOICE_CAPACITY),
				context: AudioProcessContext::new(),
				scratch: vec![0.0; period_size * 2],
			},
			voices: vec![VoiceSlot::EMPTY; VOICE_CAPACITY].into_boxed_slice(),
			channel_volumes: [1.0; CHANNEL_CAPACITY],
			mix_buffer: vec![0.0; period_size * layout.channel_count()],
			last_reported_underrun_count: 0,
			released_sample_leases: Vec::with_capacity(AUDIO_SAMPLE_RELEASE_CAPACITY),
			finished_voices: Vec::with_capacity(VOICE_CAPACITY),
		}
	}

	/// Reports newly observed underruns since the previous render call.
	fn report_new_underruns(&mut self) {
		let underrun_count = self.output.get_underrun_count();
		if underrun_count <= self.last_reported_underrun_count {
			return;
		}

		let new_underruns = underrun_count - self.last_reported_underrun_count;
		self.last_reported_underrun_count = underrun_count;

		log::warn!(
			"Audio underrun detected: {} new event(s), total {}",
			new_underruns,
			underrun_count
		);
	}

	/// Takes ownership of a generator and mixes it into every following period.
	pub fn create_generator(&mut self, generator: Box<dyn Generator>) {
		self.mixer.sources.push(Source {
			generator,
			current_sample: 0,
		});
	}

	/// Starts `voice` on `channel`, heard from `placement`, replacing what its slot held.
	///
	/// Its graph plays once [`Self::create_audio_graph`] hands it its resident sample.
	pub(crate) fn start_voice(&mut self, voice: Voice, channel: u8, placement: Placement) {
		self.remove_player(voice.slot());
		self.voices[voice.slot()] = VoiceSlot {
			generation: voice.generation,
			live: true,
			channel,
			placement,
			player: None,
		};
	}

	/// Stops `voice` at the next period boundary. Returns whether it was still live.
	pub(crate) fn stop_voice(&mut self, voice: Voice) -> bool {
		if !self.voices[voice.slot()].holds(voice) {
			return false;
		}
		self.remove_player(voice.slot());
		self.voices[voice.slot()].live = false;
		true
	}

	/// Ends `voice` without playing on, such as when its graph failed to load or played to its end, and reports it
	/// finished.
	pub(crate) fn finish_voice(&mut self, voice: Voice) {
		if self.stop_voice(voice) {
			self.finished_voices.push(voice);
		}
	}

	/// Moves a positioned `voice` to `placement`: a position in its microphone's space, or silent when its scene has
	/// no microphone.
	pub(crate) fn place_voice(&mut self, voice: Voice, placement: Placement) {
		let slot = &mut self.voices[voice.slot()];
		if !slot.holds(voice) {
			return;
		}
		assert!(
			slot.placement.is_positioned() && placement.is_positioned(),
			"Audio voices keep the placement kind they started with."
		);
		slot.placement = placement;
		if let Some(index) = slot.player {
			let index = usize::from(index);
			let player = &mut self.mixer.audio_graphs[index];
			player.pan = spatial::pan(self.layout, placement, player.sample.sample.channel_count());
			self.retarget(index);
		}
	}

	/// Plays on the output device with this identifier, or follows the system default output when `None`.
	///
	/// An unknown device leaves playback where it is. A device that can't take the stream makes playback continue
	/// silently, as when the device is lost.
	pub(crate) fn set_output_device(&mut self, device: Option<&str>) {
		let Output::Device(output) = &mut self.output else {
			log::warn!(
				"Audio output device was not changed, because audio plays silently. The most likely cause is an unattended run, or a device lost earlier. Restart the application without `unattended` to hear audio again."
			);
			return;
		};
		match output.set_output_device(device) {
			Ok(()) => {}
			Err(AudioDeviceError::SwitchFailed) => self.fall_back_to_silent(&AudioDeviceError::SwitchFailed),
			Err(error) => log::warn!("Audio output device was not changed: {error}"),
		}
	}

	/// Replaces a device that stopped accepting periods with a silent output of the same format, so playbacks keep
	/// their timing.
	fn fall_back_to_silent(&mut self, error: &dyn std::fmt::Display) {
		log::error!(
			"Audio playback lost its device and continues silently. The most likely cause is that the audio device was removed or failed: {error} Restart the application to hear audio again."
		);
		let period_size = self.mix_buffer.len() / self.layout.channel_count();
		self.output = Output::Silent(Silent::with_period(self.mixer.sample_rate, self.layout, period_size));
	}

	/// Sets the volume of `channel`; a change to `master` reaches every playback.
	pub(crate) fn set_channel_volume(&mut self, channel: u8, volume: f32) {
		self.channel_volumes[usize::from(channel)] = volume;
		for index in 0..self.mixer.audio_graphs.len() {
			let voice = self.mixer.audio_graphs[index].voice;
			if channel == MASTER_CHANNEL || self.voices[voice.slot()].channel == channel {
				self.retarget(index);
			}
		}
		if channel == MASTER_CHANNEL {
			self.mixer
				.generator_gains
				.retarget(spatial::pan(self.layout, Placement::NonDiegetic, 1).scaled(volume));
		}
	}

	/// Hands every voice that ended to `report`, keeping the ones it can't take yet for the next call.
	pub(crate) fn flush_finished_voices(&mut self, mut report: impl FnMut(Voice) -> bool) {
		while let Some(voice) = self.finished_voices.last().copied() {
			if !report(voice) {
				break;
			}
			self.finished_voices.pop();
		}
	}

	/// Returns the volume a playback on `channel` is heard at before its own gain and placement.
	fn volume(&self, channel: u8) -> f32 {
		let master = self.channel_volumes[usize::from(MASTER_CHANNEL)];
		if channel == MASTER_CHANNEL {
			master
		} else {
			master * self.channel_volumes[usize::from(channel)]
		}
	}

	/// Points player `index`'s gains at its pan scaled by its channel's volume and its own gain.
	fn retarget(&mut self, index: usize) {
		let channel = self.voices[self.mixer.audio_graphs[index].voice.slot()].channel;
		let volume = self.volume(channel);
		let player = &mut self.mixer.audio_graphs[index];
		player.gains.retarget(player.pan.scaled(volume * player.output_gain));
	}

	/// Adds the loaded graph of `voice` without allocating audio-thread container storage.
	pub(crate) fn create_audio_graph(
		&mut self,
		voice: Voice,
		sample: AudioSampleLease,
		render_plan: PreparedAudioGraphRenderPlan,
	) {
		let slot = self.voices[voice.slot()];
		if !slot.holds(voice) {
			self.released_sample_leases.push(sample.into_id());
			return;
		}
		// The router keeps at most one live voice per slot, so the graphs fit their preallocated storage.
		assert!(
			self.mixer.audio_graphs.len() < VOICE_CAPACITY,
			"Audio graphs stay within the voice capacity the router enforces."
		);
		let channels = sample.channel_count();
		let pan = spatial::pan(self.layout, slot.placement, channels);
		let mix_inputs = spatial::mix_inputs(self.layout, slot.placement, channels);
		let gains = Gains::new(pan.scaled(self.volume(slot.channel) * render_plan.output_gain));
		self.voices[voice.slot()].player = Some(u8::try_from(self.mixer.audio_graphs.len()).expect("Graph indices fit in u8."));
		self.mixer
			.audio_graphs
			.push(AudioGraphPlayer::new(voice, sample, render_plan, pan, mix_inputs, gains));
	}

	/// Removes the player in voice slot `slot`, if it has one, and queues its sample lease for return.
	fn remove_player(&mut self, slot: usize) {
		let Some(index) = self.voices[slot].player.take() else {
			return;
		};
		let player = self.mixer.audio_graphs.swap_remove(usize::from(index));
		if let Some(moved) = self.mixer.audio_graphs.get(usize::from(index)) {
			self.voices[moved.voice.slot()].player = Some(index);
		}
		self.released_sample_leases.push(player.into_sample_lease_id());
	}

	/// Returns whether a streamed playback moved into another page of its read-ahead since the last call, so the
	/// worker asks the loader for a refill through [`AudioSampleLoaderClient::request_refill`].
	///
	/// [`AudioSampleLoaderClient::request_refill`]: super::sample_loader::AudioSampleLoaderClient::request_refill
	pub(crate) fn take_refill_request(&mut self) -> bool {
		// Every playback forgets its request, so none carries over into the next ask.
		self.mixer
			.audio_graphs
			.iter_mut()
			.fold(false, |wanted, player| player.sample.take_refill_request() | wanted)
	}

	/// Flushes returned lease IDs while retaining any that do not fit yet.
	pub(crate) fn flush_sample_lease_releases(&mut self, mut release: impl FnMut(AudioSampleLeaseId) -> bool) {
		while let Some(id) = self.released_sample_leases.last().copied() {
			if !release(id) {
				break;
			}
			self.released_sample_leases.pop();
		}
	}

	/// Mixes and submits every playback period the output can accept now.
	///
	/// Call it repeatedly from the audio worker. A device that rejects a period is replaced by a silent output of the
	/// same format, so playbacks keep their timing.
	pub fn render_available(&mut self) {
		let Self {
			output,
			mixer,
			mix_buffer,
			..
		} = self;

		// The float streams of one-sample and 5.1 frames take the mix in place; the rest convert from `mix_buffer`.
		let played = output.play(|streams| match streams {
			Streams::MonoFloat32(buffer) => mixer.mix(buffer.as_chunks_mut::<1>().0),
			Streams::FivePointOneFloat32(buffer) => mixer.mix(buffer),
			Streams::StereoFloat32(buffer) => {
				write_mixed(buffer, mix_buffer, |mix| mixer.mix(mix), |[left, right]| (left, right))
			}
			Streams::Mono16Bit(buffer) => write_mixed(buffer, mix_buffer, |mix| mixer.mix(mix), |[sample]| to_i16(sample)),
			Streams::Stereo16Bit(buffer) => write_mixed(
				buffer,
				mix_buffer,
				|mix| mixer.mix(mix),
				|[left, right]| (to_i16(left), to_i16(right)),
			),
			Streams::FivePointOne16Bit(buffer) => {
				write_mixed(buffer, mix_buffer, |mix| mixer.mix(mix), |frame: [f32; 6]| frame.map(to_i16))
			}
		});
		let frames = match played {
			Ok(frames) => frames,
			Err(error) => {
				self.fall_back_to_silent(&error);
				return;
			}
		};

		self.report_new_underruns();

		if frames == 0 {
			self.output.wait_for_playback_space();
			return;
		}

		self.mixer.advance_sources(frames);
		let mut index = 0;
		while index < self.mixer.audio_graphs.len() {
			let player = &self.mixer.audio_graphs[index];
			if player.finished() {
				// Finishing swaps the last player into `index`, which the loop checks next.
				let voice = player.voice;
				self.finish_voice(voice);
			} else {
				index += 1;
			}
		}
	}
}

/// The `Mixer` struct owns what one period mixes: generators, graph playbacks, and the scratch storage they render
/// through, so a period mixes into any speaker layout through one borrow.
struct Mixer {
	sample_rate: u32,
	sources: Vec<Source>,
	/// The gains generators mix with: non-diegetic mono on `master`.
	generator_gains: Gains,
	audio_graphs: Vec<AudioGraphPlayer>,
	context: AudioProcessContext,
	/// Two periods of samples: planar runs for graphs that process their block, the mono block generators add into,
	/// or a stereo run averaged to one point.
	scratch: Vec<f32>,
}

impl Mixer {
	/// Mixes one period of every generator, then every audio graph, into `buffer`, which it clears first.
	///
	/// Every output format mixes through this one path, instantiated once per speaker layout; the device callback only
	/// converts the result.
	fn mix<const C: usize>(&mut self, buffer: &mut [[f32; C]]) {
		buffer.fill([0.0; C]);
		let frames = buffer.len();
		if !self.sources.is_empty() {
			// Generators add into one mono block, which then mixes like a non-diegetic mono playback.
			let block = &mut self.scratch[..frames];
			block.fill(0.0);
			let settings = PlaybackSettings {
				sample_rate: self.sample_rate,
			};
			for source in &self.sources {
				let state = PlaybackState {
					current_sample: source.current_sample,
				};
				let _ = source.generator.render(settings, state, block);
			}
			mix_planar::<1, 1, C>(block, frames, buffer, self.generator_gains.period(frames));
		}
		for graph in &mut self.audio_graphs {
			graph.render(&mut self.context, self.sample_rate, buffer, &mut self.scratch[..frames * 2]);
		}
	}

	/// Moves every generator's timeline `frames` frames on and drops the generators that are done.
	fn advance_sources(&mut self, frames: usize) {
		let settings = PlaybackSettings {
			sample_rate: self.sample_rate,
		};
		self.sources.retain_mut(|source| {
			// A timeline that reaches the largest sample index stays there instead of wrapping.
			source.current_sample = source.current_sample.saturating_add(frames as u64);
			let state = PlaybackState {
				current_sample: source.current_sample,
			};
			!source.generator.done(settings, state)
		});
	}
}

/// Mixes one period into the front of `mix_buffer` as frames of `C` speakers and writes them to `destination`, one
/// frame each, through `convert`.
fn write_mixed<const C: usize, T>(
	destination: &mut [T],
	mix_buffer: &mut [f32],
	mix: impl FnOnce(&mut [[f32; C]]),
	convert: impl Fn([f32; C]) -> T,
) {
	let mix_buffer = &mut mix_buffer.as_chunks_mut::<C>().0[..destination.len()];
	mix(mix_buffer);
	for (destination, frame) in destination.iter_mut().zip(mix_buffer.iter()) {
		*destination = convert(*frame);
	}
}

/// Converts one mixed sample to the 16-bit stream format; `as` saturates samples past full scale.
fn to_i16(sample: f32) -> i16 {
	(sample * 32768.0) as i16
}

/// The `Source` struct retains one procedural generator and its output
/// timeline.
struct Source {
	generator: Box<dyn Generator>,
	current_sample: u64,
}

/// The `MixTap` struct is one input-to-speaker send for one period: its gain at the period's first frame and how much
/// the gain changes each frame after it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct MixTap {
	input: u8,
	speaker: u8,
	gain: f32,
	step: f32,
}

/// The `PeriodTaps` struct is what one playback mixes with for one period: its applied taps and its target's, which
/// differ when a source crosses into another speaker pair, one side fading out while the other fades in. The most is
/// a stereo sound volume whose four sends all move to other speakers.
#[derive(Clone, Copy, Debug)]
struct PeriodTaps {
	taps: Taps<MixTap, 8>,
	/// Whether any tap changes across the period, so the steady case mixes with plain scaled adds.
	ramp: bool,
}

/// The `Gains` struct keeps the speaker gains a playback mixed its last period with and the ones it is heading to,
/// so a change of volume or position ramps across one period instead of clicking.
#[derive(Clone, Copy, Debug)]
struct Gains {
	applied: Pan,
	target: Pan,
	/// The taps the last period mixed with, kept so a playback at rest reuses them without rebuilding.
	period: PeriodTaps,
	/// Whether the target moved away from the applied gains since the last period, worked out once per retarget so
	/// a playback at rest costs one flag check per period instead of comparing its taps.
	changed: bool,
}

impl Gains {
	/// Starts at `target` without a ramp, so a sound's first frames play at full level.
	fn new(target: Pan) -> Self {
		Self {
			applied: target,
			target,
			period: Self::steady(&target),
			changed: false,
		}
	}

	fn retarget(&mut self, target: Pan) {
		self.target = target;
		self.changed = target != self.applied;
	}

	/// Returns whether the playback is heard neither now nor at its target.
	fn is_silent(&self) -> bool {
		self.applied.as_slice().is_empty() && self.target.as_slice().is_empty()
	}

	/// Returns the taps that hold `pan` for a whole period.
	fn steady(pan: &Pan) -> PeriodTaps {
		let mut taps = Taps::new(&[]);
		for tap in pan.as_slice() {
			taps.push(MixTap {
				input: tap.input,
				speaker: tap.speaker,
				gain: tap.gain,
				step: 0.0,
			});
		}
		PeriodTaps { taps, ramp: false }
	}

	/// Returns the taps of the next period of `frames` frames and makes the target the applied gains.
	///
	/// A playback at rest returns the taps it kept, so the steady case costs a flag check per period.
	fn period(&mut self, frames: usize) -> &PeriodTaps {
		if !self.changed {
			if self.period.ramp {
				self.period = Self::steady(&self.applied);
			}
			return &self.period;
		}

		// Every send of either side ramps from its applied gain to its target gain, a missing side counting as zero.
		let mut taps = Taps::new(&[]);
		let frames = frames.max(1) as f32;
		let gain_of = |pan: &Pan, tap: &spatial::PanTap| {
			pan.as_slice()
				.iter()
				.find(|other| other.input == tap.input && other.speaker == tap.speaker)
				.map(|other| other.gain)
		};
		for tap in self.applied.as_slice() {
			let end = gain_of(&self.target, tap).unwrap_or(0.0);
			taps.push(MixTap {
				input: tap.input,
				speaker: tap.speaker,
				gain: tap.gain,
				step: (end - tap.gain) / frames,
			});
		}
		for tap in self.target.as_slice() {
			if gain_of(&self.applied, tap).is_none() {
				taps.push(MixTap {
					input: tap.input,
					speaker: tap.speaker,
					gain: 0.0,
					step: tap.gain / frames,
				});
			}
		}
		self.period = PeriodTaps { taps, ramp: true };
		self.applied = self.target;
		self.changed = false;
		&self.period
	}
}

/// Turns one sample frame of `S` channels into the `M` inputs a playback mixes: the same channels, or their equal
/// average when a stereo sample plays as one point.
#[inline(always)]
fn mix_input<const S: usize, const M: usize>(frame: [f32; S]) -> [f32; M] {
	std::array::from_fn(|input| {
		if M == S {
			frame[input]
		} else {
			frame.iter().sum::<f32>() * (1.0 / S as f32)
		}
	})
}

/// Adds one frame of `M` inputs into one speaker frame through `taps`, at frame `index` of the period.
#[inline(always)]
fn mix_frame<const M: usize, const C: usize, const RAMP: bool>(
	destination: &mut [f32; C],
	input: [f32; M],
	taps: &[MixTap],
	index: usize,
) {
	for tap in taps {
		let gain = if RAMP {
			tap.step.mul_add(index as f32, tap.gain)
		} else {
			tap.gain
		};
		destination[usize::from(tap.speaker)] += input[usize::from(tap.input)] * gain;
	}
}

/// Adds `read(input, index)` times each tap's gain into the tap's speaker of every destination frame, `first` frames
/// into the period, for a playback that mixes `M` inputs.
///
/// One pass per tap keeps the loop body free of per-frame tap lookups, so a mono playback on a mono output is one
/// contiguous multiply-add the compiler vectorizes.
#[inline(always)]
fn mix_taps<const M: usize, const C: usize>(
	destination: &mut [[f32; C]],
	taps: &PeriodTaps,
	first: usize,
	read: impl Fn(usize, usize) -> f32,
) {
	for tap in taps.taps.as_slice() {
		// A single input or speaker is known at compile time, so mono indexing folds away.
		let input = if M == 1 { 0 } else { usize::from(tap.input) };
		let speaker = if C == 1 { 0 } else { usize::from(tap.speaker) };
		assert!(
			input < M && speaker < C,
			"Audio mix taps name an input of the playback and a speaker of the layout."
		);
		if taps.ramp {
			add_tap::<C, true>(destination, tap, speaker, first, |index| read(input, index));
		} else {
			add_tap::<C, false>(destination, tap, speaker, first, |index| read(input, index));
		}
	}
}

/// Adds `input(index)` times `tap`'s gain into `speaker` of every destination frame, `first` frames into the period.
#[inline(always)]
fn add_tap<const C: usize, const RAMP: bool>(
	destination: &mut [[f32; C]],
	tap: &MixTap,
	speaker: usize,
	first: usize,
	input: impl Fn(usize) -> f32,
) {
	for (index, frame) in destination.iter_mut().enumerate() {
		let gain = if RAMP {
			tap.step.mul_add((first + index) as f32, tap.gain)
		} else {
			tap.gain
		};
		frame[speaker] += input(index) * gain;
	}
}

/// Mixes a planar block of `S` channels, each run `stride` samples apart, played as `M` inputs, into speaker frames
/// through `taps`. A stereo block played as one point averages its sides into its first run, once.
fn mix_planar<const S: usize, const M: usize, const C: usize>(
	block: &mut [f32],
	stride: usize,
	destination: &mut [[f32; C]],
	taps: &PeriodTaps,
) {
	let frames = destination.len().min(block.len() / S.max(1)).min(stride);
	let destination = &mut destination[..frames];
	if M != S {
		let (first, rest) = block.split_at_mut(stride);
		for channel in 1..S {
			for (sum, sample) in first[..frames].iter_mut().zip(&rest[(channel - 1) * stride..]) {
				*sum += sample;
			}
		}
		let first = &mut first[..frames];
		first.iter_mut().for_each(|sum| *sum *= 1.0 / S as f32);
		mix_taps::<1, C>(destination, taps, 0, |_, index| first[index]);
		return;
	}
	let runs: [&[f32]; S] = std::array::from_fn(|channel| &block[channel * stride..channel * stride + frames]);
	mix_taps::<M, C>(destination, taps, 0, |input, index| runs[input][index]);
}

/// The `SampleNode` struct retains resampling state for one loaded sample within an audio graph, whether every frame
/// is resident or it streams.
///
/// A streamed sample renders only the frames its read-ahead holds: past them it holds its place and renders nothing,
/// and it publishes where it is so the loader decodes what comes next.
struct SampleNode {
	sample: AudioSampleLease,
	playback_mode: SamplePlaybackMode,
	playback_rate: PlaybackRate,
	playhead: Playhead,
	finished: bool,
	/// The stream position last published to the loader.
	published: u64,
	/// Whether the playback moved into another page of its read-ahead since the audio system last asked.
	wants_refill: bool,
	/// Whether the playback has reported running out of decoded frames.
	reported_stall: bool,
}

impl SampleNode {
	fn new(sample: AudioSampleLease, playback_mode: SamplePlaybackMode, playback_rate: PlaybackRate) -> Self {
		Self {
			sample,
			playback_mode,
			playback_rate,
			playhead: Playhead::default(),
			finished: false,
			published: 0,
			wants_refill: false,
			reported_stall: false,
		}
	}

	/// Produces one output frame of a mono sample with exact rational phase accumulation.
	#[cfg(test)]
	fn next(&mut self, output_sample_rate: u32) -> Option<f32> {
		let mut output = 0.0;
		(self.process_block::<1>(output_sample_rate, 1, |_, [sample]| output = sample) == 1).then_some(output)
	}

	/// Returns whether the next block reads the sample at exactly its own rate, frame for frame, so it can be read in
	/// contiguous runs.
	fn is_unity(&self, output_sample_rate: u32) -> bool {
		u64::from(self.sample.sample_rate()) * self.playback_rate.numerator
			== u64::from(output_sample_rate) * self.playback_rate.denominator
			&& self.playhead.rate_phase == 0
	}

	/// Tells a streamed sample's loader where the playback is, and notes a refill each time it enters another page
	/// of its read-ahead. `requested` and `rendered` are this block's frames; rendering fewer without finishing means
	/// the read-ahead ran out.
	fn publish(&mut self, requested: usize, rendered: usize) {
		let Some(read_ahead) = self.sample.read_ahead() else {
			return;
		};
		let position = self.playhead.position();
		self.sample.publish_position(position);
		let page = (read_ahead as u64 / STREAM_PAGES).max(1);
		self.wants_refill |= position / page != self.published / page;
		self.published = position;
		if rendered < requested && !self.finished && !self.reported_stall {
			self.reported_stall = true;
			self.wants_refill = true;
			log::warn!(
				"Streamed audio ran out of decoded frames and holds its place in silence. The most likely cause is that the audio worker's loader was busy, such as loading many samples at once, for longer than the 2-second read-ahead. Spread out the loads, or store the sample on faster storage. See {}.",
				crate::online_docs_url("reference/audio#streaming")
			);
		}
	}

	/// Returns whether the playback moved into another page of its read-ahead since the last call, and forgets it.
	fn take_refill_request(&mut self) -> bool {
		std::mem::take(&mut self.wants_refill)
	}

	/// Writes a block of resampled source frames into planar runs `stride` samples apart and returns its valid length.
	fn render_planar<const S: usize>(&mut self, output_sample_rate: u32, block: &mut [f32], stride: usize) -> usize {
		if self.is_unity(output_sample_rate) {
			return self.process_unity_runs::<S>(stride, |first, run| {
				for channel in 0..S {
					let destination = &mut block[channel * stride + first..channel * stride + first + run.len()];
					for (destination, frame) in destination.iter_mut().zip(run) {
						*destination = frame[channel];
					}
				}
			});
		}
		self.process_block::<S>(output_sample_rate, stride, |index, frame| {
			for (channel, sample) in frame.into_iter().enumerate() {
				block[channel * stride + index] = sample;
			}
		})
	}

	/// Resamples one block of `S`-channel frames while reusing rate constants for every output frame.
	/// Linear interpolation wraps loops and clamps one-shot boundaries.
	fn process_block<const S: usize>(
		&mut self,
		output_sample_rate: u32,
		sample_count: usize,
		consume: impl FnMut(usize, [f32; S]),
	) -> usize {
		if self.finished {
			return 0;
		}

		let frame_count = self.sample.frame_count() as u64;
		let output_sample_rate = u64::from(output_sample_rate);
		let source_sample_rate = u64::from(self.sample.sample_rate());
		if self.playhead.source_frame >= frame_count {
			self.finished = true;
			return 0;
		}
		let phase_denominator = output_sample_rate * self.playback_rate.denominator;
		let phase_increment = source_sample_rate * self.playback_rate.numerator;
		if phase_increment == phase_denominator && self.playhead.rate_phase == 0 {
			return self.process_unity_block::<S>(sample_count, consume);
		}
		// Splitting the increment once lets the loop advance the exact rational
		// phase with additions and a carry instead of a division per sample.
		let step_frames = phase_increment / phase_denominator;
		let step_phase = phase_increment % phase_denominator;
		let frames = self.sample.frames::<S>();
		// Each output frame interpolates its frame and the next, so a stream renders only while both are ready.
		let readable = match frames.ready(self.playhead.position()) {
			u64::MAX => sample_count,
			ready => {
				let span = u128::from(ready.saturating_sub(1)) * u128::from(phase_denominator);
				let outputs = span
					.saturating_sub(u128::from(self.playhead.rate_phase))
					.div_ceil(u128::from(phase_increment));
				sample_count.min(usize::try_from(outputs).unwrap_or(usize::MAX))
			}
		};
		let rate = Rate {
			step_frames,
			step_phase,
			phase_denominator,
			frame_count,
			looping: self.playback_mode == SamplePlaybackMode::Loop,
		};
		// Resident samples read by frame and streams by position; picking the reader once keeps the branch out of the
		// per-frame loop.
		let (rendered, finished) = if frames.is_streamed() {
			resample(
				&mut self.playhead,
				rate,
				readable,
				|position, _| frames.ring_frame(position),
				consume,
			)
		} else {
			resample(
				&mut self.playhead,
				rate,
				readable,
				|_, frame| frames.resident_frame(frame),
				consume,
			)
		};
		self.finished |= finished;

		self.publish(sample_count, rendered);
		rendered
	}

	/// Reads exact-rate PCM in contiguous runs without interpolation or phase
	/// arithmetic. This is the normal path when an asset matches the device rate.
	fn process_unity_block<const S: usize>(&mut self, sample_count: usize, mut consume: impl FnMut(usize, [f32; S])) -> usize {
		self.process_unity_runs::<S>(sample_count, |first, run| {
			for (offset, &frame) in run.iter().enumerate() {
				consume(first + offset, frame);
			}
		})
	}

	/// Hands exact-rate PCM to `each` as contiguous runs of frames, with the output index of each run's first frame,
	/// and returns how many frames it handed out. A loop wraps into a second run; a one-shot ends at its last frame.
	fn process_unity_runs<const S: usize>(&mut self, sample_count: usize, mut each: impl FnMut(usize, &[[f32; S]])) -> usize {
		if self.finished {
			return 0;
		}
		let frames = self.sample.frames::<S>();
		let frame_count = self.sample.frame_count() as u64;
		if self.playhead.source_frame >= frame_count {
			self.finished = true;
			return 0;
		}
		let mut rendered = 0;

		while rendered < sample_count {
			let run = frames.run(
				self.playhead.position(),
				self.playhead.source_frame as usize,
				sample_count - rendered,
			);
			if run.is_empty() {
				// A stream's read-ahead ran out; the playback holds its place until the loader catches up.
				break;
			}
			each(rendered, run);
			rendered += run.len();
			self.playhead.source_frame += run.len() as u64;

			if self.playhead.source_frame == frame_count {
				if self.playback_mode == SamplePlaybackMode::Loop {
					self.playhead.loop_base += frame_count;
					self.playhead.source_frame = 0;
				} else {
					self.finished = true;
					break;
				}
			}
		}

		self.publish(sample_count, rendered);
		rendered
	}

	/// Advances an unheard timeline for a complete output block without reading
	/// sample data or iterating over individual frames.
	fn advance_muted(&mut self, output_sample_rate: u32, sample_count: usize) -> usize {
		if self.finished || sample_count == 0 {
			return 0;
		}

		let frame_count = self.sample.frame_count() as u64;
		if self.playhead.source_frame >= frame_count {
			self.finished = true;
			return 0;
		}

		let phase_denominator = u128::from(output_sample_rate) * u128::from(self.playback_rate.denominator);
		let phase_increment = u128::from(self.sample.sample_rate()) * u128::from(self.playback_rate.numerator);
		if self.playback_mode == SamplePlaybackMode::Loop {
			// A loop that is heard again, such as a positioned one once its scene has a microphone, continues from
			// where it would have been.
			let accumulated_phase =
				u128::from(self.playhead.rate_phase) + u128::try_from(sample_count).unwrap() * phase_increment;
			let frame = self.playhead.source_frame + u64::try_from(accumulated_phase / phase_denominator).unwrap();
			self.playhead.loop_base += frame - frame % frame_count;
			self.playhead.source_frame = frame % frame_count;
			self.playhead.rate_phase = u64::try_from(accumulated_phase % phase_denominator).unwrap();
			self.publish(sample_count, sample_count);
			return sample_count;
		}

		let phase_to_end =
			u128::from(frame_count - self.playhead.source_frame) * phase_denominator - u128::from(self.playhead.rate_phase);
		let samples_to_end = phase_to_end.div_ceil(phase_increment);
		let advanced = u128::try_from(sample_count).unwrap().min(samples_to_end);
		let accumulated_phase = u128::from(self.playhead.rate_phase) + advanced * phase_increment;
		self.playhead.source_frame += u64::try_from(accumulated_phase / phase_denominator).unwrap();
		self.playhead.rate_phase = u64::try_from(accumulated_phase % phase_denominator).unwrap();
		if self.playhead.source_frame >= frame_count {
			self.finished = true;
		}
		let advanced = usize::try_from(advanced).unwrap();
		self.publish(advanced, advanced);
		advanced
	}
}

/// The `Playhead` struct is where one playback is in its sample: the frame and the phase between it and the next,
/// and the stream position a streamed sample is read at.
#[derive(Default)]
struct Playhead {
	source_frame: u64,
	rate_phase: u64,
	/// The stream position of frame 0 in the current pass of a loop.
	loop_base: u64,
}

impl Playhead {
	/// Returns the stream position of the frame the playback reads next: frames played since it started, counting
	/// every pass of a loop.
	fn position(&self) -> u64 {
		self.loop_base + self.source_frame
	}
}

/// The `Rate` struct holds the constants one block resamples with: how far each output frame moves through the
/// sample, as whole frames and a phase over `phase_denominator`.
#[derive(Clone, Copy)]
struct Rate {
	step_frames: u64,
	step_phase: u64,
	phase_denominator: u64,
	frame_count: u64,
	looping: bool,
}

/// Resamples up to `count` output frames into `consume` with linear interpolation, reading each frame through `read`
/// with its stream position and frame index, and returns how many it rendered and whether a one-shot ended.
///
/// Interpolation wraps a loop and clamps a one-shot's last frame.
fn resample<const S: usize>(
	playhead: &mut Playhead,
	rate: Rate,
	count: usize,
	read: impl Fn(u64, usize) -> [f32; S],
	mut consume: impl FnMut(usize, [f32; S]),
) -> (usize, bool) {
	let mut rendered = 0;
	for index in 0..count {
		let current_frame = playhead.source_frame as usize;
		let position = playhead.position();
		let (next_frame, next_position) = if playhead.source_frame + 1 < rate.frame_count {
			(current_frame + 1, position + 1)
		} else if rate.looping {
			(0, position + 1)
		} else {
			(current_frame, position)
		};
		let current = read(position, current_frame);
		let next = read(next_position, next_frame);
		let fraction = playhead.rate_phase as f32 / rate.phase_denominator as f32;
		consume(
			index,
			std::array::from_fn(|channel| current[channel] + (next[channel] - current[channel]) * fraction),
		);
		rendered += 1;

		playhead.rate_phase += rate.step_phase;
		playhead.source_frame += rate.step_frames;
		if playhead.rate_phase >= rate.phase_denominator {
			playhead.rate_phase -= rate.phase_denominator;
			playhead.source_frame += 1;
		}

		if playhead.source_frame >= rate.frame_count {
			if !rate.looping {
				return (rendered, true);
			}
			// Fast rates can overshoot a short loop by more than one length.
			playhead.loop_base += playhead.source_frame - playhead.source_frame % rate.frame_count;
			playhead.source_frame %= rate.frame_count;
		}
	}
	(rendered, false)
}

/// The `AudioGraphPlayer` struct retains one loaded source, its compiled
/// processing chain, and its speaker gains for real-time playback.
struct AudioGraphPlayer {
	voice: Voice,
	sample: SampleNode,
	processors: RuntimeAudioProcessors,
	/// The speaker gains its placement asks for, before its channel's volume and its own gain.
	pan: Pan,
	/// The graph's terminal gain, folded into its speaker gains.
	output_gain: f32,
	/// 1 when the sample plays as one point or into one speaker, 2 when a stereo sample keeps its sides.
	mix_inputs: usize,
	gains: Gains,
	muted: bool,
	drain_latency: usize,
	drain_remaining: Option<usize>,
	rendered_sample_count: u64,
}

impl AudioGraphPlayer {
	fn new(
		voice: Voice,
		sample: AudioSampleLease,
		render_plan: PreparedAudioGraphRenderPlan,
		pan: Pan,
		mix_inputs: usize,
		gains: Gains,
	) -> Self {
		Self {
			voice,
			sample: SampleNode::new(sample, render_plan.playback_mode, render_plan.playback_rate),
			processors: render_plan.processors,
			pan,
			output_gain: render_plan.output_gain,
			mix_inputs,
			gains,
			muted: render_plan.muted,
			drain_latency: render_plan.drain_latency,
			drain_remaining: None,
			rendered_sample_count: 0,
		}
	}

	/// Renders one graph period and mixes it into the speaker frames of `buffer`, instantiated for the sample's
	/// channels and how many of them it mixes.
	fn render<const C: usize>(
		&mut self,
		context: &mut AudioProcessContext,
		output_sample_rate: u32,
		buffer: &mut [[f32; C]],
		graph_buffer: &mut [f32],
	) {
		match (self.sample.sample.channel_count(), self.mix_inputs) {
			(1, _) => self.render_as::<1, 1, C>(context, output_sample_rate, buffer, graph_buffer),
			(_, 1) => self.render_as::<2, 1, C>(context, output_sample_rate, buffer, graph_buffer),
			_ => self.render_as::<2, 2, C>(context, output_sample_rate, buffer, graph_buffer),
		}
	}

	/// Renders one period of an `S`-channel sample mixed as `M` inputs. A graph without processors mixes straight
	/// from the sample; one with processors renders planar runs into scratch storage, processes them through each
	/// compiled node, then mixes them.
	fn render_as<const S: usize, const M: usize, const C: usize>(
		&mut self,
		context: &mut AudioProcessContext,
		output_sample_rate: u32,
		buffer: &mut [[f32; C]],
		graph_buffer: &mut [f32],
	) {
		let frames = buffer.len();
		debug_assert!(graph_buffer.len() >= frames * S);
		if self.muted || (self.processors.is_empty() && self.gains.is_silent()) {
			let advanced = self.sample.advance_muted(output_sample_rate, frames);
			if advanced < frames && self.sample.finished {
				let remaining = self.drain_remaining.get_or_insert(self.drain_latency);
				let drained = (*remaining).min(frames - advanced);
				*remaining -= drained;
			}
			return;
		}

		let taps = self.gains.period(frames);
		if self.processors.is_empty() && self.sample.is_unity(output_sample_rate) {
			// The usual case, a sample at the device rate: each run mixes one tap at a time.
			self.sample.process_unity_runs::<S>(frames, |first, run| {
				let destination = &mut buffer[first..first + run.len()];
				if M == S {
					mix_taps::<M, C>(destination, taps, first, |input, index| run[index][input]);
				} else {
					// A stereo sample played as one point averages its sides once, then mixes as mono.
					let point = &mut graph_buffer[..run.len()];
					for (point, frame) in point.iter_mut().zip(run) {
						*point = mix_input::<S, 1>(*frame)[0];
					}
					mix_taps::<1, C>(destination, taps, first, |_, index| point[index]);
				}
			});
			return;
		}
		if self.processors.is_empty() {
			// A resampled sample mixes frame by frame as it interpolates; one steady tap, the usual case, keeps the
			// speaker and gain out of the loop.
			match (taps.taps.as_slice(), taps.ramp) {
				([tap], false) => {
					// A single input or speaker is known at compile time, so mono indexing folds away.
					let input = if M == 1 { 0 } else { usize::from(tap.input) };
					let speaker = if C == 1 { 0 } else { usize::from(tap.speaker) };
					let gain = tap.gain;
					assert!(
						input < M && speaker < C,
						"Audio mix taps name an input and a speaker of the layout."
					);
					self.sample.process_block::<S>(output_sample_rate, frames, |index, frame| {
						buffer[index][speaker] += mix_input::<S, M>(frame)[input] * gain
					});
				}
				(taps_slice, true) => {
					self.sample.process_block::<S>(output_sample_rate, frames, |index, frame| {
						mix_frame::<M, C, true>(&mut buffer[index], mix_input::<S, M>(frame), taps_slice, index)
					});
				}
				(taps_slice, false) => {
					self.sample.process_block::<S>(output_sample_rate, frames, |index, frame| {
						mix_frame::<M, C, false>(&mut buffer[index], mix_input::<S, M>(frame), taps_slice, index)
					});
				}
			}
			return;
		}

		let source_sample_count = self.sample.render_planar::<S>(output_sample_rate, graph_buffer, frames);
		let mut rendered_sample_count = source_sample_count;
		// A stream that ran out of decoded frames renders fewer without ending, so its tail waits.
		if source_sample_count < frames && self.sample.finished {
			let remaining = self.drain_remaining.get_or_insert(self.drain_latency);
			let drained = (*remaining).min(frames - source_sample_count);
			for channel in 0..S {
				let run = channel * frames;
				graph_buffer[run + source_sample_count..run + source_sample_count + drained].fill(0.0);
			}
			*remaining -= drained;
			rendered_sample_count += drained;
		}
		if S > 1 && rendered_sample_count < frames {
			// Processors see equal runs back to back, so the right run moves down to follow the shorter left one.
			graph_buffer.copy_within(frames..frames + rendered_sample_count, rendered_sample_count);
		}

		let rendered = &mut graph_buffer[..rendered_sample_count * S];
		let time = AudioGraphTime::new(self.rendered_sample_count, output_sample_rate);
		for processor in &mut self.processors {
			processor.process(context, time, rendered, S);
		}
		self.rendered_sample_count = self
			.rendered_sample_count
			.saturating_add(u64::try_from(rendered_sample_count).unwrap());
		mix_planar::<S, M, C>(rendered, rendered_sample_count, &mut buffer[..rendered_sample_count], taps);
	}

	fn finished(&self) -> bool {
		self.sample.finished && (self.drain_latency == 0 || self.drain_remaining == Some(0))
	}

	fn into_sample_lease_id(self) -> AudioSampleLeaseId {
		self.sample.sample.into_id()
	}
}

/// Callback-only fixtures used by the external audio graph benchmark target.
pub mod benchmarks {
	use ahi::audio_hardware_interface::ChannelLayout;

	use super::{AudioGraphPlayer, Gains};
	use crate::audio::{
		graph::{AudioGraphRenderPlan, AudioProcessContext, AudioProcessor, PlaybackRate, SamplePlaybackMode},
		sample_loader::AudioSampleLease,
		spatial::{self, Placement},
		voice::Voice,
	};

	/// A point source at `position` in its microphone's space, heard by a microphone without a front.
	fn point(position: [f32; 3]) -> Placement {
		Placement::at(position, spatial::Front::POINT)
	}

	pub const PERIOD_SIZE: usize = 256;

	/// The `AudioGraphBenchmark` enum selects one representative runtime graph and the output it mixes into.
	#[derive(Clone, Copy)]
	pub enum AudioGraphBenchmark {
		/// A mono sample at the device rate on a mono output.
		DirectUnity,
		Resample44100To48000,
		CustomProcessor,
		PitchShiftUp,
		PitchShiftDown,
		/// A non-diegetic stereo sample, such as music, on a stereo output.
		StereoMusic,
		/// A positioned stereo sample, averaged to a point, on a stereo output.
		PositionedStereo,
		/// A positioned mono sample on a 5.1 output.
		PositionedFivePointOne,
		/// A positioned mono sample on a 5.1 output whose position moved into another speaker pair this period.
		PairCrossingRamp,
		/// A stereo sound volume heard from inside on a 5.1 output, each channel on its own speaker pair.
		AmbientVolume,
	}

	/// The `AudioGraphBenchmarkState` struct owns one prepared graph and its
	/// reusable callback buffers.
	pub struct AudioGraphBenchmarkState {
		player: AudioGraphPlayer,
		layout: ChannelLayout,
		/// Where a crossing benchmark moves the source each period, in turn.
		crossing: Option<[Placement; 2]>,
		period: usize,
		context: AudioProcessContext,
		_samples: Box<[f32]>,
		output: Box<[f32]>,
		/// Heap scratch, as the mixer's is, so the bench state's layout doesn't move its alignment.
		graph_buffer: Box<[f32]>,
	}

	impl AudioGraphBenchmarkState {
		/// Prepares all graph state outside Divan's measured callback loop.
		pub fn new(benchmark: AudioGraphBenchmark) -> Self {
			use AudioGraphBenchmark::*;
			let (layout, channels, placement) = match benchmark {
				DirectUnity | Resample44100To48000 | CustomProcessor | PitchShiftUp | PitchShiftDown => {
					(ChannelLayout::Mono, 1, Placement::NonDiegetic)
				}
				StereoMusic => (ChannelLayout::Stereo, 2, Placement::NonDiegetic),
				PositionedStereo => (ChannelLayout::Stereo, 2, point([3.0, 0.0, 4.0])),
				PositionedFivePointOne | PairCrossingRamp => (ChannelLayout::FivePointOne, 1, point([3.0, 0.0, 4.0])),
				AmbientVolume => (
					ChannelLayout::FivePointOne,
					2,
					Placement::Around {
						gain: 1.0,
						left: [-0.6, 0.8],
					},
				),
			};
			let samples = (0..65_536 * channels)
				.map(|index| (index as f32 * 0.017).sin() * 0.25)
				.collect::<Vec<_>>()
				.into_boxed_slice();
			let (source_rate, render_plan) = match benchmark {
				Resample44100To48000 => (44_100, render_plan([], channels)),
				CustomProcessor => {
					let graph = crate::audio::graph::fns::custom(
						crate::audio::graph::fns::r#loop(crate::audio::graph::fns::sample("benchmark")),
						|_, samples, _| {
							for sample in samples {
								*sample = sample.mul_add(0.75, 0.01);
							}
						},
					);
					let (_, plan) = graph.compile().expect("valid benchmark graph").into_parts();
					(48_000, plan.prepare(channels))
				}
				PitchShiftUp => (48_000, render_plan([AudioProcessor::PitchShift(1.5)], channels)),
				PitchShiftDown => (48_000, render_plan([AudioProcessor::PitchShift(0.5)], channels)),
				_ => (48_000, render_plan([], channels)),
			};
			let sample = AudioSampleLease::for_benchmark(source_rate, channels, &samples);
			let mix_inputs = spatial::mix_inputs(layout, placement, channels);
			let pan = spatial::pan(layout, placement, channels);
			let crossing = matches!(benchmark, PairCrossingRamp).then_some([point([3.0, 0.0, 4.0]), point([4.0, 0.0, -3.0])]);
			let mut state = Self {
				player: AudioGraphPlayer::new(Voice::new(0, 0), sample, render_plan, pan, mix_inputs, Gains::new(pan)),
				layout,
				crossing,
				period: 0,
				context: AudioProcessContext::new(),
				_samples: samples,
				output: vec![0.0; PERIOD_SIZE * layout.channel_count()].into_boxed_slice(),
				graph_buffer: vec![0.0; PERIOD_SIZE * 2].into_boxed_slice(),
			};
			// Populate cold processor and sample state before Divan measures it.
			state.render_period();
			state
		}

		/// Evaluates and mixes one 256-frame hardware-style period.
		pub fn render_period(&mut self) {
			if let Some(crossing) = self.crossing {
				self.period += 1;
				let placement = crossing[self.period % 2];
				self.player.gains.retarget(spatial::pan(self.layout, placement, 1));
			}
			let (context, graph_buffer) = (&mut self.context, &mut self.graph_buffer[..]);
			match self.layout {
				ChannelLayout::Mono => self
					.player
					.render(context, 48_000, self.output.as_chunks_mut::<1>().0, graph_buffer),
				ChannelLayout::Stereo => self
					.player
					.render(context, 48_000, self.output.as_chunks_mut::<2>().0, graph_buffer),
				ChannelLayout::FivePointOne => {
					self.player
						.render(context, 48_000, self.output.as_chunks_mut::<6>().0, graph_buffer)
				}
			}
		}
	}

	fn render_plan(
		processors: impl IntoIterator<Item = AudioProcessor>,
		channels: usize,
	) -> crate::audio::graph::PreparedAudioGraphRenderPlan {
		AudioGraphRenderPlan {
			playback_mode: SamplePlaybackMode::Loop,
			playback_rate: PlaybackRate::UNITY,
			processors: processors.into_iter().collect(),
			muted: false,
			muted_drain_latency: 0,
		}
		.prepare(channels)
	}
}

#[cfg(test)]
mod tests {
	use std::sync::Mutex;

	use ahi::audio_hardware_interface::ChannelLayout;

	use super::{AudioGraphPlayer, Gains, Mixer, SampleNode, Source};
	use crate::audio::{
		generator::{Generator, PlaybackSettings, PlaybackState},
		graph::{AudioGraphRenderPlan, AudioProcessContext, AudioProcessor, PlaybackRate, SamplePlaybackMode},
		sample_loader::AudioSampleLease,
		spatial::{self, Placement},
		voice::Voice,
	};

	/// A point source at `position` in its microphone's space, heard by a microphone without a front.
	fn point(position: [f32; 3]) -> Placement {
		Placement::at(position, spatial::Front::POINT)
	}

	#[derive(Clone)]
	struct ConstantGenerator {
		value: f32,
		// Leaked so the `'static` boxed generator can report back to the test without shared ownership.
		observed: &'static Mutex<Vec<(u32, u64)>>,
	}

	fn observations() -> &'static Mutex<Vec<(u32, u64)>> {
		Box::leak(Box::new(Mutex::new(Vec::new())))
	}

	impl Generator for ConstantGenerator {
		fn render<'a>(&self, settings: PlaybackSettings, state: PlaybackState, buffer: &'a mut [f32]) -> Option<&'a [f32]> {
			self.observed
				.lock()
				.expect("expected test value")
				.push((settings.sample_rate, state.current_sample));
			for sample in buffer.iter_mut() {
				*sample += self.value;
			}
			Some(buffer)
		}

		fn done(&self, _settings: PlaybackSettings, _state: PlaybackState) -> bool {
			false
		}
	}

	#[test]
	fn a_period_mixes_every_generator_at_its_own_timeline_position() {
		let observed = observations();
		let mut mixer = Mixer {
			sample_rate: 48_000,
			sources: vec![
				Source {
					generator: Box::new(ConstantGenerator { value: 0.25, observed }),
					current_sample: 128,
				},
				Source {
					generator: Box::new(ConstantGenerator { value: -0.1, observed }),
					current_sample: u64::from(u32::MAX) + 3,
				},
			],
			generator_gains: Gains::new(spatial::pan(ChannelLayout::Mono, Placement::NonDiegetic, 1)),
			audio_graphs: Vec::new(),
			context: AudioProcessContext::new(),
			scratch: vec![0.0; 8],
		};
		let mut buffer = [[0.5]; 4];

		mixer.mix(&mut buffer);

		assert_samples_close(buffer.as_flattened(), &[0.15; 4]);
		assert_eq!(
			*observed.lock().expect("expected test value"),
			[(48_000, 128), (48_000, u64::from(u32::MAX) + 3)]
		);
	}

	fn sample_node(samples: &[f32], source_rate: u32, playback_mode: SamplePlaybackMode) -> SampleNode {
		SampleNode::new(
			AudioSampleLease::for_test(source_rate, samples.to_vec().into_boxed_slice()),
			playback_mode,
			PlaybackRate::UNITY,
		)
	}

	fn render_sample_node(node: &mut SampleNode, output_sample_rate: u32, buffer: &mut [f32]) {
		for destination in buffer {
			let Some(sample) = node.next(output_sample_rate) else {
				break;
			};
			*destination += sample;
		}
	}

	fn plan(
		playback_mode: SamplePlaybackMode,
		playback_rate: PlaybackRate,
		processors: impl IntoIterator<Item = AudioProcessor>,
		channels: usize,
	) -> crate::audio::graph::PreparedAudioGraphRenderPlan {
		AudioGraphRenderPlan {
			playback_mode,
			playback_rate,
			processors: processors.into_iter().collect(),
			muted: false,
			muted_drain_latency: 0,
		}
		.prepare(channels)
	}

	/// A player of `channels`-channel `samples` heard from `placement` on `layout`, at its plan's output gain.
	fn placed_player(
		layout: ChannelLayout,
		placement: Placement,
		channels: usize,
		samples: &[f32],
		plan: crate::audio::graph::PreparedAudioGraphRenderPlan,
		source_rate: u32,
	) -> AudioGraphPlayer {
		let pan = spatial::pan(layout, placement, channels);
		let gains = Gains::new(pan.scaled(plan.output_gain));
		AudioGraphPlayer::new(
			Voice::new(0, 0),
			AudioSampleLease::for_test_with_channels(source_rate, channels, samples.to_vec().into_boxed_slice()),
			plan,
			pan,
			spatial::mix_inputs(layout, placement, channels),
			gains,
		)
	}

	/// A player on a mono output, heard non-diegetic at its plan's output gain.
	fn graph_player(
		samples: &[f32],
		source_rate: u32,
		playback_mode: SamplePlaybackMode,
		playback_rate: PlaybackRate,
		processors: impl IntoIterator<Item = AudioProcessor>,
	) -> AudioGraphPlayer {
		let plan = plan(playback_mode, playback_rate, processors, 1);
		placed_player(ChannelLayout::Mono, Placement::NonDiegetic, 1, samples, plan, source_rate)
	}

	/// A one-shot player at the device rate heard from `placement` on `layout`.
	fn one_shot(
		layout: ChannelLayout,
		placement: Placement,
		channels: usize,
		samples: &[f32],
		processors: impl IntoIterator<Item = AudioProcessor>,
	) -> AudioGraphPlayer {
		let plan = plan(SamplePlaybackMode::Once, PlaybackRate::UNITY, processors, channels);
		placed_player(layout, placement, channels, samples, plan, 48_000)
	}

	fn muted_graph_player(
		samples: &[f32],
		source_rate: u32,
		playback_mode: SamplePlaybackMode,
		playback_rate: PlaybackRate,
		drain_latency: usize,
	) -> AudioGraphPlayer {
		let mut player = graph_player(samples, source_rate, playback_mode, playback_rate, []);
		player.muted = true;
		player.drain_latency = drain_latency;
		player
	}

	fn render_graph(player: &mut AudioGraphPlayer, output_sample_rate: u32, buffer: &mut [f32]) {
		let mut graph_buffer = vec![0.0; buffer.len() * 2];
		player.render(
			&mut AudioProcessContext::new(),
			output_sample_rate,
			buffer.as_chunks_mut::<1>().0,
			&mut graph_buffer,
		);
	}

	fn render_frames<const C: usize>(player: &mut AudioGraphPlayer, frames: usize) -> Vec<[f32; C]> {
		let mut buffer = vec![[0.0; C]; frames];
		let mut graph_buffer = vec![0.0; frames * 2];
		player.render(&mut AudioProcessContext::new(), 48_000, &mut buffer, &mut graph_buffer);
		buffer
	}

	fn assert_samples_close(actual: &[f32], expected: &[f32]) {
		assert_eq!(actual.len(), expected.len());
		for (actual, expected) in actual.iter().zip(expected) {
			assert!((actual - expected).abs() < 0.000_01, "expected {expected}, got {actual}");
		}
	}

	#[test]
	fn looping_sample_continues_across_output_periods() {
		let mut player = sample_node(&[0.0, 1.0, 2.0], 48_000, SamplePlaybackMode::Loop);
		let mut first = [0.0; 2];
		let mut second = [0.0; 5];

		render_sample_node(&mut player, 48_000, &mut first);
		render_sample_node(&mut player, 48_000, &mut second);

		assert_eq!(first, [0.0, 1.0]);
		assert_eq!(second, [2.0, 0.0, 1.0, 2.0, 0.0]);
		assert!(!player.finished);
	}

	#[test]
	fn one_shot_clamps_its_last_resampled_frame_then_finishes() {
		let mut same_rate = sample_node(&[0.0, 1.0, 2.0], 48_000, SamplePlaybackMode::Once);
		let mut same_rate_output = [0.0; 5];
		render_sample_node(&mut same_rate, 48_000, &mut same_rate_output);

		assert_eq!(same_rate_output, [0.0, 1.0, 2.0, 0.0, 0.0]);
		assert!(same_rate.finished);

		let mut upsampled = sample_node(&[0.0, 1.0, 2.0], 2, SamplePlaybackMode::Once);
		let mut upsampled_output = [0.0; 6];
		render_sample_node(&mut upsampled, 4, &mut upsampled_output);

		assert_eq!(upsampled_output, [0.0, 0.5, 1.0, 1.5, 2.0, 2.0]);
		assert!(upsampled.finished);
	}

	#[test]
	fn downsampling_advances_over_intermediate_source_frames() {
		let mut player = sample_node(&[0.0, 1.0, 2.0, 3.0, 4.0], 4, SamplePlaybackMode::Once);
		let mut output = [0.0; 3];

		render_sample_node(&mut player, 2, &mut output);

		assert_eq!(output, [0.0, 2.0, 4.0]);
		assert!(player.finished);
	}

	#[test]
	fn rational_resampling_is_stable_across_period_boundaries() {
		let expected = [0.0, 6.666_666_5, 13.333_333, 20.0, 6.666_666_5, 3.333_333_3, 10.0, 16.666_666];
		let mut split = sample_node(&[0.0, 10.0, 20.0], 2, SamplePlaybackMode::Loop);
		let mut first = [0.0; 3];
		let mut second = [0.0; 5];
		render_sample_node(&mut split, 3, &mut first);
		render_sample_node(&mut split, 3, &mut second);

		let mut contiguous = sample_node(&[0.0, 10.0, 20.0], 2, SamplePlaybackMode::Loop);
		let mut whole = [0.0; 8];
		render_sample_node(&mut contiguous, 3, &mut whole);

		assert_samples_close(&first, &expected[..3]);
		assert_samples_close(&second, &expected[3..]);
		assert_samples_close(&whole, &expected);

		assert_eq!(split.playhead.source_frame, contiguous.playhead.source_frame);
		assert_eq!(split.playhead.rate_phase, contiguous.playhead.rate_phase);
	}

	#[test]
	fn rational_phase_has_no_long_term_44100_to_48000_drift() {
		let samples = vec![0.0; 50_000];
		let mut player = sample_node(&samples, 44_100, SamplePlaybackMode::Once);
		let mut output = vec![0.0; 48_000];

		render_sample_node(&mut player, 48_000, &mut output);

		assert_eq!(player.playhead.source_frame, 44_100);
		assert_eq!(player.playhead.rate_phase, 0);
		assert!(!player.finished);
	}

	#[test]
	fn varispeed_changes_playback_duration_and_sample_pitch_together() {
		let mut faster = graph_player(
			&[0.0, 1.0, 2.0, 3.0, 4.0],
			4,
			SamplePlaybackMode::Once,
			PlaybackRate {
				numerator: 2,
				denominator: 1,
			},
			[],
		);
		let mut faster_output = [0.0; 5];
		render_graph(&mut faster, 4, &mut faster_output);

		assert_eq!(faster_output, [0.0, 2.0, 4.0, 0.0, 0.0]);
		assert!(faster.finished());

		let mut slower = graph_player(
			&[0.0, 1.0, 2.0],
			4,
			SamplePlaybackMode::Once,
			PlaybackRate {
				numerator: 1,
				denominator: 2,
			},
			[],
		);
		let mut slower_output = [0.0; 6];
		render_graph(&mut slower, 4, &mut slower_output);

		assert_eq!(slower_output, [0.0, 0.5, 1.0, 1.5, 2.0, 2.0]);
		assert!(slower.finished());
	}

	#[test]
	fn muted_graph_advances_timing_without_touching_the_mix_buffer() {
		let mut player = muted_graph_player(
			&[1.0, 2.0, 3.0],
			4,
			SamplePlaybackMode::Once,
			PlaybackRate {
				numerator: 1,
				denominator: 2,
			},
			2,
		);
		let mut buffer = [0.25; 8];

		render_graph(&mut player, 4, &mut buffer);

		assert_eq!(buffer, [0.25; 8]);
		assert!(player.sample.finished);
		assert_eq!(player.drain_remaining, Some(0));
		assert!(player.finished());
	}

	#[test]
	fn muted_one_shot_bulk_advance_matches_sample_by_sample_timing() {
		let rate = PlaybackRate {
			numerator: 3,
			denominator: 2,
		};
		let mut expected = SampleNode::new(
			AudioSampleLease::for_test(5, vec![0.0; 7].into_boxed_slice()),
			SamplePlaybackMode::Once,
			rate,
		);
		let mut actual = SampleNode::new(
			AudioSampleLease::for_test(5, vec![0.0; 7].into_boxed_slice()),
			SamplePlaybackMode::Once,
			rate,
		);

		let expected_count = (0..16).take_while(|_| expected.next(8).is_some()).count();
		let actual_count = actual.advance_muted(8, 16);

		assert_eq!(actual_count, expected_count);
		assert_eq!(actual.playhead.source_frame, expected.playhead.source_frame);
		assert_eq!(actual.playhead.rate_phase, expected.playhead.rate_phase);
		assert_eq!(actual.finished, expected.finished);
	}

	#[test]
	fn unheard_loops_keep_their_place_in_the_loop() {
		let rate = PlaybackRate {
			numerator: 3,
			denominator: 2,
		};
		let mut expected = SampleNode::new(
			AudioSampleLease::for_test(5, vec![0.0; 7].into_boxed_slice()),
			SamplePlaybackMode::Loop,
			rate,
		);
		let mut actual = SampleNode::new(
			AudioSampleLease::for_test(5, vec![0.0; 7].into_boxed_slice()),
			SamplePlaybackMode::Loop,
			rate,
		);

		for _ in 0..37 {
			expected.next(8);
		}

		assert_eq!(actual.advance_muted(8, 37), 37);
		assert_eq!(
			(actual.playhead.source_frame, actual.playhead.rate_phase),
			(expected.playhead.source_frame, expected.playhead.rate_phase)
		);
	}

	#[test]
	fn block_processing_stops_at_the_end_of_a_one_shot_source() {
		let mut graph = graph_player(
			&[1.0, 2.0],
			48_000,
			SamplePlaybackMode::Once,
			PlaybackRate::UNITY,
			[AudioProcessor::Gain(0.5)],
		);
		let mut output = [1.0; 4];

		render_graph(&mut graph, 48_000, &mut output);

		assert_eq!(output, [1.5, 2.0, 1.0, 1.0]);
		assert!(graph.finished());
	}

	#[test]
	fn block_processing_preserves_a_stateful_processor_tail() {
		let mut graph = graph_player(
			&[1.0, 2.0],
			48_000,
			SamplePlaybackMode::Once,
			PlaybackRate::UNITY,
			[AudioProcessor::PitchShift(2.0)],
		);
		let drain_latency = graph.drain_latency;
		let mut first = [0.0; 4];
		render_graph(&mut graph, 48_000, &mut first);

		assert_eq!(graph.drain_remaining, Some(drain_latency - 2));
		assert!(!graph.finished());

		let mut tail = vec![0.0; drain_latency - 2];
		render_graph(&mut graph, 48_000, &mut tail);

		assert_eq!(graph.drain_remaining, Some(0));
		assert!(graph.finished());
	}

	/// A stereo sample whose left channel is `left` and right channel is `right` in every frame.
	fn stereo(frames: usize, left: f32, right: f32) -> Vec<f32> {
		(0..frames).flat_map(|_| [left, right]).collect()
	}

	#[test]
	fn stereo_playbacks_keep_their_sides_through_either_mixing_path() {
		let mut direct = one_shot(ChannelLayout::Stereo, Placement::NonDiegetic, 2, &stereo(1, 1.0, 0.5), []);
		assert_samples_close(render_frames::<2>(&mut direct, 1).as_flattened(), &[1.0, 0.5]);

		// Processed stereo goes through the planar block.
		let mut processed = one_shot(
			ChannelLayout::FivePointOne,
			Placement::NonDiegetic,
			2,
			&stereo(1, 1.0, 0.5),
			[AudioProcessor::Gain(0.5), AudioProcessor::PitchShift(1.0)],
		);
		let frames = render_frames::<6>(&mut processed, 1);
		assert_eq!(frames[0][2..], [0.0; 4]);
	}

	#[test]
	fn positioned_stereo_plays_as_one_point() {
		let mut player = one_shot(ChannelLayout::Stereo, point([0.0, 0.0, 2.0]), 2, &stereo(1, 1.0, 0.0), []);
		let gain = 0.5 * 0.5 * std::f32::consts::FRAC_1_SQRT_2;

		assert_samples_close(render_frames::<2>(&mut player, 1).as_flattened(), &[gain, gain]);

		// Processed stereo averages its planar runs the same way.
		let placement = point([0.0, 0.0, 2.0]);
		let mut processed = one_shot(
			ChannelLayout::Stereo,
			placement,
			2,
			&stereo(1, 1.0, 0.0),
			[AudioProcessor::Gain(1.0)],
		);

		assert_samples_close(render_frames::<2>(&mut processed, 1).as_flattened(), &[gain, gain]);
	}

	#[test]
	fn a_turned_stereo_volume_plays_each_channel_on_the_other_side() {
		let turned = Placement::Around {
			gain: 1.0,
			left: [1.0, 0.0],
		};
		let mut player = one_shot(ChannelLayout::Stereo, turned, 2, &stereo(1, 1.0, 0.25), []);

		assert_samples_close(render_frames::<2>(&mut player, 1).as_flattened(), &[0.25, 1.0]);
	}

	#[test]
	fn volume_changes_ramp_across_one_period() {
		let mut player = graph_player(&[1.0; 8], 48_000, SamplePlaybackMode::Loop, PlaybackRate::UNITY, []);
		player
			.gains
			.retarget(spatial::pan(ChannelLayout::Mono, Placement::NonDiegetic, 1).scaled(0.0));

		assert_samples_close(render_frames::<1>(&mut player, 4).as_flattened(), &[1.0, 0.75, 0.5, 0.25]);
		assert_samples_close(render_frames::<1>(&mut player, 4).as_flattened(), &[0.0; 4]);
	}

	#[test]
	fn a_silent_positioned_playback_keeps_its_timeline_without_mixing() {
		let mut player = one_shot(ChannelLayout::Stereo, Placement::Silent, 1, &[1.0; 6], []);

		assert_eq!(render_frames::<2>(&mut player, 4), [[0.0; 2]; 4]);
		assert_eq!(player.sample.playhead.source_frame, 4);

		player
			.gains
			.retarget(spatial::pan(ChannelLayout::Stereo, point([0.0, 0.0, 1.0]), 1));
		let heard = render_frames::<2>(&mut player, 2);

		assert!(heard[1][0] > 0.0);
		assert!(player.finished());
	}

	#[test]
	fn crossing_into_another_speaker_pair_fades_one_pair_out_and_the_other_in() {
		let mut gains = Gains::new(spatial::pan(ChannelLayout::FivePointOne, point([0.0, 0.0, 1.0]), 1));
		gains.retarget(spatial::pan(ChannelLayout::FivePointOne, point([0.0, 0.0, -1.0]), 1));

		let period = gains.period(4);

		assert!(period.ramp);
		assert_eq!(period.taps.as_slice().len(), 4);
		assert!(!gains.period(4).ramp);
	}

	/// Renders `frames` frames of a mono node at its own rate and returns the ones it rendered.
	fn render_unity(node: &mut SampleNode, frames: usize) -> Vec<f32> {
		let mut rendered = Vec::new();
		node.process_unity_runs::<1>(frames, |_, run| rendered.extend(run.iter().map(|[sample]| sample)));
		rendered
	}

	/// The decoded values of the 16-bit `samples`.
	fn normalized(samples: impl IntoIterator<Item = i16>) -> Vec<f32> {
		samples.into_iter().map(|sample| f32::from(sample) / 32_768.0).collect()
	}

	#[test]
	fn a_stream_that_runs_out_holds_its_place_in_silence_until_its_frames_are_decoded() {
		let samples: Vec<i16> = (0..10).map(|frame| frame * 100).collect();
		let (mut stream, lease) = crate::audio::sample_loader::TestStream::new(&samples, 4, false);
		let mut node = SampleNode::new(lease, SamplePlaybackMode::Once, PlaybackRate::UNITY);

		assert_eq!(render_unity(&mut node, 6), normalized(samples[..4].iter().copied()));
		assert!(node.take_refill_request());

		// Nothing more is decoded, so the playback stays where it is.
		assert!(render_unity(&mut node, 6).is_empty());
		assert!(!node.finished);

		stream.refill();

		assert_eq!(render_unity(&mut node, 3), normalized(samples[4..7].iter().copied()));
	}

	#[test]
	fn a_muted_stream_resumes_where_its_timeline_is() {
		let samples: Vec<i16> = (0..10).map(|frame| frame * 100).collect();
		let (mut stream, lease) = crate::audio::sample_loader::TestStream::new(&samples, 4, true);
		let mut node = SampleNode::new(lease, SamplePlaybackMode::Loop, PlaybackRate::UNITY);

		// Two passes and seven frames of the loop go by unheard.
		assert_eq!(node.advance_muted(48_000, 27), 27);
		stream.refill();

		let expected = [7, 8, 9, 0].map(|frame| samples[frame]);
		assert_eq!(render_unity(&mut node, 4), normalized(expected));
	}

	#[test]
	fn a_resampled_stream_reads_only_decoded_frames() {
		let samples: Vec<i16> = (0..10).map(|frame| frame * 100).collect();
		let (mut stream, lease) = crate::audio::sample_loader::TestStream::new(&samples, 4, false);
		let mut node = SampleNode::new(lease, SamplePlaybackMode::Once, PlaybackRate::UNITY);
		let mut rendered = Vec::new();

		// At half the source rate, each output interpolates a frame and the next; with four decoded frames, outputs
		// stop before frame 3 needs frame 4.
		node.process_block::<1>(24_000, 10, |_, [sample]| rendered.push(sample));

		assert_eq!(rendered, normalized([0, 200]));
		stream.refill();
		node.process_block::<1>(24_000, 1, |_, [sample]| rendered.push(sample));

		assert_eq!(rendered, normalized([0, 200, 400]));
	}
}
