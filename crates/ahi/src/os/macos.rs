use std::ffi::c_void;
use std::mem::{MaybeUninit, size_of};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use objc2_audio_toolbox::{
	AURenderCallbackStruct, AudioComponent, AudioComponentDescription, AudioComponentFindNext, AudioComponentInstanceDispose,
	AudioComponentInstanceNew, AudioOutputUnitStart, AudioOutputUnitStop, AudioUnit, AudioUnitGetProperty, AudioUnitInitialize,
	AudioUnitRenderActionFlags, AudioUnitSetProperty, AudioUnitUninitialize, kAudioOutputUnitProperty_CurrentDevice,
	kAudioOutputUnitProperty_EnableIO, kAudioUnitManufacturer_Apple, kAudioUnitProperty_AudioChannelLayout,
	kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitProperty_SetRenderCallback, kAudioUnitProperty_StreamFormat,
	kAudioUnitScope_Global, kAudioUnitScope_Input, kAudioUnitScope_Output, kAudioUnitSubType_HALOutput, kAudioUnitType_Output,
};
use objc2_core_audio::{
	AudioObjectAddPropertyListener, AudioObjectGetPropertyData, AudioObjectGetPropertyDataSize, AudioObjectID,
	AudioObjectPropertyAddress, AudioObjectPropertyScope, AudioObjectPropertySelector, AudioObjectRemovePropertyListener,
	AudioObjectSetPropertyData, kAudioDevicePropertyDeviceIsAlive, kAudioDevicePropertyDeviceUID, kAudioDevicePropertyStreams,
	kAudioHardwarePropertyDefaultOutputDevice, kAudioHardwarePropertyDevices, kAudioHardwarePropertyRunLoop,
	kAudioHardwarePropertyTranslateUIDToDevice, kAudioObjectPropertyElementMain, kAudioObjectPropertyName,
	kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyScopeOutput, kAudioObjectSystemObject, kAudioObjectUnknown,
};
use objc2_core_audio_types::{
	AudioBufferList, AudioChannelBitmap, AudioChannelDescription, AudioChannelFlags, AudioChannelLayout,
	AudioStreamBasicDescription, AudioTimeStamp, kAudioChannelLayoutTag_MPEG_5_1_A, kAudioFormatLinearPCM,
	kLinearPCMFormatFlagIsFloat, kLinearPCMFormatFlagIsPacked, kLinearPCMFormatFlagIsSignedInteger,
};
use objc2_core_foundation::{CFRetained, CFString};

use crate::audio_hardware_interface::{
	AudioDeviceError, AudioPlayError, ChannelLayout, HardwareParameters, OutputDevice, Streams, WritePlayFunction,
};

const DEFAULT_PERIOD_SIZE: usize = 1024;
const RING_PERIOD_COUNT: usize = 4;
/// Render quanta kept queued beyond the one the next callback will consume.
/// Lower values reduce output latency; raise this if underruns appear under load.
const QUEUE_MARGIN_QUANTA: usize = 1;
const IO_ENABLED: u32 = 1;
const IO_DISABLED: u32 = 0;
const SYSTEM_OBJECT: AudioObjectID = kAudioObjectSystemObject as AudioObjectID;

/// System properties whose changes can move playback: the default output device, and the device list (a device
/// appearing or disappearing).
const ROUTE_SELECTORS: [AudioObjectPropertySelector; 2] =
	[kAudioHardwarePropertyDefaultOutputDevice, kAudioHardwarePropertyDevices];

pub struct Device {
	audio_unit: AudioUnit,
	parameters: HardwareParameters,
	layout: ChannelLayout,
	period_size: usize,
	bytes_per_frame: usize,
	/// The Core Audio PCM flags of the stream format, kept to configure the unit again after a device switch.
	format_flags: u32,
	/// Whether the audio unit is running; it starts once a period holds frames.
	started: bool,
	/// The device playback is routed to, or `kAudioObjectUnknown` after a switch failed.
	current_device: AudioObjectID,
	/// The device the application pinned playback to. `None` follows the system default output.
	pinned_device: Option<AudioObjectID>,
	callback_state: Box<CallbackState>,
}

impl crate::audio_hardware_interface::AudioHardwareInterface for Device {
	fn new(params: HardwareParameters) -> Result<Self, String>
	where
		Self: Sized,
	{
		let (bytes_per_sample, format_flags) = match params.bit_depth {
			16 => (2usize, kLinearPCMFormatFlagIsSignedInteger | kLinearPCMFormatFlagIsPacked),
			32 => (4usize, kLinearPCMFormatFlagIsFloat | kLinearPCMFormatFlagIsPacked),
			_ => {
				return Err("Unsupported bit depth. The most likely cause is that this backend only supports 16-bit PCM and 32-bit float output.".into());
			}
		};

		let device = default_output_device()?;
		let audio_unit = create_audio_unit_instance(find_output_component()?)?;
		match open_audio_unit(audio_unit, device, params, bytes_per_sample, format_flags) {
			Ok((layout, callback_state, bytes_per_frame)) => Ok(Device {
				audio_unit,
				parameters: params,
				layout,
				period_size: DEFAULT_PERIOD_SIZE,
				bytes_per_frame,
				format_flags,
				started: false,
				current_device: device,
				pinned_device: None,
				callback_state,
			}),
			Err(error) => {
				dispose_audio_unit(audio_unit);
				Err(error)
			}
		}
	}

	fn get_period_size(&self) -> usize {
		self.period_size
	}

	fn get_sample_rate(&self) -> u32 {
		// The stream format is validated to match the request exactly, so the device runs at the requested rate.
		self.parameters.sample_rate
	}

	fn get_layout(&self) -> ChannelLayout {
		self.layout
	}

	fn get_underrun_count(&self) -> usize {
		self.callback_state.underrun_count.load(Ordering::Acquire)
	}

	fn wait_for_playback_space(&self) {
		// Only the render callback frees space, so waiting on a stopped unit would never return.
		if !self.started {
			return;
		}
		// Wake once the queue has drained below the target by at least one frame. A route change also wakes it: a
		// removed device stops draining the ring, and only the next play() moves playback.
		let required_bytes = self.callback_state.ring.capacity - self.target_queue_bytes() + self.bytes_per_frame;
		let callback_state = &self.callback_state;
		callback_state
			.ring
			.wait_for_available_write(required_bytes, &callback_state.route_changed);
	}

	fn play(&mut self, wpf: impl WritePlayFunction) -> Result<usize, AudioPlayError> {
		// Device changes apply here, on the producer thread, so the render callback never sees a half-configured unit.
		if self.callback_state.route_changed.swap(false, Ordering::SeqCst) {
			self.apply_route().map_err(|_| AudioPlayError::DeviceSwitchFailed)?;
		}

		let bytes_per_frame = self.bytes_per_frame;
		let ring = &self.callback_state.ring;
		let queued_bytes = ring.capacity - ring.available_write();
		let max_bytes = (self.period_size * bytes_per_frame).min(self.target_queue_bytes().saturating_sub(queued_bytes));
		let params = self.parameters;
		let layout = self.layout;

		let bytes_written = ring.with_write_chunk(max_bytes, |chunk| {
			let available_frames = chunk.len() / bytes_per_frame;
			if available_frames == 0 {
				return 0;
			}

			let samples = available_frames * layout.channel_count();
			match params.bit_depth {
				16 => wpf(Streams::interleaved(samples_of::<i16>(chunk, samples), layout)),
				32 => wpf(Streams::interleaved(samples_of::<f32>(chunk, samples), layout)),
				_ => return 0,
			}
			available_frames * bytes_per_frame
		});

		let frames = bytes_written / self.bytes_per_frame;

		// Start whenever audio is queued, not only when this call wrote some: after a device switch the queue can
		// already be at its target, and a stopped unit would never drain it.
		let ring = &self.callback_state.ring;
		let has_queued_audio = ring.available_write() < ring.capacity;
		if !self.started && has_queued_audio && self.current_device != kAudioObjectUnknown {
			// SAFETY: The audio unit is initialized and owned by this device until `drop`.
			let start_status = unsafe { AudioOutputUnitStart(self.audio_unit) };
			if start_status != 0 {
				return Err(AudioPlayError::StartFailed {
					platform_status: start_status,
				});
			}
			self.started = true;
		}

		Ok(frames)
	}

	fn output_devices() -> Result<Vec<OutputDevice>, AudioDeviceError> {
		let device_ids = device_list().map_err(|_| AudioDeviceError::QueryFailed)?;
		let mut devices = Vec::with_capacity(device_ids.len());

		for device_id in device_ids {
			if !has_output_streams(device_id) {
				continue;
			}

			// A device can disappear between listing and reading its strings; it is skipped rather than failing the
			// whole listing.
			let (Some(id), Some(name)) = (
				string_property(device_id, kAudioDevicePropertyDeviceUID),
				string_property(device_id, kAudioObjectPropertyName),
			) else {
				continue;
			};

			devices.push(OutputDevice { id, name });
		}

		Ok(devices)
	}

	fn set_output_device(&mut self, device: Option<&str>) -> Result<(), AudioDeviceError> {
		let pinned_device = match device {
			None => None,
			Some(uid) => {
				let device_id = device_for_uid(uid);
				if device_id == kAudioObjectUnknown || !has_output_streams(device_id) {
					return Err(AudioDeviceError::NotFound);
				}
				Some(device_id)
			}
		};

		self.pinned_device = pinned_device;
		self.apply_route().map_err(|_| AudioDeviceError::SwitchFailed)
	}
}

impl Device {
	/// Moves playback to the device the current selection resolves to.
	fn apply_route(&mut self) -> Result<(), String> {
		let default_device = default_output_device()?;
		let pinned_alive = self.pinned_device.is_some_and(device_is_alive);
		let (target, keep_pin) = resolve_route(self.pinned_device, pinned_alive, default_device);

		if !keep_pin {
			self.pinned_device = None;
		}

		if target == self.current_device {
			return Ok(());
		}

		self.rebind(target)
	}

	/// Points the audio unit at `device` in the format it opened with. Playback resumes on the next play() call,
	/// which starts the unit whenever audio is queued.
	fn rebind(&mut self, device: AudioObjectID) -> Result<(), String> {
		if self.started {
			// SAFETY: The audio unit is initialized, owned by this device, and running.
			let _ = unsafe { AudioOutputUnitStop(self.audio_unit) };
			self.started = false;
		}
		// SAFETY: The unit is live and stopped; it must be uninitialized before its device changes.
		let _ = unsafe { AudioUnitUninitialize(self.audio_unit) };

		// Unknown until the new device is configured, so a failure never starts a half-configured unit.
		self.current_device = kAudioObjectUnknown;

		set_current_device(self.audio_unit, device)?;
		let callback_state_ptr = (&*self.callback_state as *const CallbackState).cast_mut().cast::<c_void>();
		configure_audio_unit(
			self.audio_unit,
			self.parameters,
			self.layout,
			self.period_size,
			self.bytes_per_frame,
			self.format_flags,
			callback_state_ptr,
		)?;

		self.current_device = device;
		Ok(())
	}

	// Returns the queued byte count to refill up to: the callback's quantum plus the margin.
	// The ring capacity is only a ceiling; anything queued beyond this target is latency
	// added to every new sound.
	fn target_queue_bytes(&self) -> usize {
		let quantum_frames = match self.callback_state.max_quantum_frames.load(Ordering::Relaxed) {
			0 => self.period_size,
			frames => frames,
		};
		(quantum_frames * (1 + QUEUE_MARGIN_QUANTA) * self.bytes_per_frame).min(self.callback_state.ring.capacity)
	}
}

/// Views the first `count` samples of a ring chunk as samples of `S`.
///
/// The ring hands out whole frames aligned for Core Audio samples, so the check holds for both sample types; it runs
/// once per period.
fn samples_of<S: Copy>(chunk: &mut [u8], count: usize) -> &mut [S] {
	assert!(count * size_of::<S>() <= chunk.len() && chunk.as_ptr().cast::<S>().is_aligned());
	// SAFETY: The assertion keeps the samples within the chunk and aligned, and every bit pattern is a valid sample.
	unsafe { std::slice::from_raw_parts_mut(chunk.as_mut_ptr().cast::<S>(), count) }
}

/// Picks the device playback should use: the pinned device while it is connected, otherwise the system default.
///
/// Returns the target device and whether the pin is kept.
fn resolve_route(
	pinned_device: Option<AudioObjectID>,
	pinned_alive: bool,
	default_device: AudioObjectID,
) -> (AudioObjectID, bool) {
	match pinned_device {
		Some(device) if pinned_alive => (device, true),
		_ => (default_device, false),
	}
}

/// Configures a new audio unit for `params` on `device` and returns the layout it plays, its callback state, and its
/// frame size.
///
/// The layout is the requested one, or the one the device's own channel count chooses, read from the unit's hardware
/// side before the client format is set. The layout stays the same when playback later moves to another device.
fn open_audio_unit(
	audio_unit: AudioUnit,
	device: AudioObjectID,
	params: HardwareParameters,
	bytes_per_sample: usize,
	format_flags: u32,
) -> Result<(ChannelLayout, Box<CallbackState>, usize), String> {
	configure_output_io(audio_unit)?;
	set_current_device(audio_unit, device)?;
	let layout = match params.layout {
		Some(layout) => layout,
		None => {
			let device_format = get_audio_unit_stream_format(audio_unit, kAudioUnitScope_Output, 0)?;
			ChannelLayout::for_device_channels(device_format.mChannelsPerFrame)
		}
	};

	let period_size = DEFAULT_PERIOD_SIZE;
	let bytes_per_frame = bytes_per_sample * layout.channel_count();
	let bytes_per_period = period_size.checked_mul(bytes_per_frame).ok_or_else(|| {
		"Failed to calculate period buffer size. The most likely cause is integer overflow when deriving bytes per period."
			.to_string()
	})?;
	let ring_capacity = bytes_per_period.checked_mul(RING_PERIOD_COUNT).ok_or_else(|| {
		"Failed to calculate ring buffer size. The most likely cause is integer overflow when deriving total ring capacity."
			.to_string()
	})?;

	let callback_state = Box::new(CallbackState {
		ring: SpscByteRing::new(ring_capacity)?,
		underrun_count: AtomicUsize::new(0),
		max_quantum_frames: AtomicUsize::new(0),
		route_changed: AtomicBool::new(false),
	});
	// The box keeps the state at one heap address for as long as the device owns it, so the callback may hold it.
	let callback_state_ptr = (&*callback_state as *const CallbackState).cast_mut().cast::<c_void>();

	configure_audio_unit(
		audio_unit,
		params,
		layout,
		period_size,
		bytes_per_frame,
		format_flags,
		callback_state_ptr,
	)?;
	register_route_listeners(callback_state_ptr)?;
	Ok((layout, callback_state, bytes_per_frame))
}

// Creates and validates the Core Audio instance returned for a component.
fn create_audio_unit_instance(component: AudioComponent) -> Result<AudioUnit, String> {
	let mut audio_unit: AudioUnit = std::ptr::null_mut();
	// SAFETY: `audio_unit` is a live out-parameter for the duration of the call, and `component` came from Core Audio.
	let status = unsafe { AudioComponentInstanceNew(component, NonNull::from(&mut audio_unit)) };
	if status == 0 && !audio_unit.is_null() {
		return Ok(audio_unit);
	}

	Err(os_status_error(
		"Failed to create audio unit instance",
		status,
		"The most likely cause is that the selected output component could not be instantiated by Core Audio.",
	))
}

// Applies every property required before the output unit can start rendering.
fn configure_audio_unit(
	audio_unit: AudioUnit,
	params: HardwareParameters,
	layout: ChannelLayout,
	period_size: usize,
	bytes_per_frame: usize,
	format_flags: u32,
	callback_state_ptr: *mut c_void,
) -> Result<(), String> {
	configure_stream_format(audio_unit, params, layout, bytes_per_frame, format_flags)?;
	configure_channel_layout(audio_unit, layout)?;
	configure_maximum_frames(audio_unit, period_size)?;
	configure_render_callback(audio_unit, callback_state_ptr)?;

	// SAFETY: All required stream, buffer, and callback properties have been set on this live audio unit.
	let status = unsafe { AudioUnitInitialize(audio_unit) };
	if status == 0 {
		Ok(())
	} else {
		Err(os_status_error(
			"Failed to initialize audio unit",
			status,
			"The most likely cause is an unsupported or incomplete audio unit configuration.",
		))
	}
}

// Configures output-only IO on the HAL unit, which exposes separate input and output buses.
fn configure_output_io(audio_unit: AudioUnit) -> Result<(), String> {
	set_audio_unit_property(
		audio_unit,
		kAudioOutputUnitProperty_EnableIO,
		kAudioUnitScope_Output,
		0,
		&IO_ENABLED,
		"Failed to enable output IO on audio unit",
		"The most likely cause is that the selected output unit rejected the requested IO bus configuration.",
	)?;
	set_audio_unit_property(
		audio_unit,
		kAudioOutputUnitProperty_EnableIO,
		kAudioUnitScope_Input,
		1,
		&IO_DISABLED,
		"Failed to disable input IO on audio unit",
		"The most likely cause is that the selected output unit rejected the requested input bus configuration.",
	)
}

// Binds the uninitialized unit to `device`.
fn set_current_device(audio_unit: AudioUnit, device: AudioObjectID) -> Result<(), String> {
	set_audio_unit_property(
		audio_unit,
		kAudioOutputUnitProperty_CurrentDevice,
		kAudioUnitScope_Global,
		0,
		&device,
		"Failed to select audio output device",
		"The most likely cause is that the device was disconnected or cannot play audio.",
	)
}

// Sets the requested PCM format and verifies that Core Audio did not coerce it.
fn configure_stream_format(
	audio_unit: AudioUnit,
	params: HardwareParameters,
	layout: ChannelLayout,
	bytes_per_frame: usize,
	format_flags: u32,
) -> Result<(), String> {
	let requested = AudioStreamBasicDescription {
		mSampleRate: params.sample_rate as f64,
		mFormatID: kAudioFormatLinearPCM,
		mFormatFlags: format_flags,
		mBytesPerPacket: bytes_per_frame as u32,
		mFramesPerPacket: 1,
		mBytesPerFrame: bytes_per_frame as u32,
		mChannelsPerFrame: layout.channel_count() as u32,
		mBitsPerChannel: params.bit_depth,
		mReserved: 0,
	};
	set_audio_unit_property(
		audio_unit,
		kAudioUnitProperty_StreamFormat,
		kAudioUnitScope_Input,
		0,
		&requested,
		"Failed to set output stream format",
		"The most likely cause is that the selected output unit does not support the requested sample format, rate, or channel count.",
	)?;
	let actual = get_audio_unit_stream_format(audio_unit, kAudioUnitScope_Input, 0)?;
	validate_stream_format(&requested, &actual)
}

/// Tells Core Audio which speaker each channel of a 5.1 stream feeds, so it routes or downmixes them for the device.
///
/// Mono and stereo streams need no layout: Core Audio maps their channels to the device's first speakers.
fn configure_channel_layout(audio_unit: AudioUnit, layout: ChannelLayout) -> Result<(), String> {
	if layout != ChannelLayout::FivePointOne {
		return Ok(());
	}
	// MPEG 5.1 A is L R C LFE Ls Rs, the WAVE order every stream frame uses.
	let channel_layout = AudioChannelLayout {
		mChannelLayoutTag: kAudioChannelLayoutTag_MPEG_5_1_A,
		mChannelBitmap: AudioChannelBitmap(0),
		mNumberChannelDescriptions: 0,
		mChannelDescriptions: [AudioChannelDescription {
			mChannelLabel: 0,
			mChannelFlags: AudioChannelFlags(0),
			mCoordinates: [0.0; 3],
		}],
	};
	set_audio_unit_property(
		audio_unit,
		kAudioUnitProperty_AudioChannelLayout,
		kAudioUnitScope_Input,
		0,
		&channel_layout,
		"Failed to set the 5.1 channel layout",
		"The most likely cause is that the selected output unit can't map a 5.1 stream to the device's speakers.",
	)
}

// Limits callback slices to the period size reserved by the ring buffer.
fn configure_maximum_frames(audio_unit: AudioUnit, period_size: usize) -> Result<(), String> {
	set_audio_unit_property(
		audio_unit,
		kAudioUnitProperty_MaximumFramesPerSlice,
		kAudioUnitScope_Output,
		0,
		&(period_size as u32),
		"Failed to set maximum frames per slice",
		"The most likely cause is that the selected output unit rejected the requested slice size.",
	)
}

// Registers the allocation-free callback and its stable heap-owned state pointer.
fn configure_render_callback(audio_unit: AudioUnit, callback_state_ptr: *mut c_void) -> Result<(), String> {
	let callback = AURenderCallbackStruct {
		inputProc: Some(output_render_callback),
		inputProcRefCon: callback_state_ptr,
	};
	set_audio_unit_property(
		audio_unit,
		kAudioUnitProperty_SetRenderCallback,
		kAudioUnitScope_Input,
		0,
		&callback,
		"Failed to register audio render callback",
		"The most likely cause is that the selected output unit does not support callback-based rendering with the current configuration.",
	)
}

// Releases a live audio unit after configuration failure or device shutdown.
fn dispose_audio_unit(audio_unit: AudioUnit) {
	// SAFETY: The instance is live and no callback can run after the owning device stops using it.
	let _ = unsafe { AudioUnitUninitialize(audio_unit) };
	// SAFETY: The instance is live, uninitialized, and this is its final owner-side operation.
	let _ = unsafe { AudioComponentInstanceDispose(audio_unit) };
}

impl Drop for Device {
	fn drop(&mut self) {
		if self.audio_unit.is_null() {
			return;
		}

		// Listeners go first: they point at the callback state, which is freed with the device.
		remove_route_listeners((&*self.callback_state as *const CallbackState).cast_mut().cast::<c_void>());

		if self.started {
			// SAFETY: The audio unit is initialized, owned by this device, and was marked as started.
			unsafe {
				let _ = AudioOutputUnitStop(self.audio_unit);
			}
		}

		dispose_audio_unit(self.audio_unit);
	}
}

unsafe extern "C-unwind" fn output_render_callback(
	ref_con: NonNull<c_void>,
	io_action_flags: NonNull<AudioUnitRenderActionFlags>,
	_in_time_stamp: NonNull<AudioTimeStamp>,
	_in_bus_number: u32,
	in_number_frames: u32,
	io_data: *mut AudioBufferList,
) -> i32 {
	if io_data.is_null() {
		return 0;
	}

	// SAFETY: Core Audio returns the stable callback state pointer registered during device configuration.
	let callback_state = unsafe { &*(ref_con.as_ptr() as *const CallbackState) };
	// SAFETY: Core Audio supplies a non-null buffer list that remains exclusively borrowed for this callback.
	let buffer_list = unsafe { &mut *io_data };

	if in_number_frames as usize > callback_state.max_quantum_frames.load(Ordering::Relaxed) {
		// This callback is the only writer, so a plain store keeps the maximum.
		callback_state
			.max_quantum_frames
			.store(in_number_frames as usize, Ordering::Relaxed);
	}

	let mut pulled_any_audio = false;
	let mut had_underrun = false;
	let buffers = buffer_list.mBuffers.as_mut_ptr();

	for index in 0..buffer_list.mNumberBuffers as usize {
		// SAFETY: `index` is bounded by the buffer count published in this `AudioBufferList`.
		let buffer_ptr = unsafe { buffers.add(index) };
		// SAFETY: Each buffer entry is visited once and remains exclusively borrowed during this iteration.
		let buffer = unsafe { &mut *buffer_ptr };
		let byte_count = buffer.mDataByteSize as usize;

		if byte_count == 0 || buffer.mData.is_null() {
			continue;
		}

		// SAFETY: Core Audio guarantees `mData` addresses at least `mDataByteSize` writable bytes for the callback.
		let destination = unsafe { std::slice::from_raw_parts_mut(buffer.mData as *mut u8, byte_count) };

		let pulled = callback_state.ring.pop_into_slice(destination);
		if pulled > 0 {
			pulled_any_audio = true;
		}

		if pulled < byte_count {
			had_underrun = true;
			destination[pulled..].fill(0);
		}
	}

	if had_underrun {
		callback_state.underrun_count.fetch_add(1, Ordering::Relaxed);
	}

	if !pulled_any_audio {
		// SAFETY: Core Audio supplies a live flags value that is exclusively writable during this callback.
		unsafe {
			(*io_action_flags.as_ptr()).insert(AudioUnitRenderActionFlags::UnitRenderAction_OutputIsSilence);
		}
	}

	0
}

/// Runs on a Core Audio notification thread when the default output or the device list changes. It only flags the
/// change; the producer thread applies it in play().
unsafe extern "C-unwind" fn route_listener(
	_object: AudioObjectID,
	_address_count: u32,
	_addresses: NonNull<AudioObjectPropertyAddress>,
	client_data: *mut c_void,
) -> i32 {
	// SAFETY: Core Audio returns the callback state pointer registered with the listener, which the device keeps alive
	// until it removes the listener in `drop`.
	let callback_state = unsafe { &*(client_data as *const CallbackState) };
	callback_state.route_changed.store(true, Ordering::SeqCst);
	// A producer parked on a removed device would otherwise never wake, since its ring no longer drains.
	callback_state.ring.wake_producer();
	0
}

/// Makes Core Audio deliver route notifications and starts listening for them.
fn register_route_listeners(client_data: *mut c_void) -> Result<(), String> {
	// Without a run loop the HAL delivers notifications on its own thread. The engine doesn't run the main run loop in
	// a mode Core Audio relies on, so listeners would otherwise never fire.
	let run_loop: *const c_void = std::ptr::null();
	let mut address = property_address(kAudioHardwarePropertyRunLoop, kAudioObjectPropertyScopeGlobal);
	// SAFETY: The address and the run loop value outlive the call, and the size matches the pointer-sized property.
	let status = unsafe {
		AudioObjectSetPropertyData(
			SYSTEM_OBJECT,
			NonNull::from(&mut address),
			0,
			std::ptr::null(),
			size_of::<*const c_void>() as u32,
			NonNull::from(&run_loop).cast(),
		)
	};
	if status != 0 {
		return Err(os_status_error(
			"Failed to configure the Core Audio notification thread",
			status,
			"The most likely cause is that the Core Audio system service is unavailable.",
		));
	}

	for selector in ROUTE_SELECTORS {
		let mut address = property_address(selector, kAudioObjectPropertyScopeGlobal);
		// SAFETY: The address outlives the call, and `client_data` stays valid until the device removes the listener.
		let status = unsafe {
			AudioObjectAddPropertyListener(SYSTEM_OBJECT, NonNull::from(&mut address), Some(route_listener), client_data)
		};
		if status != 0 {
			remove_route_listeners(client_data);
			return Err(os_status_error(
				"Failed to listen for audio output device changes",
				status,
				"The most likely cause is that the Core Audio system service is unavailable.",
			));
		}
	}

	Ok(())
}

/// Stops route notifications for `client_data`. Removing a listener that was never added is harmless.
fn remove_route_listeners(client_data: *mut c_void) {
	for selector in ROUTE_SELECTORS {
		let mut address = property_address(selector, kAudioObjectPropertyScopeGlobal);
		// SAFETY: The address outlives the call; Core Audio only compares the listener and client data it is given.
		let _ = unsafe {
			AudioObjectRemovePropertyListener(SYSTEM_OBJECT, NonNull::from(&mut address), Some(route_listener), client_data)
		};
	}
}

fn property_address(selector: AudioObjectPropertySelector, scope: AudioObjectPropertyScope) -> AudioObjectPropertyAddress {
	AudioObjectPropertyAddress {
		mSelector: selector,
		mScope: scope,
		mElement: kAudioObjectPropertyElementMain,
	}
}

/// Reads a fixed-size Core Audio object property. Returns the OSStatus on failure.
fn get_property<T: Copy>(
	object: AudioObjectID,
	selector: AudioObjectPropertySelector,
	scope: AudioObjectPropertyScope,
) -> Result<T, i32> {
	let mut address = property_address(selector, scope);
	let mut value = MaybeUninit::<T>::uninit();
	let mut data_size = size_of::<T>() as u32;

	// SAFETY: Every out-parameter is live for the call, and `data_size` tells Core Audio how much `value` can hold.
	let status = unsafe {
		AudioObjectGetPropertyData(
			object,
			NonNull::from(&mut address),
			0,
			std::ptr::null(),
			NonNull::from(&mut data_size),
			NonNull::from(&mut value).cast(),
		)
	};

	if status != 0 {
		return Err(status);
	}

	// A short read would leave part of the value uninitialized.
	if data_size as usize != size_of::<T>() {
		return Err(-1);
	}

	// SAFETY: Core Audio wrote all `size_of::<T>()` bytes, as the size check confirms.
	Ok(unsafe { value.assume_init() })
}

fn default_output_device() -> Result<AudioObjectID, String> {
	get_property(
		SYSTEM_OBJECT,
		kAudioHardwarePropertyDefaultOutputDevice,
		kAudioObjectPropertyScopeGlobal,
	)
	.map_err(|status| {
		os_status_error(
			"Failed to read the default audio output device",
			status,
			"The most likely cause is that the Core Audio system service is unavailable.",
		)
	})
}

fn device_is_alive(device: AudioObjectID) -> bool {
	get_property::<u32>(device, kAudioDevicePropertyDeviceIsAlive, kAudioObjectPropertyScopeGlobal)
		.is_ok_and(|alive| alive != 0)
}

fn has_output_streams(device: AudioObjectID) -> bool {
	let mut address = property_address(kAudioDevicePropertyStreams, kAudioObjectPropertyScopeOutput);
	let mut data_size = 0u32;
	// SAFETY: The address and the size out-parameter are live for the call.
	let status = unsafe {
		AudioObjectGetPropertyDataSize(
			device,
			NonNull::from(&mut address),
			0,
			std::ptr::null(),
			NonNull::from(&mut data_size),
		)
	};
	status == 0 && data_size > 0
}

/// Lists every audio device the system knows about, input-only ones included.
fn device_list() -> Result<Vec<AudioObjectID>, i32> {
	let mut address = property_address(kAudioHardwarePropertyDevices, kAudioObjectPropertyScopeGlobal);
	let mut data_size = 0u32;
	// SAFETY: The address and the size out-parameter are live for the call.
	let status = unsafe {
		AudioObjectGetPropertyDataSize(
			SYSTEM_OBJECT,
			NonNull::from(&mut address),
			0,
			std::ptr::null(),
			NonNull::from(&mut data_size),
		)
	};
	if status != 0 {
		return Err(status);
	}

	let mut devices = vec![kAudioObjectUnknown; data_size as usize / size_of::<AudioObjectID>()];
	if devices.is_empty() {
		return Ok(devices);
	}

	// SAFETY: `devices` holds `data_size` bytes, and every out-parameter is live for the call.
	let status = unsafe {
		AudioObjectGetPropertyData(
			SYSTEM_OBJECT,
			NonNull::from(&mut address),
			0,
			std::ptr::null(),
			NonNull::from(&mut data_size),
			NonNull::from(devices.as_mut_slice()).cast(),
		)
	};
	if status != 0 {
		return Err(status);
	}

	// The list can shrink between the size query and the read.
	devices.truncate(data_size as usize / size_of::<AudioObjectID>());
	Ok(devices)
}

/// Reads a CFString property, which Core Audio hands over retained, as an owned string.
fn string_property(object: AudioObjectID, selector: AudioObjectPropertySelector) -> Option<String> {
	let string = get_property::<*const CFString>(object, selector, kAudioObjectPropertyScopeGlobal).ok()?;
	let string = NonNull::new(string.cast_mut())?;
	// SAFETY: Core Audio returns CFString properties with a +1 retain count, which this wrapper releases.
	let string = unsafe { CFRetained::from_raw(string) };
	Some(string.to_string())
}

/// Finds the device with the given UID, or `kAudioObjectUnknown` when none is connected.
fn device_for_uid(uid: &str) -> AudioObjectID {
	let uid = CFString::from_str(uid);
	let uid_ptr: *const CFString = &*uid;
	let mut address = property_address(kAudioHardwarePropertyTranslateUIDToDevice, kAudioObjectPropertyScopeGlobal);
	let mut device = kAudioObjectUnknown;
	let mut data_size = size_of::<AudioObjectID>() as u32;

	// SAFETY: The qualifier is a live CFString reference, and every out-parameter is live for the call.
	let status = unsafe {
		AudioObjectGetPropertyData(
			SYSTEM_OBJECT,
			NonNull::from(&mut address),
			size_of::<*const CFString>() as u32,
			(&uid_ptr as *const *const CFString).cast(),
			NonNull::from(&mut data_size),
			NonNull::from(&mut device).cast(),
		)
	};

	if status != 0 {
		return kAudioObjectUnknown;
	}

	device
}

fn os_status_error(message: &str, status: i32, cause: &str) -> String {
	format!("{message} (OSStatus {status}). {cause}")
}

fn set_audio_unit_property<T>(
	audio_unit: AudioUnit,
	property: u32,
	scope: u32,
	element: u32,
	value: &T,
	message: &str,
	cause: &str,
) -> Result<(), String> {
	// SAFETY: The audio unit is live, and `value` remains valid for the copied `size_of::<T>()` payload.
	let status = unsafe {
		AudioUnitSetProperty(
			audio_unit,
			property,
			scope,
			element,
			(value as *const T).cast(),
			size_of::<T>() as u32,
		)
	};

	if status == 0 {
		Ok(())
	} else {
		Err(os_status_error(message, status, cause))
	}
}

fn get_audio_unit_stream_format(
	audio_unit: AudioUnit,
	scope: u32,
	element: u32,
) -> Result<AudioStreamBasicDescription, String> {
	let mut stream_format = AudioStreamBasicDescription {
		mSampleRate: 0.0,
		mFormatID: 0,
		mFormatFlags: 0,
		mBytesPerPacket: 0,
		mFramesPerPacket: 0,
		mBytesPerFrame: 0,
		mChannelsPerFrame: 0,
		mBitsPerChannel: 0,
		mReserved: 0,
	};
	let mut data_size = size_of::<AudioStreamBasicDescription>() as u32;

	// SAFETY: Both out-parameters remain live and writable for the duration of the Core Audio call.
	let status = unsafe {
		AudioUnitGetProperty(
			audio_unit,
			kAudioUnitProperty_StreamFormat,
			scope,
			element,
			NonNull::from(&mut stream_format).cast(),
			NonNull::from(&mut data_size),
		)
	};

	if status != 0 {
		return Err(os_status_error(
			"Failed to read output stream format",
			status,
			"The most likely cause is that the selected output unit does not expose the stream format on the requested scope and element.",
		));
	}

	if data_size as usize != size_of::<AudioStreamBasicDescription>() {
		return Err("Invalid output stream format payload size. The most likely cause is that the audio unit returned an unexpected stream format structure size.".into());
	}

	Ok(stream_format)
}

fn validate_stream_format(requested: &AudioStreamBasicDescription, actual: &AudioStreamBasicDescription) -> Result<(), String> {
	let sample_rate_matches = (requested.mSampleRate - actual.mSampleRate).abs() <= f64::EPSILON;
	let matches = sample_rate_matches
		&& requested.mFormatID == actual.mFormatID
		&& requested.mFormatFlags == actual.mFormatFlags
		&& requested.mBytesPerPacket == actual.mBytesPerPacket
		&& requested.mFramesPerPacket == actual.mFramesPerPacket
		&& requested.mBytesPerFrame == actual.mBytesPerFrame
		&& requested.mChannelsPerFrame == actual.mChannelsPerFrame
		&& requested.mBitsPerChannel == actual.mBitsPerChannel;

	if matches {
		Ok(())
	} else {
		Err(format!(
			"Output stream format mismatch. The most likely cause is that the selected output unit coerced the requested format to a hardware-supported format. Requested: {:?}. Actual: {:?}.",
			requested, actual
		))
	}
}

/// Finds the HAL output unit, the only Apple output unit that can be pointed at a specific device. The default output
/// unit follows the system default on its own but can't be pinned, so the device follows the default itself.
fn find_output_component() -> Result<AudioComponent, String> {
	let mut description = AudioComponentDescription {
		componentType: kAudioUnitType_Output,
		componentSubType: kAudioUnitSubType_HALOutput,
		componentManufacturer: kAudioUnitManufacturer_Apple,
		componentFlags: 0,
		componentFlagsMask: 0,
	};

	// SAFETY: The description remains live for the call, and a null first argument starts component enumeration.
	let component = unsafe { AudioComponentFindNext(std::ptr::null_mut(), NonNull::from(&mut description)) };

	if component.is_null() {
		return Err("Failed to find the Core Audio HAL output unit. The most likely cause is that the Core Audio system service is unavailable.".into());
	}

	Ok(component)
}

#[link(name = "System", kind = "dylib")]
unsafe extern "C" {
	fn dispatch_semaphore_create(value: isize) -> *mut c_void;
	fn dispatch_semaphore_wait(semaphore: *mut c_void, timeout: u64) -> isize;
	fn dispatch_semaphore_signal(semaphore: *mut c_void) -> isize;
	fn dispatch_release(object: *mut c_void);
}

const DISPATCH_TIME_FOREVER: u64 = !0;

/// The `WakeSemaphore` struct lets the render callback wake the producer without taking a lock.
/// Signals persist until consumed, so a signal sent before the wait starts is not lost.
struct WakeSemaphore(NonNull<c_void>);

// SAFETY: Dispatch semaphores are thread-safe objects and may be signaled and awaited from any thread.
unsafe impl Send for WakeSemaphore {}
// SAFETY: Dispatch semaphores are thread-safe objects and may be signaled and awaited from any thread.
unsafe impl Sync for WakeSemaphore {}

impl WakeSemaphore {
	fn new() -> Result<Self, String> {
		// SAFETY: Creating a semaphore has no preconditions; failure is reported as null.
		NonNull::new(unsafe { dispatch_semaphore_create(0) })
			.map(Self)
			.ok_or_else(|| "Failed to create wake semaphore. The most likely cause is that the system is out of memory.".into())
	}

	fn wait(&self) {
		// SAFETY: The semaphore is live until `drop`.
		unsafe { dispatch_semaphore_wait(self.0.as_ptr(), DISPATCH_TIME_FOREVER) };
	}

	fn signal(&self) {
		// SAFETY: The semaphore is live until `drop`.
		unsafe { dispatch_semaphore_signal(self.0.as_ptr()) };
	}
}

impl Drop for WakeSemaphore {
	fn drop(&mut self) {
		// SAFETY: This releases the only reference. Every signal is matched by a wait, so the count is back at its initial value.
		unsafe { dispatch_release(self.0.as_ptr()) };
	}
}

struct SpscByteRing {
	storage: Box<[u128]>,
	capacity: usize,
	read_index: AtomicUsize,
	write_index: AtomicUsize,
	/// Set by the producer before it parks; claimed by the consumer, which then owes exactly one signal.
	producer_waiting: AtomicBool,
	space_available: WakeSemaphore,
}

impl SpscByteRing {
	// Creates a fixed-size lock-free SPSC ring buffer used by play() and the Core Audio callback.
	fn new(capacity: usize) -> Result<Self, String> {
		if capacity == 0 {
			return Err(
				"Failed to create ring buffer. The most likely cause is that the computed buffer capacity was zero.".into(),
			);
		}

		Ok(Self {
			// Word storage preserves the alignment required when the producer exposes typed audio sample slices.
			storage: vec![0; capacity.div_ceil(size_of::<u128>())].into_boxed_slice(),
			capacity,
			read_index: AtomicUsize::new(0),
			write_index: AtomicUsize::new(0),
			producer_waiting: AtomicBool::new(false),
			space_available: WakeSemaphore::new()?,
		})
	}

	fn available_write(&self) -> usize {
		// Sequentially consistent so the producer's re-check in `wait_for_available_write` pairs with the consumer's store.
		let read = self.read_index.load(Ordering::SeqCst);
		let write = self.write_index.load(Ordering::Acquire);
		self.capacity - write.wrapping_sub(read)
	}

	// Exposes a contiguous writable chunk to the producer and commits written bytes.
	fn with_write_chunk(&self, max_bytes: usize, writer: impl FnOnce(&mut [u8]) -> usize) -> usize {
		let read = self.read_index.load(Ordering::Acquire);
		let write = self.write_index.load(Ordering::Relaxed);

		let available = self.capacity - write.wrapping_sub(read);
		if available == 0 || max_bytes == 0 {
			return 0;
		}

		let start = write % self.capacity;
		let contiguous = available.min(self.capacity - start).min(max_bytes);

		let storage = self.storage.as_ptr().cast::<u8>().cast_mut();
		// SAFETY: `start` is below the logical byte capacity backed by the word-aligned allocation.
		let destination_start = unsafe { storage.add(start) };
		// SAFETY: `contiguous` is bounded by both the logical capacity and the allocation's remaining bytes.
		let destination = unsafe { std::slice::from_raw_parts_mut(destination_start, contiguous) };
		let written = writer(destination).min(contiguous);

		if written == 0 {
			return 0;
		}

		self.write_index.store(write.wrapping_add(written), Ordering::Release);
		written
	}

	// Blocks until the ring has enough capacity for a write of the requested size, or until `interrupt` is set.
	fn wait_for_available_write(&self, required_bytes: usize, interrupt: &AtomicBool) {
		let required_bytes = required_bytes.max(1).min(self.capacity);
		let must_wait = || self.available_write() < required_bytes && !interrupt.load(Ordering::SeqCst);

		while must_wait() {
			// Publish the intent to park, then look again. The consumer (or whoever sets `interrupt`) stores first and
			// then checks this flag, both sequentially consistent, so one side always observes the other.
			self.producer_waiting.store(true, Ordering::SeqCst);

			// Park while there is still nothing to do. Otherwise withdraw the flag; when a waker already claimed it, a
			// signal is owed and must be absorbed to keep the count balanced.
			if must_wait() || !self.producer_waiting.swap(false, Ordering::SeqCst) {
				self.space_available.wait();
			}
		}
	}

	// Wakes the producer if it is parked in `wait_for_available_write`. Callers store what the producer re-checks first.
	fn wake_producer(&self) {
		// Only a parked producer costs a wakeup call.
		if self.producer_waiting.swap(false, Ordering::SeqCst) {
			self.space_available.signal();
		}
	}

	// Pops bytes from the ring buffer into the consumer destination slice.
	fn pop_into_slice(&self, destination: &mut [u8]) -> usize {
		let read = self.read_index.load(Ordering::Relaxed);
		let write = self.write_index.load(Ordering::Acquire);

		let available = write.wrapping_sub(read);
		let to_read = destination.len().min(available);

		if to_read == 0 {
			return 0;
		}

		let start = read % self.capacity;
		let first_len = to_read.min(self.capacity - start);

		let source = self.storage.as_ptr().cast::<u8>();
		// SAFETY: `start` is below the logical byte capacity and `first_len` stays within the allocation tail.
		let first_source = unsafe { source.add(start) };
		// SAFETY: The ring storage and caller-owned destination do not overlap, and both cover `first_len` bytes.
		unsafe { std::ptr::copy_nonoverlapping(first_source, destination.as_mut_ptr(), first_len) };

		if to_read > first_len {
			// SAFETY: The second destination starts after the initialized first segment and remains within the slice.
			let second_destination = unsafe { destination.as_mut_ptr().add(first_len) };
			// SAFETY: The wrapped source prefix and destination tail do not overlap and cover the remaining byte count.
			unsafe {
				std::ptr::copy_nonoverlapping(source, second_destination, to_read - first_len);
			}
		}

		self.read_index.store(read.wrapping_add(to_read), Ordering::SeqCst);
		self.wake_producer();
		to_read
	}
}

/// The `CallbackState` struct holds what the Core Audio render callback and route listener share with the producer.
struct CallbackState {
	ring: SpscByteRing,
	underrun_count: AtomicUsize,
	/// The largest frame count the hardware has requested in one callback; zero until the first callback.
	max_quantum_frames: AtomicUsize,
	/// Set by the route listener when the default output or the device list changes; consumed by play().
	route_changed: AtomicBool,
}

#[cfg(test)]
mod tests {
	use std::collections::VecDeque;
	use std::mem::size_of;
	use std::sync::atomic::{AtomicBool, Ordering};
	use std::sync::mpsc;
	use std::time::{Duration, Instant};

	use objc2_core_audio::{
		AudioObjectID, AudioObjectSetPropertyData, kAudioDevicePropertyDeviceCanBeDefaultDevice,
		kAudioHardwarePropertyDefaultOutputDevice, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyScopeOutput,
	};

	use super::{
		Device, SYSTEM_OBJECT, SpscByteRing, default_output_device, device_for_uid, get_property, property_address,
		resolve_route,
	};
	use crate::audio_hardware_interface::{AudioDeviceError, AudioHardwareInterface, ChannelLayout, HardwareParameters};

	#[test]
	fn route_follows_default_without_pin() {
		assert_eq!(resolve_route(None, false, 7), (7, false));
	}

	#[test]
	fn route_keeps_live_pin() {
		assert_eq!(resolve_route(Some(3), true, 7), (3, true));
	}

	#[test]
	fn route_drops_dead_pin_and_follows_default() {
		assert_eq!(resolve_route(Some(3), false, 7), (7, false));
	}

	fn open_stereo_device() -> Device {
		Device::new(HardwareParameters::new().layout(ChannelLayout::Stereo).bit_depth(32)).unwrap()
	}

	/// Queues silence so the unit starts and drains on its current device.
	fn play_silence(device: &mut Device) {
		device.play(|mut streams| streams.zero()).unwrap();
	}

	#[test]
	#[ignore = "needs audio output hardware"]
	fn pins_each_output_device_and_returns_to_default() {
		let mut device = open_stereo_device();
		play_silence(&mut device);

		let outputs = Device::output_devices().unwrap();
		assert!(!outputs.is_empty());

		for output in &outputs {
			device.set_output_device(Some(&output.id)).unwrap();
			play_silence(&mut device);
			assert_eq!(device.current_device, device_for_uid(&output.id), "{}", output.name);
			assert_eq!(device.pinned_device, Some(device.current_device), "{}", output.name);
		}

		device.set_output_device(None).unwrap();
		play_silence(&mut device);
		assert_eq!(device.current_device, default_output_device().unwrap());
		assert_eq!(device.pinned_device, None);
		assert_eq!(
			device.set_output_device(Some("byte-engine.missing-device")),
			Err(AudioDeviceError::NotFound)
		);
	}

	fn set_default_output_device(device: AudioObjectID) {
		let mut address = property_address(kAudioHardwarePropertyDefaultOutputDevice, kAudioObjectPropertyScopeGlobal);
		// SAFETY: The address and the device value outlive the call, and the size matches the device ID property.
		let status = unsafe {
			AudioObjectSetPropertyData(
				SYSTEM_OBJECT,
				std::ptr::NonNull::from(&mut address),
				0,
				std::ptr::null(),
				size_of::<AudioObjectID>() as u32,
				std::ptr::NonNull::from(&device).cast(),
			)
		};
		assert_eq!(status, 0, "Failed to set the default output device");
	}

	/// The `RestoreDefaultOutput` struct puts the system default output device back even when the test panics.
	struct RestoreDefaultOutput(AudioObjectID);

	impl Drop for RestoreDefaultOutput {
		fn drop(&mut self) {
			set_default_output_device(self.0);
		}
	}

	/// Plays silence until playback reaches `target` or two seconds pass.
	fn play_until_routed_to(device: &mut Device, target: AudioObjectID) {
		let deadline = Instant::now() + Duration::from_secs(2);
		while device.current_device != target && Instant::now() < deadline {
			play_silence(device);
			std::thread::sleep(Duration::from_millis(10));
		}
		assert_eq!(device.current_device, target);
	}

	#[test]
	#[ignore = "changes the system default output device"]
	fn follows_system_default_output_changes() {
		let original = default_output_device().unwrap();

		// Any other output device the system accepts as the default.
		let can_be_default = |device: AudioObjectID| {
			get_property::<u32>(
				device,
				kAudioDevicePropertyDeviceCanBeDefaultDevice,
				kAudioObjectPropertyScopeOutput,
			)
			.is_ok_and(|can| can != 0)
		};
		let Some(other) = Device::output_devices()
			.unwrap()
			.iter()
			.map(|output| device_for_uid(&output.id))
			.find(|&candidate| candidate != original && can_be_default(candidate))
		else {
			eprintln!("Skipping: only one output device can be the default.");
			return;
		};

		let mut device = open_stereo_device();
		play_silence(&mut device);
		assert_eq!(device.current_device, original);

		let _restore = RestoreDefaultOutput(original);
		set_default_output_device(other);
		play_until_routed_to(&mut device, other);

		set_default_output_device(original);
		play_until_routed_to(&mut device, original);
	}

	// Mirrors a producer operation in the reference queue used by the mixed-operation test.
	fn write_model_operation(ring: &SpscByteRing, model: &mut VecDeque<u8>, stream_value: &mut u8, rng: u32) {
		let requested_max = ((rng >> 1) as usize) % 33;
		let requested_count = ((rng >> 6) as usize) % 33;
		let expected_start = *stream_value;
		let written = ring.with_write_chunk(requested_max, |chunk| {
			for (index, byte) in chunk.iter_mut().enumerate() {
				*byte = expected_start.wrapping_add(index as u8);
			}
			requested_count
		});

		for _ in 0..written {
			model.push_back(*stream_value);
			*stream_value = stream_value.wrapping_add(1);
		}
	}

	// Compares a consumer operation with the bytes queued by the reference model.
	fn assert_model_pop(ring: &SpscByteRing, model: &mut VecDeque<u8>, rng: u32) {
		let pop_len = ((rng >> 1) as usize) % 33;
		let mut destination = vec![0u8; pop_len];
		let popped = ring.pop_into_slice(&mut destination);
		let expected: Vec<_> = model.drain(..popped).collect();

		assert_eq!(&destination[..popped], expected.as_slice());
	}

	#[test]
	fn with_write_chunk_clamps_to_writer_return_and_slice_size() {
		let ring = SpscByteRing::new(8).unwrap();
		let written = ring.with_write_chunk(8, |chunk| {
			chunk.fill(0xAB);
			chunk.len() + 4
		});

		assert_eq!(written, 8);
		assert_eq!(ring.available_write(), 0);

		let mut popped = [0u8; 8];
		let read = ring.pop_into_slice(&mut popped);

		assert_eq!(read, 8);
		assert_eq!(popped, [0xAB; 8]);
	}

	#[test]
	fn ring_preserves_fifo_order_across_wraparound() {
		let ring = SpscByteRing::new(8).unwrap();

		assert_eq!(
			ring.with_write_chunk(6, |chunk| {
				chunk.copy_from_slice(&[1, 2, 3, 4, 5, 6]);
				6
			}),
			6
		);

		let mut first_pop = [0u8; 5];

		assert_eq!(ring.pop_into_slice(&mut first_pop), 5);
		assert_eq!(first_pop, [1, 2, 3, 4, 5]);
		assert_eq!(
			ring.with_write_chunk(7, |chunk| {
				assert_eq!(chunk.len(), 2);
				chunk.copy_from_slice(&[7, 8]);
				chunk.len()
			}),
			2
		);
		assert_eq!(
			ring.with_write_chunk(7, |chunk| {
				assert_eq!(chunk.len(), 5);
				chunk.copy_from_slice(&[9, 10, 11, 12, 13]);
				chunk.len()
			}),
			5
		);

		let mut second_pop = [0u8; 8];

		assert_eq!(ring.pop_into_slice(&mut second_pop), 8);
		assert_eq!(second_pop, [6, 7, 8, 9, 10, 11, 12, 13]);
	}

	#[test]
	fn wait_for_available_write_blocks_until_space_is_freed() {
		let ring = SpscByteRing::new(4).unwrap();

		assert_eq!(
			ring.with_write_chunk(4, |chunk| {
				chunk.copy_from_slice(&[1, 2, 3, 4]);
				4
			}),
			4
		);

		let (sender, receiver) = mpsc::channel();

		// Scoped threads borrow the ring, and the scope joins the waiter before the ring drops.
		std::thread::scope(|scope| {
			scope.spawn(|| {
				ring.wait_for_available_write(0, &AtomicBool::new(false));
				sender.send(()).unwrap();
			});

			assert!(receiver.recv_timeout(Duration::from_millis(50)).is_err());

			let mut destination = [0u8; 1];

			assert_eq!(ring.pop_into_slice(&mut destination), 1);
			assert_eq!(destination, [1]);

			receiver.recv_timeout(Duration::from_millis(500)).unwrap();
		});
	}

	/// Fills `chunk` with the byte count continuing from `first`, wrapping at 256, and returns how many it wrote.
	fn write_counting(chunk: &mut [u8], first: usize) -> usize {
		for (offset, byte) in chunk.iter_mut().enumerate() {
			*byte = (first + offset) as u8;
		}
		chunk.len()
	}

	#[test]
	fn producer_never_misses_a_wakeup_under_contention() {
		const TOTAL: usize = 200_000;
		let ring = SpscByteRing::new(4).unwrap();
		let interrupt = AtomicBool::new(false);
		let (sender, receiver) = mpsc::channel();

		// Scoped threads borrow the ring, and the scope joins both threads before the ring drops.
		std::thread::scope(|scope| {
			scope.spawn(|| {
				let (mut expected, mut destination) = (0usize, [0u8; 3]);
				while expected < TOTAL {
					let read = ring.pop_into_slice(&mut destination);
					for byte in &destination[..read] {
						assert_eq!(*byte, expected as u8);
						expected += 1;
					}
				}
			});

			scope.spawn(|| {
				let mut written = 0usize;
				while written < TOTAL {
					ring.wait_for_available_write(1, &interrupt);
					written += ring.with_write_chunk(TOTAL - written, |chunk| write_counting(chunk, written));
				}
				sender.send(()).unwrap();
			});

			// There is no timeout in the wait, so a lost wakeup shows up as a hang here.
			receiver.recv_timeout(Duration::from_secs(30)).unwrap();
		});
	}

	#[test]
	fn ring_invariants_hold_during_mixed_operations() {
		let ring = SpscByteRing::new(16).unwrap();
		let mut model = VecDeque::<u8>::new();
		let mut stream_value = 0u8;
		let mut rng = 0xC0FFEEu32;

		for _ in 0..1000 {
			rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
			let operation = rng & 1;

			if operation == 0 {
				write_model_operation(&ring, &mut model, &mut stream_value, rng);
			} else {
				assert_model_pop(&ring, &mut model, rng);
			}

			let write_index = ring.write_index.load(Ordering::Acquire);
			let read_index = ring.read_index.load(Ordering::Acquire);
			let occupancy = write_index.wrapping_sub(read_index);
			let available_write = ring.available_write();

			assert!(occupancy <= ring.capacity);
			assert!(available_write <= ring.capacity);
			assert_eq!(occupancy, model.len());
			assert_eq!(available_write, ring.capacity - model.len());
		}
	}
}
