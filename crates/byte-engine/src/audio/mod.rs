//! Audio playback and procedural synthesis.
//!
//! Headed applications normally install [`audio_system::DefaultAudioSystem`]
//! through `crate::application::graphics::GraphicsApplication::setup_default_audio`. Implement
//! [`generator::Generator`] for procedural or streamed audio and publish it through
//! `crate::application::graphics::GraphicsApplication::generator_factory`.
//! Build an [`graph::AudioGraph`] and publish it on a scene's scope when playback starts from a baked PCM resource,
//! or spawn a baked one with [`graph::AudioGraphAsset`]. Give it a transform to hear it from a place through the
//! scene's [`Microphone`], a [`SoundVolume`] to fill a region with it, a [`Speaker`] to play it from a moving entity,
//! and a channel to set its volume with [`AudioChannel`]. Choose the device audio plays on with [`AudioOutput`].

// The graph runtime and the sample loader serve the audio system, which only headed builds have. Headless builds still
// compile and test them so the same graphs can be authored and posted there, but nothing plays them.
#![cfg_attr(not(feature = "headed"), allow(dead_code, unused_imports))]

// Playing graphs needs the audio hardware interface, which only headed builds have. Authoring and posting
// them works everywhere, so servers can run the same gameplay code unheard.
#[cfg(feature = "headed")]
pub mod audio_system;
#[cfg(feature = "headed")]
pub(crate) mod routing;
#[cfg(feature = "headed")]
pub(crate) mod spatial;

pub mod channel;
pub mod graph;
pub mod microphone;
pub mod output;
pub(crate) mod sample_loader;
pub mod sound_volume;
pub mod speaker;
pub(crate) mod voice;

pub mod generator;

#[cfg(feature = "headed")]
pub use ahi::audio_hardware_interface::{AudioDeviceError, OutputDevice};
#[cfg(feature = "headed")]
pub use audio_system::DefaultAudioSystem;
pub use channel::{AudioChannel, MASTER};
pub use generator::{Generator, PlaybackSettings, PlaybackState};
pub use microphone::Microphone;
pub use output::AudioOutput;
#[cfg(feature = "headed")]
pub use output::output_devices;
pub use sample_loader::{AudioSamplePoolConfig, DEFAULT_AUDIO_SAMPLE_POOL_BYTE_BUDGET};
pub use sound_volume::SoundVolume;
pub use speaker::Speaker;
