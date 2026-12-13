//! The `animation` track kind: clip sections a sequence plays over an animator's graph.
//!
//! See [animation sections](/docs/reference/sequences#animation-sections).

use serde::Deserialize as _;
use serde_json::Value;

use super::{
	kinds::{Decoding, Evaluation, Track},
	tracks::{check_sections, track_only},
};
use crate::{
	animation::AnimationSequence,
	core::messaging::targeted_message::{MessageTargeter as _, TargetedMessagePublisher as _},
	gameplay::level::ResourceRef,
};

/// The `Section` struct is one clip span of an animation track, as written.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SectionSource {
	clip: ResourceRef,
	start: f64,
	end: Option<f64>,
	#[serde(default)]
	offset: f64,
	#[serde(default = "one")]
	speed: f64,
	#[serde(default)]
	blend_in: f64,
	#[serde(default)]
	blend_out: f64,
	#[serde(default, rename = "loop")]
	looping: bool,
}

fn one() -> f64 {
	1.0
}

/// The `Section` struct is one decoded clip span, with its end resolved from the clip's duration.
struct Section {
	clip: String,
	start: f64,
	end: f64,
	offset: f64,
	speed: f64,
	blend_in: f64,
	blend_out: f64,
	looping: bool,
	/// The clip's length in seconds, for looping.
	duration: f64,
}

impl Section {
	/// The clip's time and weight at `seconds`, inside the section.
	fn at(&self, seconds: f64) -> (f32, f32) {
		let elapsed = seconds - self.start;
		let mut time = self.offset + elapsed * self.speed;
		if self.looping && self.duration > 0.0 {
			time = time.rem_euclid(self.duration);
		}
		// The weight ramps up over the blend in after the start and down over the blend out before the end.
		let ramp = |span: f64, distance: f64| if span > 0.0 { (distance / span).clamp(0.0, 1.0) } else { 1.0 };
		let weight = ramp(self.blend_in, elapsed).min(ramp(self.blend_out, self.end - seconds));
		(time as f32, weight as f32)
	}
}

/// The `AnimationTrack` struct poses an animated entity with clip sections over its graph, such as a bow in a
/// cutscene.
pub(super) struct AnimationTrack {
	sections: Vec<Section>,
	/// The section posing the animator, so entering one sends its clip once and leaving every section releases the
	/// animator once.
	posing: Option<usize>,
}

impl AnimationTrack {
	pub(super) fn decode(payload: &Value, decoding: &Decoding<'_>) -> Result<Box<dyn Track>, String> {
		track_only(decoding, "animation")?;
		#[derive(serde::Deserialize)]
		#[serde(deny_unknown_fields)]
		struct Payload {
			sections: Vec<SectionSource>,
		}
		let Payload { mut sections } = Payload::deserialize(payload)
			.map_err(|error| format!("The most likely cause is a field that doesn't fit: {error}. Fix the reported field."))?;
		sections.sort_by(|a, b| a.start.total_cmp(&b.start));
		let mut decoded = Vec::with_capacity(sections.len());
		for source in sections {
			let id = source.clip.id();
			let animation = decoding.animation(id).ok_or_else(|| {
				format!("The most likely cause is that clip '{id}' isn't loaded. Load the sequence with `LoadedSequence::load`, which loads the clips its animation tracks name.")
			})?;
			let duration = animation.duration as f64;
			if !(source.speed.is_finite() && source.speed > 0.0) || source.blend_in < 0.0 || source.blend_out < 0.0 {
				return Err(format!(
					"The most likely cause is that a section of clip '{id}' has a speed at or below zero or a negative blend. Fix the section."
				));
			}
			// Without an end, a section plays the clip's rest once at its speed.
			let end = source
				.end
				.unwrap_or(source.start + ((duration - source.offset).max(0.0) / source.speed).max(f64::EPSILON));
			decoded.push(Section {
				clip: id.to_string(),
				start: source.start,
				end,
				offset: source.offset,
				speed: source.speed,
				blend_in: source.blend_in,
				blend_out: source.blend_out,
				looping: source.looping,
				duration,
			});
		}
		check_sections(decoded.iter().map(|section| (section.start, Some(section.end))))?;
		Ok(Box::new(Self {
			sections: decoded,
			posing: None,
		}))
	}
}

impl Track for AnimationTrack {
	fn evaluate(&mut self, evaluation: &Evaluation<'_>) {
		let Some(target) = evaluation.target() else {
			return;
		};
		let seconds = evaluation.seconds();
		let section = self
			.sections
			.iter()
			.position(|section| seconds >= section.start && seconds <= section.end);
		let world = evaluation.world();
		match section {
			Some(index) => {
				let section = &self.sections[index];
				let (time, weight) = section.at(seconds);
				// Only a section's first evaluation names its clip; the rest move it, so posing allocates once.
				let message = if self.posing == Some(index) {
					AnimationSequence::At { time, weight }
				} else {
					AnimationSequence::Play {
						clip: section.clip.clone().into(),
						time,
						weight,
					}
				};
				world.set(message).on(target);
				self.posing = Some(index);
			}
			None if self.posing.is_some() => {
				world.set(AnimationSequence::Release).on(target);
				self.posing = None;
			}
			None => {}
		}
	}

	fn release(&mut self, evaluation: &Evaluation<'_>) {
		if self.posing.is_some()
			&& let Some(target) = evaluation.target()
		{
			evaluation.world().set(AnimationSequence::Release).on(target);
			self.posing = None;
		}
	}
}
