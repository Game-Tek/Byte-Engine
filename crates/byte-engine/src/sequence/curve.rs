//! Inline curves of sequence tracks: values over time, written as keys in a track's payload.
//!
//! A curve stores every key's value flat, `stride` components per key, so sampling writes into the caller's buffer
//! and allocates nothing. See [curves](/docs/reference/sequences#curves).

/// The most keys one curve holds.
pub const MAX_KEYS: usize = 65_536;

/// The `Curve` struct lets a sequence track drive any numeric property over time from keys written in its payload.
///
/// Decode it once from a payload field with [`Curve::from_value`] when a player is created, then call
/// [`Curve::sample`] (or the fixed-size helpers) every step with the player's time.
#[derive(Clone, Debug, PartialEq)]
pub struct Curve {
	interpolation: Interpolation,
	/// The number of components of each value.
	stride: usize,
	/// Seconds, ascending.
	times: Vec<f64>,
	/// `stride` components per key.
	values: Vec<f32>,
	/// For cubic curves, `stride` in-tangent then `stride` out-tangent components per key, in units per second.
	tangents: Vec<f32>,
}

/// The `Interpolation` enum names how a curve fills the time between two keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
	Step,
	Linear,
	Cubic,
}

impl Curve {
	/// Decodes a curve from its payload form: an object with one field, `step`, `linear`, or `cubic`, holding keys.
	///
	/// Returns the cause and fix of the first problem, ready to follow a statement of what failed.
	pub fn from_value(value: &serde_json::Value) -> Result<Self, String> {
		let object = value
			.as_object()
			.filter(|object| object.len() == 1)
			.ok_or_else(|| "The most likely cause is that the curve isn't an object with one field, `step`, `linear`, or `cubic`. Write it as { linear: [[time, value], ...] }.".to_string())?;
		let (name, keys) = object.iter().next().expect("the object has one field");
		let interpolation = match name.as_str() {
			"step" => Interpolation::Step,
			"linear" => Interpolation::Linear,
			"cubic" => Interpolation::Cubic,
			other => {
				return Err(format!(
					"The most likely cause is that '{other}' isn't an interpolation. Use `step`, `linear`, or `cubic`."
				));
			}
		};
		let keys = keys
			.as_array()
			.filter(|keys| !keys.is_empty() && keys.len() <= MAX_KEYS)
			.ok_or_else(|| {
				format!(
					"The most likely cause is that the curve has no keys or more than {MAX_KEYS}. Give it at least one key."
				)
			})?;
		let fields = if interpolation == Interpolation::Cubic { 4 } else { 2 };

		let mut curve = Self {
			interpolation,
			stride: 0,
			times: Vec::with_capacity(keys.len()),
			values: Vec::new(),
			tangents: Vec::new(),
		};
		for (index, key) in keys.iter().enumerate() {
			let bad_key = || {
				format!(
					"The most likely cause is that key {index} isn't [time, value{}] with a time of zero or more. Fix the key.",
					if fields == 4 { ", in_tangent, out_tangent" } else { "" }
				)
			};
			let key = key.as_array().filter(|key| key.len() == fields).ok_or_else(bad_key)?;
			let time = key[0]
				.as_f64()
				.filter(|time| time.is_finite() && *time >= 0.0)
				.ok_or_else(bad_key)?;
			if curve.times.last().is_some_and(|previous| *previous >= time) {
				return Err(format!(
					"The most likely cause is that key {index} isn't later than the key before it. Order the keys by time, one key per time."
				));
			}
			curve.times.push(time);
			let stride = push_components(&key[1], &mut curve.values).ok_or_else(bad_key)?;
			if index == 0 {
				curve.stride = stride;
			}
			if fields == 4 {
				let tangents = push_components(&key[2], &mut curve.tangents).ok_or_else(bad_key)?
					+ push_components(&key[3], &mut curve.tangents).ok_or_else(bad_key)?;
				if tangents != 2 * stride {
					return Err(format!(
						"The most likely cause is that key {index}'s tangents don't have as many components as its value. Give each tangent one component per value component."
					));
				}
			}
			if stride != curve.stride {
				return Err(format!(
					"The most likely cause is that key {index}'s value has {stride} components and the first key's {}. Give every key the same number.",
					curve.stride
				));
			}
		}
		Ok(curve)
	}

	/// Returns how many components each value has.
	pub fn stride(&self) -> usize {
		self.stride
	}

	/// Returns the time of the last key, in seconds.
	pub fn end(&self) -> f64 {
		*self.times.last().expect("a curve has keys")
	}

	/// Writes the value at `time` seconds into `out`, which holds [`Self::stride`] components.
	///
	/// Before the first key the curve holds the first key's value, and after the last key the last's.
	pub fn sample(&self, time: f64, out: &mut [f32]) {
		debug_assert_eq!(out.len(), self.stride, "the output holds one value");
		let stride = self.stride;
		// The key at or before `time`; keys before the first one clamp to it.
		let next = self.times.partition_point(|key| *key <= time);
		if next == 0 || next == self.times.len() || self.interpolation == Interpolation::Step {
			let key = next.saturating_sub(1);
			out.copy_from_slice(&self.values[key * stride..(key + 1) * stride]);
			return;
		}
		let (start, end) = (next - 1, next);
		let span = self.times[end] - self.times[start];
		let t = ((time - self.times[start]) / span) as f32;
		let a = &self.values[start * stride..end * stride];
		let b = &self.values[end * stride..(end + 1) * stride];
		match self.interpolation {
			Interpolation::Step => unreachable!("step curves return above"),
			Interpolation::Linear => {
				for (component, out) in out.iter_mut().enumerate() {
					*out = a[component] + (b[component] - a[component]) * t;
				}
			}
			Interpolation::Cubic => {
				// Cubic Hermite basis, with tangents scaled from units per second to the segment's span.
				let (t2, t3) = (t * t, t * t * t);
				let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
				let h10 = t3 - 2.0 * t2 + t;
				let h01 = -2.0 * t3 + 3.0 * t2;
				let h11 = t3 - t2;
				let span = span as f32;
				let out_tangents = &self.tangents[start * 2 * stride + stride..(start + 1) * 2 * stride];
				let in_tangents = &self.tangents[end * 2 * stride..end * 2 * stride + stride];
				for (component, out) in out.iter_mut().enumerate() {
					*out = h00 * a[component]
						+ h10 * span * out_tangents[component]
						+ h01 * b[component]
						+ h11 * span * in_tangents[component];
				}
			}
		}
	}

	/// Returns the value at `time` of a curve of one component.
	pub fn sample_scalar(&self, time: f64) -> f32 {
		let mut out = [0.0];
		self.sample(time, &mut out);
		out[0]
	}

	/// Returns the value at `time` of a curve of `N` components.
	pub fn sample_array<const N: usize>(&self, time: f64) -> [f32; N] {
		let mut out = [0.0; N];
		self.sample(time, &mut out);
		out
	}

	/// Returns the orientation at `time` of a curve of `[x, y, z, w]` quaternions, normalized.
	///
	/// Linear curves take the shortest spherical path between keys, so a quarter turn keyed at its ends turns at a
	/// constant rate.
	pub fn sample_orientation(&self, time: f64) -> [f32; 4] {
		debug_assert_eq!(self.stride, 4, "an orientation curve holds quaternions");
		let next = self.times.partition_point(|key| *key <= time);
		if self.interpolation == Interpolation::Linear && next > 0 && next < self.times.len() {
			let (start, end) = (next - 1, next);
			let t = ((time - self.times[start]) / (self.times[end] - self.times[start])) as f32;
			let quaternion = |key: usize| -> [f32; 4] { self.values[key * 4..key * 4 + 4].try_into().unwrap() };
			return slerp(quaternion(start), quaternion(end), t);
		}
		normalize(self.sample_array::<4>(time))
	}

	/// Checks that the curve's values have `stride` components, naming the payload `field` in the error.
	pub fn expect_stride(self, stride: usize, field: &str) -> Result<Self, String> {
		if self.stride != stride {
			return Err(format!(
				"The most likely cause is that `{field}`'s values have {} components instead of {stride}. Write each value with {stride}.",
				self.stride
			));
		}
		Ok(self)
	}
}

/// Appends a number or an array of numbers to `out` and returns how many components it added.
fn push_components(value: &serde_json::Value, out: &mut Vec<f32>) -> Option<usize> {
	let finite = |value: &serde_json::Value| value.as_f64().filter(|value| value.is_finite()).map(|value| value as f32);
	match value {
		serde_json::Value::Array(values) if !values.is_empty() => {
			for value in values {
				out.push(finite(value)?);
			}
			Some(values.len())
		}
		value => {
			out.push(finite(value)?);
			Some(1)
		}
	}
}

/// Spherical linear interpolation along the shorter arc between two quaternions.
fn slerp(a: [f32; 4], mut b: [f32; 4], t: f32) -> [f32; 4] {
	let mut cos = a.iter().zip(&b).map(|(a, b)| a * b).sum::<f32>();
	// The shorter arc goes to whichever of `b` and `-b` is nearer `a`.
	if cos < 0.0 {
		b = b.map(|component| -component);
		cos = -cos;
	}
	// Nearly equal quaternions blend linearly, where the spherical weights lose precision.
	let (wa, wb) = if cos > 0.9995 {
		(1.0 - t, t)
	} else {
		let angle = cos.acos();
		let sin = angle.sin();
		(((1.0 - t) * angle).sin() / sin, (t * angle).sin() / sin)
	};
	normalize([0, 1, 2, 3].map(|index| a[index] * wa + b[index] * wb))
}

/// Scales a quaternion to unit length; a zero quaternion becomes the identity.
fn normalize(quaternion: [f32; 4]) -> [f32; 4] {
	let length = quaternion.iter().map(|component| component * component).sum::<f32>().sqrt();
	if length <= f32::EPSILON || !length.is_finite() {
		return [0.0, 0.0, 0.0, 1.0];
	}
	quaternion.map(|component| component / length)
}

#[cfg(test)]
mod tests {
	use serde_json::json;

	use super::Curve;

	fn curve(value: serde_json::Value) -> Curve {
		Curve::from_value(&value).expect("the curve should decode")
	}

	#[test]
	fn step_holds_each_key_until_the_next() {
		let curve = curve(json!({ "step": [[0, 1], [2, 5]] }));
		assert_eq!(curve.sample_scalar(1.9), 1.0);
		assert_eq!(curve.sample_scalar(2.0), 5.0);
	}

	#[test]
	fn linear_interpolates_and_clamps_outside_the_keys() {
		let curve = curve(json!({ "linear": [[1, [0, 10]], [3, [2, 30]]] }));
		assert_eq!(curve.sample_array::<2>(0.0), [0.0, 10.0]);
		assert_eq!(curve.sample_array::<2>(2.0), [1.0, 20.0]);
		assert_eq!(curve.sample_array::<2>(5.0), [2.0, 30.0]);
	}

	#[test]
	fn cubic_passes_its_keys_and_follows_its_tangents() {
		// With tangents matching the slope, a cubic through two keys is the straight line.
		let curve = curve(json!({ "cubic": [[0, 0, 1, 1], [2, 2, 1, 1]] }));
		assert_eq!(curve.sample_scalar(0.0), 0.0);
		assert!((curve.sample_scalar(0.5) - 0.5).abs() < 1e-6);
		assert_eq!(curve.sample_scalar(2.0), 2.0);
		// Flat tangents ease in and out: the midpoint stays on the line, a quarter in lags behind it.
		let eased = self::curve(json!({ "cubic": [[0, 0, 0, 0], [2, 2, 0, 0]] }));
		assert!((eased.sample_scalar(1.0) - 1.0).abs() < 1e-6);
		assert!(eased.sample_scalar(0.5) < 0.5);
	}

	#[test]
	fn linear_orientations_turn_at_a_constant_rate() {
		let half = std::f32::consts::FRAC_1_SQRT_2;
		let curve = curve(json!({ "linear": [[0, [0, 0, 0, 1]], [1, [0, half, 0, half]]] }));
		let [_, y, _, w] = curve.sample_orientation(0.5);
		// A quarter turn about Y, halfway, is an eighth turn.
		let eighth = (std::f32::consts::PI / 8.0).sin();
		assert!((y - eighth).abs() < 1e-5 && (w - (std::f32::consts::PI / 8.0).cos()).abs() < 1e-5);
	}

	#[test]
	fn malformed_curves_are_rejected() {
		for value in [
			json!({ "linear": [] }),
			json!({ "linear": [[1, 0], [1, 2]] }),
			json!({ "linear": [[0, 0], [1, [1, 2]]] }),
			json!({ "cubic": [[0, 0, 1]] }),
			json!({ "smooth": [[0, 0]] }),
			json!({ "linear": [[-1, 0]] }),
		] {
			assert!(Curve::from_value(&value).is_err(), "{value} should be rejected");
		}
	}
}
