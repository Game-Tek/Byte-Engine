use std::{f32::consts::PI, ops::RangeInclusive};

use math::{Point, Radians, UnitVector};

use crate::{core::handle::Handle, simulation::physics::LocalSpace};

/// The `Constraint` struct describes a limit on how two physics bodies may move relative to each other, such as a rod
/// between them or a joint that connects them.
///
/// Make one with [`Self::distance`], [`Self::hinge`], [`Self::constant_velocity`] or [`Self::ball`] and send it
/// through a constraint factory, as a [`crate::simulation::physics::Body`] is sent through a body factory. The physics world
/// holds the two bodies to it in every step that both are in the world, so the constraint and its bodies can be
/// created in any order. Delete the handle it was created with to let the bodies go.
///
/// A joint stops dead at its limits. Add [`Self::with_elasticity`] for one that bounces off them, as a door does off its
/// stop, or [`Self::with_resistance`] for one that gives way gradually, as the joints of a body do.
///
/// Two bodies that a joint connects don't collide with each other, so their shapes may overlap where they meet, as an
/// upper arm and a forearm do at the elbow. The bodies of a [`Self::distance`] constraint still collide.
#[derive(Debug, Clone)]
pub struct Constraint {
	bodies: [Handle; 2],
	anchors: [Point<LocalSpace>; 2],
	kind: Kind,
	resistance: Option<Resistance>,
	elasticity: f32,
	friction: f32,
}

/// The `Resistance` enum tells how hard a [`Constraint`] holds its second body back at an angle from its first pose,
/// for joints that give way gradually. See [`Constraint::with_resistance`].
///
/// It is data rather than a function, so a constraint stays a plain value that the bus copies to every listener.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Resistance {
	/// A torque that grows in step with the angle, by `stiffness` newton meters for each radian.
	Linear { stiffness: f32 },
}

impl Resistance {
	/// Returns the torque, in newton meters, that holds a body back when it is turned by `angle`.
	pub(crate) fn torque(self, angle: Radians) -> f32 {
		match self {
			Self::Linear { stiffness } => stiffness * angle.value(),
		}
	}
}

/// The `Kind` enum tells what a [`Constraint`] holds its two bodies to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
	/// The anchors stay `length` meters apart. See [`Constraint::distance`].
	Distance { length: f32 },
	/// The anchors stay at the same place, and the bodies only turn relative to each other about `axis`, a direction
	/// of the first body, and no further than from the first to the second angle of `limit`. See
	/// [`Constraint::hinge`].
	Hinge {
		axis: UnitVector<LocalSpace>,
		limit: Option<[Radians; 2]>,
	},
	/// The anchors stay at the same place, and the second body may lean away from the first any way, by no more
	/// than `limit`, but not turn relative to it about `axis`, a direction of the first body. See
	/// [`Constraint::constant_velocity`].
	ConstantVelocity {
		axis: UnitVector<LocalSpace>,
		limit: Option<Radians>,
	},
	/// The anchors stay at the same place, and the second body turns any way about them. `axis`, a direction of
	/// the first body, is what the limits count from: the second body may lean no further than `lean` away from
	/// it, and turn about it no further than from the first to the second angle of `twist`. See
	/// [`Constraint::ball`].
	Ball {
		axis: UnitVector<LocalSpace>,
		lean: Option<Radians>,
		twist: Option<[Radians; 2]>,
	},
}

impl Constraint {
	/// Creates a constraint that keeps the anchors of two bodies `length` meters apart, as a stiff rod between them
	/// would. The bodies stay free to turn about their anchors.
	///
	/// `first` and `second` are the handles the bodies were created with. Each anchor starts at its body's origin;
	/// move them with [`Self::with_anchors`].
	///
	/// The rod only acts along its own line. With a `length` of zero it has no line until the anchors have come
	/// apart, so it follows them about as far behind as they move in a step, and does not pin them to each other.
	pub fn distance(first: Handle, second: Handle, length: f32) -> Self {
		Self::new(first, second, Kind::Distance { length })
	}

	/// Creates a constraint that joins two bodies as a hinge does: their anchors stay at the same place, and the
	/// second body only turns relative to the first about `axis`, as a door does on its frame or a forearm at the
	/// elbow.
	///
	/// `first` and `second` are the handles the bodies were created with. `axis` is the direction of the hinge's pin
	/// as the first body has it, turned as that body is. Each anchor starts at its body's origin; move them with
	/// [`Self::with_anchors`] to where the pin goes through each body.
	///
	/// The hinge keeps the bodies turned to each other as they are in the first step that the world has both, apart
	/// from the turn about its pin. So create the bodies in a pose the hinge allows, with their anchors at the same
	/// place.
	///
	/// `limit` is how far the second body may turn about the pin from that pose: no further back than the angle the
	/// range starts at, and no further on than the one it ends at. Angles count counterclockwise for someone the
	/// axis points at, and are between a half turn back and a half turn on. A hinge without a limit turns freely.
	pub fn hinge(first: Handle, second: Handle, axis: UnitVector<LocalSpace>, limit: Option<RangeInclusive<Radians>>) -> Self {
		let limit = limit.and_then(turn_limit);
		Self::new(first, second, Kind::Hinge { axis, limit })
	}

	/// Creates a constraint that joins two bodies as a constant velocity joint does the two halves of a drive
	/// shaft: their anchors stay at the same place, and the second body may lean away from the first any way, but
	/// not twist relative to it. So when one body turns about the joint's axis, the other turns as fast about its
	/// own, however the joint is bent. For a joint that lets its bodies twist as well, see [`Self::ball`].
	///
	/// `first` and `second` are the handles the bodies were created with. `axis` is the direction of the shaft as
	/// the first body has it, turned as that body is, which is the direction that the bodies may not twist about.
	/// Each anchor starts at its body's origin; move them with [`Self::with_anchors`] to where the joint is in each
	/// body.
	///
	/// The joint counts the bodies as straight and without twist as they are in the first step that the world has
	/// both. So create the bodies in that pose, with their anchors at the same place.
	///
	/// `limit` is the angle, of no more than a half turn, that the second body may lean away from that pose, the
	/// same in every direction. A joint without a limit bends freely.
	pub fn constant_velocity(first: Handle, second: Handle, axis: UnitVector<LocalSpace>, limit: Option<Radians>) -> Self {
		let limit = limit.and_then(lean_limit);
		Self::new(first, second, Kind::ConstantVelocity { axis, limit })
	}

	/// Creates a constraint that joins two bodies as a ball in a socket does: their anchors stay at the same
	/// place, and the second body turns any way about them, as far as the limits allow. A shoulder or a hip is such
	/// a joint: an arm swings any way and turns some about its own length.
	///
	/// `first` and `second` are the handles the bodies were created with. Each anchor starts at its body's origin;
	/// move them with [`Self::with_anchors`] to where the ball is in each body.
	///
	/// `axis` is the direction that the limits count from, as the first body has it and turned as that body is.
	/// Point it along the length of the limb that the second body is. A joint without limits does not use it.
	///
	/// The joint counts the second body as not leaning and not turned as the bodies are in the first step that the
	/// world has both. So create the bodies in that pose, with their anchors at the same place.
	///
	/// `lean` is the angle, of no more than a half turn, that the second body may lean away from that pose, the
	/// same in every direction. `twist` is how far it may turn about the axis as it has it: no further back than
	/// the angle the range starts at, and no further on than the one it ends at. Angles count counterclockwise for
	/// someone the axis points at, and are between a half turn back and a half turn on. Without either, the joint
	/// turns freely that way. A joint that is folded all the way back on itself has no twist to tell, so set `lean`
	/// when you set `twist`.
	pub fn ball(
		first: Handle,
		second: Handle,
		axis: UnitVector<LocalSpace>,
		lean: Option<Radians>,
		twist: Option<RangeInclusive<Radians>>,
	) -> Self {
		let (lean, twist) = (lean.and_then(lean_limit), twist.and_then(turn_limit));
		Self::new(first, second, Kind::Ball { axis, lean, twist })
	}

	fn new(first: Handle, second: Handle, kind: Kind) -> Self {
		Self {
			bodies: [first, second],
			anchors: [Point::origin(); 2],
			kind,
			resistance: None,
			elasticity: 0.0,
			friction: 0.0,
		}
	}

	/// Returns this constraint with a resistance to its second body turning away from how it is turned to the first
	/// in the first step that the world has both. Use it for a joint that gets harder to turn the further it is
	/// turned, as a shoulder does, where a limit lets it turn freely and then stops it dead.
	///
	/// `resistance` tells the torque, in newton meters, that holds the second body back when it is turned by an
	/// angle from that first pose. The angle counts every way of turning together, leaning and twisting alike, and
	/// is no more than a half turn. The torque grows with the angle, so the joint gives way gradually: it turns until
	/// the torque matches what turns it, and has taken up the speed it came with. The joint is free around its first
	/// pose, where the torque is nothing.
	///
	/// The torque only brakes: it slows a body that turns further away, as far as stopping it, but does not turn it
	/// back, and leaves alone a body that turns back. The limits of a joint still stop it where they are set.
	pub fn with_resistance(self, resistance: Resistance) -> Self {
		Self {
			resistance: Some(resistance),
			..self
		}
	}

	/// Returns this constraint with friction in its joint, which brings its bodies to rest relative to each other, as a
	/// stiff hinge does a door.
	///
	/// `torque`, in newton meters, brakes the turn the same at any speed and angle (negative and non-finite values
	/// become `0`). It also holds a hinge at rest until something turns it harder than that. Unlike
	/// [`Self::with_resistance`], it brakes a body on its way back too. A [`Self::distance`] constraint does not use it.
	pub fn with_friction(self, torque: f32) -> Self {
		let friction = if torque.is_finite() { torque.max(0.0) } else { 0.0 };
		Self { friction, ..self }
	}

	/// Returns this constraint with its limits bouncing the second body back, as the stop of a door does.
	///
	/// `elasticity` is the share of its speed that the body turns back with, clamped to `[0, 1]` (non-finite values
	/// become `0`). It starts at 0, which stops the body dead. A body that reaches a limit slowly stops at any elasticity,
	/// so that it can rest there. A constraint without limits does not use it.
	pub fn with_elasticity(self, elasticity: f32) -> Self {
		let elasticity = if elasticity.is_finite() {
			elasticity.clamp(0.0, 1.0)
		} else {
			0.0
		};
		Self { elasticity, ..self }
	}

	/// Returns this constraint with replacement anchors: the point of each body that the constraint holds, relative
	/// to the body's origin and turned as the body is.
	pub fn with_anchors(self, first: Point<LocalSpace>, second: Point<LocalSpace>) -> Self {
		Self {
			anchors: [first, second],
			..self
		}
	}

	/// Returns the handles of the two bodies the constraint holds.
	pub fn bodies(&self) -> [Handle; 2] {
		self.bodies
	}

	/// Returns the point of each body that the constraint holds, relative to the body's origin.
	pub fn anchors(&self) -> [Point<LocalSpace>; 2] {
		self.anchors
	}

	/// Returns what the constraint holds its two bodies to.
	pub fn kind(&self) -> Kind {
		self.kind
	}

	/// Returns whether the constraint keeps its anchors at the same place, so its bodies must be free to overlap there.
	pub(crate) fn is_joint(&self) -> bool {
		!matches!(self.kind, Kind::Distance { .. })
	}

	/// Returns the torque that brakes the joint. See [`Self::with_friction`].
	pub(crate) fn friction(&self) -> f32 {
		self.friction
	}

	/// Returns the share of its speed that a body bounces off the limits with. See [`Self::with_elasticity`].
	pub(crate) fn elasticity(&self) -> f32 {
		self.elasticity
	}

	/// Returns the resistance that [`Self::with_resistance`] gave the constraint, if any.
	pub(crate) fn resistance(&self) -> Option<Resistance> {
		self.resistance
	}
}

/// Returns the angles that a limit on a turn about an axis starts and ends at, or `None` when the range is invalid.
fn turn_limit(limit: RangeInclusive<Radians>) -> Option<[Radians; 2]> {
	let [back, on] = [*limit.start(), *limit.end()];
	let (back_value, on_value) = (back.value(), on.value());
	if !back_value.is_finite() || !on_value.is_finite() || back_value < -PI || on_value > PI || back_value > on_value {
		return None;
	}
	Some([back, on])
}

/// Returns `limit`, the angle that a body may lean away from an axis, or `None` when it is negative, above π, or non-finite.
fn lean_limit(limit: Radians) -> Option<Radians> {
	let value = limit.value();
	if !value.is_finite() || !(0.0..=PI).contains(&value) {
		return None;
	}
	Some(limit)
}
