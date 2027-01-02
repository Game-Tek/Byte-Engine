//! Protocol-to-world message posting for runtime debugging tools.

#![cfg_attr(
	test,
	expect(
		clippy::disallowed_types,
		reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
	)
)]

use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};

use facet::{Facet, ScalarType};
use serde_json::Value;
use utils::sync::Mutex;

use super::shape::describe_json_shape;
use super::{DefaultInspector, InspectedAction};
use crate::core::{
	handle::Handle,
	messaging::channel::{Channel, DefaultChannel},
	messaging::targeted_message::TargetedMessage,
};
use crate::input::{self, ActionEvent, Types};

/// Maximum queued inspector messages awaiting tick-thread delivery before `queue_message` rejects with backpressure.
const QUEUED_MESSAGE_CAPACITY: usize = 256;

/// One validated message ready to be sent on its destination channel on the application's tick thread.
type PreparedPost = Box<dyn FnOnce() + Send>;

/// Bounded non-blocking queue of validated inspector messages drained by the application tick thread so a stalled
/// consumer cannot block debug clients on message-bus pool backpressure.
pub(super) struct PendingMessages {
	tx: SyncSender<PreparedPost>,
	rx: Mutex<Receiver<PreparedPost>>,
}

impl PendingMessages {
	pub(super) fn new() -> Self {
		let (tx, rx) = sync_channel(QUEUED_MESSAGE_CAPACITY);
		Self {
			tx,
			rx: Mutex::new(rx),
		}
	}

	pub(super) fn enqueue(&self, post: PreparedPost) -> Result<(), String> {
		self.tx.try_send(post).map_err(|error| match error {
			TrySendError::Full(_) => {
				"Inspector message queue is full. The most likely cause is that the application is paused or not ticking to drain queued messages. Retry once the application resumes ticking."
					.to_string()
			}
			TrySendError::Disconnected(_) => {
				unreachable!("PendingMessages owns its receiver for its entire lifetime")
			}
		})
	}

	pub(super) fn drain(&self) -> Vec<PreparedPost> {
		self.rx.lock().try_iter().collect()
	}
}

/// The `MessagePoster` trait decouples looking up a registered protocol message from invoking its channel send,
/// allowing the registry read lock to drop before potentially blocking on message-bus backpressure.
trait MessagePoster: Send + Sync {
	fn prepare(&self, target: Handle, payload: &str) -> Result<PreparedPost, String>;
	fn post(&self, target: Handle, payload: &str) -> Result<(), String> {
		let send = self.prepare(target, payload)?;
		send();
		Ok(())
	}
	fn clone_box(&self) -> Box<dyn MessagePoster>;
}

/// The `TypedMessagePoster` struct deserializes and publishes one registered targeted message type.
struct TypedMessagePoster<M, F>
where
	M: TargetedMessage + Clone + Send + Sync + 'static,
{
	message_type: &'static str,
	channel: DefaultChannel<M>,
	check: F,
}

impl<M, F> MessagePoster for TypedMessagePoster<M, F>
where
	M: TargetedMessage + Clone + Send + Sync + 'static,
	M::Payload: Facet<'static>,
	F: Fn(Handle, &M::Payload) -> Result<(), String> + Clone + Send + Sync + 'static,
{
	fn prepare(&self, target: Handle, payload: &str) -> Result<PreparedPost, String> {
		if matches!(M::Payload::SHAPE.scalar_type(), Some(ScalarType::Unit)) && payload.trim() != "null" {
			return Err(format!(
				"Inspector message payload is invalid. The most likely cause is that '{}' requires JSON null for its reflected unit shape.",
				self.message_type
			));
		}
		let payload = facet_json::from_str::<M::Payload>(payload).map_err(|error| {
			format!(
				"Inspector message payload is invalid. The most likely cause is that '{}' payload does not match its reflected shape: {error}",
				self.message_type
			)
		})?;
		(self.check)(target, &payload)?;
		let message = M::from_handle_and_payload(target, payload);
		let channel = self.channel.clone();
		Ok(Box::new(move || {
			channel.send(message);
			// Terminal posts retire the handle from diagnostics, as the inspector's deletion watcher does.
			if M::ENDS_TARGET_LIFECYCLE {
				channel.forget_entity(target);
			}
		}))
	}

	fn clone_box(&self) -> Box<dyn MessagePoster> {
		Box::new(Self {
			message_type: self.message_type,
			channel: self.channel.clone(),
			check: self.check.clone(),
		})
	}
}

/// The `RegisteredMessageType` struct describes one message type accepted by an inspector protocol adapter.
///
/// Use `payload_shape` to build controls for the JSON `payload`, then
/// send the completed value through [`DefaultInspector::post_message`].
#[derive(Clone, Debug, serde::Serialize)]
pub struct RegisteredMessageType {
	/// The stable name used in the message envelope's `type` field.
	#[serde(rename = "type")]
	pub message_type: &'static str,
	/// The JSON-oriented shape of the message envelope's `payload` field.
	#[serde(rename = "payload")]
	pub payload_shape: Value,
}

/// The `SerializableMessage` struct provides one source of truth for posting and describing an accepted protocol message.
pub(super) struct SerializableMessage {
	poster: Box<dyn MessagePoster>,
	payload_shape: Value,
}

/// The stable inspection-protocol name for an entity name replacement message.
pub const NAME_UPDATE_MESSAGE_TYPE: &str = "NameUpdate";
/// The stable inspection-protocol name for a transform replacement message.
pub const TRANSFORMATION_UPDATE_MESSAGE_TYPE: &str = "TransformationUpdate";
/// The stable inspection-protocol name for a camera settings replacement message.
pub const CAMERA_UPDATE_MESSAGE_TYPE: &str = "CameraUpdate";
/// The stable inspection-protocol names for the light settings replacement messages, one per light shape.
pub const POINT_LIGHT_UPDATE_MESSAGE_TYPE: &str = "PointLightUpdate";
pub const CONE_LIGHT_UPDATE_MESSAGE_TYPE: &str = "ConeLightUpdate";
pub const DIRECTIONAL_LIGHT_UPDATE_MESSAGE_TYPE: &str = "DirectionalLightUpdate";
/// The stable inspection-protocol name for a decal material replacement message.
pub const DECAL_UPDATE_MESSAGE_TYPE: &str = "DecalUpdate";
/// Names the message that gives an entity another mesh.
pub const MESH_UPDATE_MESSAGE_TYPE: &str = "MeshUpdate";
/// The stable inspection-protocol name for a terminal entity deletion.
pub const DELETE_MESSAGE_TYPE: &str = "Delete";
/// The alternate inspection-protocol name for a terminal entity deletion.
pub const DESTROY_MESSAGE_TYPE: &str = "Destroy";
/// The stable inspection-protocol name for an interaction with an element of a window's interface.
pub const UI_INTERACTION_MESSAGE_TYPE: &str = "UiInteraction";
/// The stable inspection-protocol name for a posted input action.
pub const TRIGGER_ACTION_MESSAGE_TYPE: &str = "TriggerAction";

impl DefaultInspector {
	/// Registers one reflected targeted message and its destination channel for protocol posting.
	///
	/// Create the channel's listeners before registration. The channel may belong to any scope on the shared message
	/// bus. An application registers its own messages, such as a debug command for its NPCs, on the inspector it
	/// shares, `GraphicsApplication::inspector`; every
	/// protocol adapter accepts them from then on.
	///
	/// # Panics
	///
	/// Panics when `message_type` is empty or already registered, because a client could not tell the messages apart.
	pub fn register_message<M>(&self, message_type: &'static str, channel: DefaultChannel<M>)
	where
		M: TargetedMessage + Clone + Send + Sync + 'static,
		M::Payload: Facet<'static>,
	{
		self.register_checked_message(message_type, channel, |_, _| Ok(()));
	}

	/// Registers `TriggerAction`, which posts a value to an input action as if a device had produced it, on `channel`,
	/// the channel the application reads [`ActionEvent`]s from.
	///
	/// A post must target an action created after the inspector, which [`Self::entities`] lists with its `action`
	/// property, and carry a value of the type the action takes. Any other post fails, so application code never
	/// reads a value of a type it didn't declare.
	#[expect(
		clippy::disallowed_types,
		reason = "The message bus keeps the check as a `'static` closure, and it reads the property tables the inspector keeps writing, so it shares the inspector's `Arc` of them"
	)]
	pub fn register_actions(&self, channel: DefaultChannel<ActionEvent>) {
		let properties = std::sync::Arc::clone(&self.properties);
		self.register_checked_message(TRIGGER_ACTION_MESSAGE_TYPE, channel, move |target, value: &input::Value| {
			let action = properties.get::<InspectedAction>("action", target).ok_or_else(|| {
				format!(
					"Inspector action trigger was rejected. The most likely cause is that handle {} isn't an input action created after the inspector started. Find the action's handle with `GET /entities?name=<action name>`.",
					target.id()
				)
			})?;
			let posted = Types::from(*value);
			if posted != action.r#type {
				return Err(format!(
					"Inspector action trigger was rejected. The most likely cause is that action {} takes {} values, not {}. Post a payload whose `type` is `{}`.",
					target.id(),
					action.r#type.tag(),
					posted.tag(),
					action.r#type.tag()
				));
			}
			Ok(())
		});
	}

	/// Registers `message_type` like [`Self::register_message`], refusing a post when `check` rejects its target and
	/// payload.
	fn register_checked_message<M>(
		&self,
		message_type: &'static str,
		channel: DefaultChannel<M>,
		check: impl Fn(Handle, &M::Payload) -> Result<(), String> + Clone + Send + Sync + 'static,
	) where
		M: TargetedMessage + Clone + Send + Sync + 'static,
		M::Payload: Facet<'static>,
	{
		let mut messages = self.serializable_messages.write();
		assert!(
			!message_type.is_empty() && !messages.contains_key(message_type),
			"Inspector message '{message_type}' could not be registered. The most likely cause is that its protocol type name is empty or already registered. Give each message type its own name."
		);

		let payload_shape = describe_json_shape(M::Payload::SHAPE);
		messages.insert(
			message_type,
			SerializableMessage {
				poster: Box::new(TypedMessagePoster {
					message_type,
					channel,
					check,
				}),
				payload_shape,
			},
		);
	}

	/// Returns registered protocol message types in stable name order.
	pub fn message_types(&self) -> Vec<RegisteredMessageType> {
		let mut types = self
			.serializable_messages
			.read()
			.iter()
			.map(|(&message_type, message)| RegisteredMessageType {
				message_type,
				payload_shape: message.payload_shape.clone(),
			})
			.collect::<Vec<_>>();
		types.sort_unstable_by_key(|message| message.message_type);
		types
	}

	/// Publishes one registered targeted world message from its JSON `payload` text.
	///
	/// Transports pass the payload exactly as received after parsing the message envelope.
	pub fn post_message(&self, message_type: &str, target: Handle, payload: &str) -> Result<(), String> {
		let poster = self.lookup_poster(message_type)?;
		poster.post(target, payload)
	}

	/// Validates and queues one registered targeted world message without blocking on message-bus backpressure.
	///
	/// Delivery occurs on the application's tick thread via [`Self::deliver_queued_messages`]. Returns an error
	/// immediately if validation fails or the bounded queue is full.
	pub fn queue_message(&self, message_type: &str, target: Handle, payload: &str) -> Result<(), String> {
		let poster = self.lookup_poster(message_type)?;
		let prepared = poster.prepare(target, payload)?;
		self.pending_messages.enqueue(prepared)
	}

	/// Publishes every message queued with [`Self::queue_message`] onto its destination channel.
	///
	/// The application calls this once per tick before user code.
	pub fn deliver_queued_messages(&self) {
		for post in self.pending_messages.drain() {
			post();
		}
	}

	fn lookup_poster(&self, message_type: &str) -> Result<Box<dyn MessagePoster>, String> {
		let messages = self.serializable_messages.read();
		messages
			.get(message_type)
			.map(|entry| entry.poster.clone_box())
			.ok_or_else(|| {
				format!(
					"Inspector message type is unsupported. The most likely cause is that '{message_type}' is not registered for inspector posting."
				)
			})
	}
}

#[cfg(test)]
mod tests {
	use std::sync::Arc;

	use math::Point;
	use serde_json::json;

	use super::*;
	use crate::{
		configuration::Configuration,
		core::Creator as _,
		core::metrics::Metrics,
		core::{
			factory::Factory,
			messaging::listener::{DefaultListener, Listener},
			messaging::message::{DeleteMessage, Message},
			messaging::message_bus::MessageBus,
			messaging::message_observer::MessageObserver,
		},
		gameplay::Name,
		input::{Action, ActionEvent, SeatHandle, Types, Value as InputValue},
		inspector::DefaultInspector,
		simulation::space::{Transform, TransformationUpdate},
	};

	/// Creates an inspector whose transform route already has a listener.
	fn test_inspector() -> (
		DefaultInspector,
		crate::core::messaging::listener::DefaultListener<TransformationUpdate>,
	) {
		let message_bus = MessageBus::default();
		message_bus.observe().expect("attach test message observer");
		let messages = message_bus.new_scope("inspector-test-world");
		let transforms = messages.channel();
		let listener = transforms.listener();

		let inspector = DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			messages,
			Arc::new(Metrics::new()),
		);
		inspector.register_message(TRANSFORMATION_UPDATE_MESSAGE_TYPE, transforms);

		(inspector, listener)
	}

	/// Creates an inspector with both terminal protocol names on the canonical deletion route.
	fn deletion_inspector() -> (
		DefaultInspector,
		DefaultListener<DeleteMessage>,
		Factory<String>,
		MessageObserver,
	) {
		let message_bus = MessageBus::default();
		let observer = message_bus.observe().expect("attach test message observer");
		let messages = message_bus.new_scope("deletion-inspector-test-world");
		let deletions = messages.channel::<DeleteMessage>();
		let listener = deletions.listener();
		let entities = messages.factory::<String>();
		let inspector = DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			messages,
			Arc::new(Metrics::new()),
		);
		for message_type in [DELETE_MESSAGE_TYPE, DESTROY_MESSAGE_TYPE] {
			inspector.register_message(message_type, deletions.clone());
		}

		(inspector, listener, entities, observer)
	}

	#[test]
	fn invalid_deletion_payloads_neither_publish_nor_retire_the_target() {
		let (inspector, mut deletions, entities, observer) = deletion_inspector();
		let target = entities.create("preserved-target".to_string());

		let error = inspector
			.post_message(DELETE_MESSAGE_TYPE, target, "{}")
			.expect_err("reject non-unit deletion payload");

		assert!(error.contains("requires JSON null for its reflected unit shape"));
		assert!(deletions.read().is_none());
		assert!(observer.entity(target).is_some());
	}

	#[test]
	fn malformed_transform_payloads_do_not_publish() {
		let (inspector, mut transforms) = test_inspector();
		let target = crate::core::standalone::factory().create(());
		for (payload, expected_error) in [
			(
				json!({ "position": [1.0, 2.0, 3.0], "rotation": [0.0, 0.0, 0.0, 1.0] }),
				"payload does not match its reflected shape",
			),
			(
				json!({
					"position": [1.0, 2.0, 3.0],
					"scale": [1.0, 1.0, 1.0],
					"orientation": [0.0, 0.0, 0.0, 0.0]
				}),
				"zero-length quaternion",
			),
		] {
			let error = inspector
				.post_message(TRANSFORMATION_UPDATE_MESSAGE_TYPE, target, &payload.to_string())
				.expect_err("reject malformed transform payload");
			assert!(error.contains(expected_error));
			assert!(transforms.read().is_none());
		}
	}

	#[test]
	fn interactions_name_their_element_by_a_path_of_names_indices_and_items() {
		use crate::ui::{ElementPath, Interaction, PathStep, UiInteraction};

		let bus = MessageBus::default();
		let messages = bus.new_scope("interaction-inspector-test");
		let interactions = messages.channel::<UiInteraction>();
		let mut listener = interactions.listener();
		let inspector = DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			messages,
			Arc::new(Metrics::new()),
		);
		inspector.register_message(UI_INTERACTION_MESSAGE_TYPE, interactions);
		let window = crate::core::standalone::factory().create(());
		let mut post = |payload: Value| {
			inspector.post_message(UI_INTERACTION_MESSAGE_TYPE, window, &payload.to_string())?;
			Ok::<_, String>(listener.read().expect("the interaction is published"))
		};

		let posted = post(json!({ "Click": { "element": ["list", ["row", 3], { "item": 2 }] } })).unwrap();
		assert_eq!(posted.window(), window);
		let path = vec![
			PathStep::Name("list".into()),
			PathStep::Indexed("row".into(), 3),
			PathStep::Item { item: 2 },
		];
		assert_eq!(posted.into_interaction(), Interaction::Click { element: ElementPath(path) });
		post(json!({ "Press": { "key": "Enter" } })).unwrap();

		for refused in [
			json!({ "Click": { "element": "list" } }),
			json!({ "Click": { "element": [{ "itm": 3 }] } }),
			json!({ "Click": {} }),
			json!({ "Clik": { "element": ["list"] } }),
			json!({ "Press": { "key": "F5" } }),
		] {
			assert!(post(refused.clone()).is_err(), "{refused}");
		}
	}

	#[test]
	fn transform_payloads_take_the_identity_for_missing_fields() {
		let (inspector, mut transforms) = test_inspector();
		let target = crate::core::standalone::factory().create(());

		inspector
			.post_message(
				TRANSFORMATION_UPDATE_MESSAGE_TYPE,
				target,
				r#"{ "position": [1.0, 2.0, 3.0] }"#,
			)
			.expect("accept a transform payload that names only its position");

		let update = transforms.read().expect("the transform is published");
		assert_eq!(update.data(), &Transform::from_position(Point::new(1.0, 2.0, 3.0)));
	}

	/// The `ReflectedPayload` struct provides an arbitrary reflected test payload.
	#[derive(Clone, Debug, PartialEq, facet::Facet)]
	#[facet(deny_unknown_fields)]
	struct ReflectedPayload {
		name: String,
		weight: u32,
	}

	/// The `ReflectedTestMessage` struct verifies generic reflected-payload message registration.
	#[derive(Clone, Debug, PartialEq)]
	struct ReflectedTestMessage {
		target: Handle,
		payload: ReflectedPayload,
	}

	impl Message for ReflectedTestMessage {}

	impl TargetedMessage for ReflectedTestMessage {
		type Payload = ReflectedPayload;

		fn from_handle_and_payload(target: Handle, payload: Self::Payload) -> Self {
			Self { target, payload }
		}
	}

	#[test]
	fn any_targeted_message_with_a_reflected_payload_can_be_registered_and_posted() {
		let message_bus = MessageBus::default();
		message_bus.observe().expect("attach test message observer");
		let inspector_messages = message_bus.new_scope("reflected-message-test-inspector");
		let destination_messages = message_bus.new_scope("reflected-message-test-destination");
		let reflected_messages = destination_messages.channel::<ReflectedTestMessage>();
		let mut listener = reflected_messages.listener();
		let inspector = DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			inspector_messages,
			Arc::new(Metrics::new()),
		);
		inspector.register_message("ReflectedTestMessage", reflected_messages);
		let types = inspector.message_types();
		assert_eq!(types.len(), 1);
		assert_eq!(types[0].message_type, "ReflectedTestMessage");
		assert_eq!(
			types[0].payload_shape,
			json!({
				"type": "object",
				"fields": [
					{
						"name": "name",
						"required": true,
						"flattened": false,
						"shape": { "type": "string" }
					},
					{
						"name": "weight",
						"required": true,
						"flattened": false,
						"shape": { "type": "integer", "format": "u32" }
					}
				],
				"additional_fields": false
			})
		);
		let target = crate::core::standalone::factory().create(());

		inspector
			.post_message(
				"ReflectedTestMessage",
				target,
				&serde_json::json!({ "name": "crate", "weight": 7 }).to_string(),
			)
			.expect("post reflected test message");

		assert_eq!(
			listener.read(),
			Some(ReflectedTestMessage {
				target,
				payload: ReflectedPayload {
					name: "crate".to_string(),
					weight: 7,
				},
			})
		);
	}

	/// Creates an inspector with `TriggerAction` registered, a `Float` action named `Throttle` created after it, and a
	/// listener on the channel actions publish on.
	fn action_inspector() -> (DefaultInspector, Handle, DefaultListener<ActionEvent>) {
		let message_bus = MessageBus::default();
		message_bus.observe().expect("attach test message observer");
		let world = message_bus.new_scope("action-inspector-test");
		let action_events = message_bus.new_scope("action-event-test").channel::<ActionEvent>();
		let listener = action_events.listener();
		let inspector = DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			world.clone(),
			Arc::new(Metrics::new()),
		);
		inspector.register_actions(action_events);
		let action: Handle = world
			.create(Action::new("Throttle", &[], Types::Float))
			.with(Name::new("Throttle"))
			.handle();
		(inspector, action, listener)
	}

	#[test]
	fn reflected_action_values_publish_canonical_action_events() {
		let (inspector, action, mut listener) = action_inspector();

		inspector
			.post_message(
				TRIGGER_ACTION_MESSAGE_TYPE,
				action,
				&json!({ "type": "Float", "value": 1.0 }).to_string(),
			)
			.expect("post reflected action event");

		let event = listener.read().expect("posted action event");
		assert_eq!(event.seat_handle(), SeatHandle::stub());
		assert_eq!(event.handle(), action);
		assert_eq!(event.value(), InputValue::Float(1.0));
	}

	#[test]
	fn action_triggers_of_another_type_or_target_are_refused_and_never_reach_the_application() {
		let (inspector, action, mut listener) = action_inspector();
		let not_an_action = crate::core::standalone::factory().create(());

		let mistyped = inspector.post_message(
			TRIGGER_ACTION_MESSAGE_TYPE,
			action,
			&json!({ "type": "Boolean", "value": true }).to_string(),
		);
		let untargeted = inspector.post_message(
			TRIGGER_ACTION_MESSAGE_TYPE,
			not_an_action,
			&json!({ "type": "Float", "value": 1.0 }).to_string(),
		);

		let error = mistyped.expect_err("a Boolean posted to a Float action is refused");
		assert!(error.contains("takes Float values, not Boolean"), "{error}");
		assert!(untargeted.is_err(), "a handle that is no action is refused");
		assert!(listener.read().is_none(), "a refused post publishes nothing");
	}

	#[test]
	fn entity_queries_list_actions_by_name_with_the_type_they_take() {
		let (inspector, action, _listener) = action_inspector();

		let actions = inspector.entities(None, Some("Throttle"));

		assert_eq!(actions.iter().map(|entity| entity.handle()).collect::<Vec<_>>(), [action]);
		assert_eq!(actions[0].property("action"), Some(&json!({ "type": "Float" })));
	}

	#[test]
	fn action_triggers_reject_zero_length_quaternions_and_normalize_large_circles() {
		let message_bus = MessageBus::default();
		message_bus.observe().expect("attach test message observer");
		let world = message_bus.new_scope("action-validation-test");
		let action_events = message_bus.new_scope("action-validation-events").channel::<ActionEvent>();
		let mut listener = action_events.listener();
		let inspector = DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			world.clone(),
			Arc::new(Metrics::new()),
		);
		inspector.register_actions(action_events);
		let quat_action: Handle = world
			.create(Action::new("Aim", &[], Types::Quaternion))
			.with(Name::new("Aim"))
			.handle();
		let stick_action: Handle = world
			.create(Action::new("Move", &[], Types::Circle))
			.with(Name::new("Move"))
			.handle();

		assert!(
			inspector
				.post_message(
					TRIGGER_ACTION_MESSAGE_TYPE,
					quat_action,
					r#"{ "type": "Quaternion", "value": [0.0, 0.0, 0.0, 0.0] }"#,
				)
				.is_err()
		);
		assert!(listener.read().is_none());

		inspector
			.post_message(
				TRIGGER_ACTION_MESSAGE_TYPE,
				stick_action,
				r#"{ "type": "Circle", "value": [1e20, 0.0] }"#,
			)
			.expect("large finite circle normalizes to unit length");
		assert_eq!(
			listener.read().expect("stick action event").value(),
			InputValue::Circle(crate::input::Circle::new(1.0, 0.0))
		);
	}

	#[test]
	fn post_message_releases_registry_lock_before_blocking_channel_send() {
		use crate::core::messaging::message_bus::{CHUNK_BYTES, MessageBusConfig};

		let bus = MessageBus::new(MessageBusConfig {
			capacity: 2 * CHUNK_BYTES,
			ticks: false,
			observed: true,
		})
		.expect("small pool bus");
		let scope = bus.new_scope("post-lock-order-test");
		let channel = scope.channel::<ReflectedTestMessage>();
		let mut listener = channel.listener();
		let other_channel = scope.channel::<DeleteMessage>();

		let inspector = Arc::new(DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			scope,
			Arc::new(Metrics::new()),
		));
		inspector.register_message("ReflectedTestMessage", channel.clone());

		// Fill both chunks so the next post blocks on pool backpressure.
		let target = crate::core::standalone::factory().create(());
		let mut filled = 0usize;
		while bus.topics().iter().find(|t| t.message_type.contains("ReflectedTestMessage")).map_or(0, |t| t.chunks) < 2 {
			channel.send(ReflectedTestMessage {
				target,
				payload: ReflectedPayload {
					name: "fill".to_string(),
					weight: filled as u32,
				},
			});
			filled += 1;
		}
		// `filled` is `slots_per_chunk + 1` (chunk 0 full plus slot 0 of chunk 1), so `filled - 2` slots remain.
		let remaining_slots = filled - 2;
		for index in 0..remaining_slots {
			channel.send(ReflectedTestMessage {
				target,
				payload: ReflectedPayload {
					name: "fill2".to_string(),
					weight: index as u32,
				},
			});
		}

		let poster_inspector = Arc::clone(&inspector);
		let poster = std::thread::spawn(move || {
			poster_inspector.post_message(
				"ReflectedTestMessage",
				target,
				r#"{ "name": "blocked", "weight": 99 }"#,
			)
		});

		let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
		while bus.pool().waits == 0 {
			assert!(std::time::Instant::now() < deadline, "post_message did not hit pool wait");
			std::thread::yield_now();
		}

		// While `post_message` is blocked inside `channel.send`, registering a new message must not deadlock.
		inspector.register_message(DELETE_MESSAGE_TYPE, other_channel);

		// Drain the listener to release chunk 0 and unblock the poster.
		let mut received_blocked = false;
		while let Some(message) = listener.read() {
			if message.payload.name == "blocked" && message.payload.weight == 99 {
				received_blocked = true;
			}
		}
		poster.join().expect("poster thread").expect("post succeeded");
		if !received_blocked {
			while let Some(message) = listener.read() {
				if message.payload.name == "blocked" && message.payload.weight == 99 {
					received_blocked = true;
				}
			}
		}
		assert!(received_blocked);
	}
}
