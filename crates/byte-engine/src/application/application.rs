//! The minimal process configuration shared by higher-level runtimes.
//!
//! Compose [`BaseApplication`] into a new top-level runtime to reuse parameter
//! precedence, logging setup, the application message bus, and lifecycle
//! events, where Ctrl-C posts [`Events::Close`]. `GraphicsApplication` is the
//! main headed example of that composition; a headless server can run its own
//! loop until [`BaseApplication::next_event`] returns `Close`.

#![expect(
	clippy::disallowed_types,
	reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
)]

use std::sync::Arc;

use crate::{
	core::execution::thread::Events,
	core::metrics::{Metrics, MetricsLayer},
	core::{
		messaging::channel::{Channel, DefaultChannel},
		messaging::listener::{DefaultListener, Listener},
		messaging::message_bus::{MessageBus, MessageBusConfig, MessageScope},
	},
};

/// The [`BaseApplication`] struct provides shared process configuration and
/// frame-local storage for application implementations.
///
/// Embed it in a specialized application rather than using it as a complete game
/// loop. `GraphicsApplication` uses the established headed composition pattern.
pub struct BaseApplication {
	name: String,
	parameters: Vec<Parameter>,
	/// Per-frame scratch memory, which only rendering and UI frames use.
	#[cfg(feature = "headed")]
	pub(crate) frame_allocator: bumpalo::Bump,
	/// Shared through `Arc` with the global `tracing` subscriber's [`MetricsLayer`], which `tracing` requires to be
	/// `'static`, and with the renderer and the inspector, which record into it and serve it.
	metrics: Arc<Metrics>,
	message_bus: MessageBus,
	/// The application scope of `message_bus`.
	messages: MessageScope,
	events: DefaultChannel<Events>,
	/// The loop owner's subscription to `events`, opened with the channel so no close request goes unheard.
	event_listener: DefaultListener<Events>,
}

impl BaseApplication {
	/// Creates the process configuration with the specified name and configuration parameters.
	///
	/// Parameters may be overridden by the project's `config.json`, then by the settings the user saved in the
	/// [editor](/docs/reference/editor/state), then by `RUST_LOG` and `BE_*` environment variables, and then by
	/// `--name=value` command-line arguments, as [`layer_parameters`] describes. See
	/// [`parameters_from_json`](resource_management::parameters::parameters_from_json) for the file's format.
	/// Applications are singletons: this also installs the process logger and the `tracing` subscriber that feeds span
	/// times into [`Self::metrics`].
	///
	/// # Configuration
	/// - `log.level`: Sets the logger's filter, in `RUST_LOG` syntax: a level such as `debug`, or directives such as
	///   `info,byte_engine::simulation::physics=trace`. `RUST_LOG` sets it too. Without it only errors print.
	/// - `trace`: Prints every `tracing` event at `DEBUG` or less verbose levels to standard output, and every span as
	///   it closes, with how long it took.
	///
	/// With the `tracy` Cargo feature, spans and logs also stream to a connected Tracy profiler.
	pub fn new(name: &str, parameters: &[Parameter]) -> BaseApplication {
		// A file that exists but cannot be read or parsed stops startup, so a typo does not silently drop settings.
		let configuration = read_configuration_file(&resolve_application_path(None, CONFIGURATION_FILE_NAME))
			.unwrap_or_else(|error| panic!("{error}"));
		// An unreadable editor file only loses preferences, so it doesn't stop startup. The editor warns about it, since
		// the logger isn't installed yet.
		#[cfg(feature = "headed")]
		let saved = PersistentState::read(&PersistentState::path())
			.unwrap_or_default()
			.parameters();
		#[cfg(not(feature = "headed"))]
		let saved = Vec::new();
		// BELD layers `config.json` and the environment the same way. Its own arguments are commands, and the editor's
		// settings don't change a bake.
		let parameters = layer_saved_parameters(
			parameters,
			configuration,
			&saved,
			std::env::vars().collect(),
			std::env::args().collect(),
		);
		// Every system that writes a cache reads one absolute path, resolved here once.
		let cache = cache_directory(name, parameters.get_parameter("cache.path"));
		let parameters = resolve_cache_parameters(parameters, &cache);

		let metrics = Arc::new(Metrics::new());
		let trace = trace_enabled(&parameters);
		install_subscriber(
			Arc::clone(&metrics),
			trace,
			parameters.get_parameter("log.level").map(Parameter::value),
		);

		let message_bus = MessageBus::new(message_bus_config(&parameters)).unwrap_or_else(|error| panic!("{error}"));
		// Observation, which the inspector reads, has to start before the first route below is registered.
		message_bus.observe().unwrap_or_else(|error| panic!("{error}"));
		let messages = message_bus.new_scope("application");
		let events = messages.channel();
		// Subscribe before Ctrl-C can post, so a close request that comes early is not lost.
		let event_listener = events.listener();
		install_close_handler(&events);

		let application = BaseApplication {
			name: String::from(name),
			parameters,
			#[cfg(feature = "headed")]
			frame_allocator: bumpalo::Bump::with_capacity(1024 * 1024 * 32), // TODO: take this from parameters
			metrics,
			message_bus,
			messages,
			events,
			event_listener,
		};

		info!("Byte-Engine");
		if !saved.is_empty() && application.get_parameter("unattended").is_none() {
			info!(
				"Settings saved in the editor replace `config.json`: {}.",
				saved.iter().map(Parameter::name).collect::<Vec<_>>().join(", ")
			);
		}
		info!(
			"Initializing \x1b[4m{}\x1b[24m application with parameters: {}.",
			name,
			application
				.parameters
				.iter()
				.map(|p| format!("{}={}", p.name(), p.value()))
				.collect::<Vec<String>>()
				.join(", ")
		);

		trace!("Initialized base Byte-Engine application!");

		application
	}

	/// Returns the name of the application.
	pub fn get_name(&self) -> &str {
		&self.name
	}

	/// Returns the per-tick performance samples every `tracing` span of the process reports into.
	///
	/// Register GPU or custom metrics on it with [`Metrics::register`]; the runtime that owns the tick calls
	/// [`Metrics::end_tick`].
	pub fn metrics(&self) -> &Arc<Metrics> {
		&self.metrics
	}

	/// Returns the application message scope, where application-wide routes such as window events live.
	///
	/// Next, call [`MessageScope::channel`] or [`MessageScope::factory`] to add an application-defined route.
	pub fn messages(&self) -> &MessageScope {
		&self.messages
	}

	/// Returns the shared fixed-storage message bus for diagnostics and new scopes.
	///
	/// Next, call [`MessageBus::new_scope`] to isolate routes owned by another subsystem, such as a world.
	pub fn message_bus(&self) -> &MessageBus {
		&self.message_bus
	}

	/// Returns the channel of application lifecycle events. Ctrl-C and tools post [`Events::Close`] here, and
	/// worker threads subscribe to it to learn when to stop.
	pub fn events(&self) -> &DefaultChannel<Events> {
		&self.events
	}

	/// Reads the next lifecycle event for the runtime that owns the loop, which stops on [`Events::Close`].
	pub fn next_event(&mut self) -> Option<Events> {
		self.event_listener.read()
	}

	/// Returns the resolved startup parameters after code, environment, and command-line precedence.
	///
	/// Next, hand a system its subtree with [`Parameters::scope`].
	pub fn parameters(&self) -> &[Parameter] {
		&self.parameters
	}
}

impl Parameters for BaseApplication {
	fn get_parameter(&self, name: &str) -> Option<&Parameter> {
		self.parameters.get_parameter(name)
	}
}

/// Returns whether the `trace` parameter enables tracing (`--trace` or `--trace=true`, not `--trace=false`).
fn trace_enabled(parameters: &[Parameter]) -> bool {
	parameters
		.get_parameter("trace")
		.is_some_and(|parameter| parameter.value().is_empty() || parameter.as_bool_simple())
}

/// Sizes the application's message storage from the `messages.capacity` parameter.
fn message_bus_config(parameters: &[Parameter]) -> MessageBusConfig {
	let capacity = parameters
		.get_parameter("messages.capacity")
		.map_or(MessageBusConfig::default().capacity, |parameter| {
			parameter.parse::<usize>().unwrap_or_else(|error| panic!("{error}"))
		});
	MessageBusConfig::new(capacity)
}

/// Makes Ctrl-C post [`Events::Close`] on `events`, so the runtime closes as if a window or tool asked it to.
///
/// A process has one interrupt handler. When another library, or an earlier application in the same process,
/// installed it first, Ctrl-C keeps doing what that handler does, and the engine says so.
fn install_close_handler(events: &DefaultChannel<Events>) {
	let events = events.clone();
	if let Err(error) = ctrlc::set_handler(move || events.send(Events::Close)) {
		log::warn!(
			"Ctrl-C will not close the application. The most likely cause is that another library or application in this process already installed the interrupt handler: {error}"
		);
	}
}

/// Installs the process logger with `log_filter` and the global `tracing` subscriber, so span times reach `metrics`.
///
/// `log_filter` is the resolved `log.level`, which already accounts for `RUST_LOG`, so the logger does not read it.
/// `log` and `tracing` allow one global collector each per process. When another one was installed first, the engine
/// keeps running without CPU metrics and says so.
fn install_subscriber(metrics: Arc<Metrics>, trace: bool, log_filter: Option<&str>) {
	use tracing_subscriber::{Layer as _, layer::SubscriberExt as _};

	let subscriber = tracing_subscriber::registry()
		// Filtered on its own, so the events it has no use for still reach the layers below.
		.with(MetricsLayer::new(metrics).with_filter(tracing_subscriber::filter::filter_fn(MetricsLayer::tracks)))
		.with(trace.then(|| {
			tracing_subscriber::fmt::layer()
				// Without span events the layer prints only events, and the engine reports its work as spans.
				.with_span_events(tracing_subscriber::fmt::format::FmtSpan::CLOSE)
				.with_filter(tracing_subscriber::filter::LevelFilter::DEBUG)
		}));

	#[cfg(feature = "tracy")]
	let subscriber = subscriber.with(tracing_tracy::TracyLayer::default());

	let mut logger = env_logger::Builder::new();
	if let Some(log_filter) = log_filter {
		logger.parse_filters(log_filter);
	}
	if let Ok(write_style) = std::env::var("RUST_LOG_STYLE") {
		logger.parse_write_style(&write_style);
	}

	let logger_installed = {
		#[cfg(feature = "tracy")]
		{
			// Bridge `log` records into `tracing` so the Tracy layer receives engine logs too. The bridge takes one
			// level for every module, so it keeps the most verbose level among the filter's directives.
			tracing_log::LogTracer::builder()
				.with_max_level(logger.build().filter())
				.init()
				.is_ok()
		}
		#[cfg(not(feature = "tracy"))]
		{
			let logger = logger.build();
			let max_level = logger.filter();
			log::set_boxed_logger(Box::new(EngineLogger(logger)))
				.map(|()| log::set_max_level(max_level))
				.is_ok()
		}
	};

	if tracing::subscriber::set_global_default(subscriber).is_err() {
		log::warn!(
			"Byte-Engine could not install its tracing subscriber, so the inspector reports no CPU metrics. The most likely cause is that the application installed another tracing subscriber before creating the application."
		);
	}
	if !logger_installed {
		log::warn!(
			"Byte-Engine could not install its logger. The most likely cause is that the application installed another logger before creating the application."
		);
	}
}

/// The `EngineLogger` struct keeps every log record for in-process tools, such as the editor's toasts, and holds them
/// back from standard error while the [console](crate::inspector::console) owns the terminal, where writing them would
/// draw over its screen.
#[cfg(not(feature = "tracy"))]
struct EngineLogger(env_logger::Logger);

#[cfg(not(feature = "tracy"))]
impl log::Log for EngineLogger {
	fn enabled(&self, metadata: &log::Metadata) -> bool {
		self.0.enabled(metadata)
	}

	fn log(&self, record: &log::Record) {
		if !self.0.matches(record) {
			return;
		}
		// Every record is kept for in-process tools; standard error gets it too unless the console owns the terminal.
		crate::core::log_capture::push_record(record);
		if !crate::core::log_capture::is_active() {
			self.0.log(record);
		}
	}

	fn flush(&self) {
		self.0.flush();
	}
}

/// Layers the settings `saved` in the editor between `configuration` and the environment, as [`layer_parameters`] does
/// the other sources. An `unattended` run leaves them out, so a benchmark or screenshot doesn't depend on what someone
/// last looked at in the editor.
fn layer_saved_parameters(
	defaults: &[Parameter],
	mut configuration: Vec<Parameter>,
	saved: &[Parameter],
	environment: Vec<(String, String)>,
	arguments: Vec<String>,
) -> Vec<Parameter> {
	let parameters = layer_parameters(defaults, configuration.clone(), environment.clone(), arguments.clone());
	if saved.is_empty() || parameters.get_parameter("unattended").is_some() {
		return parameters;
	}
	// Of two entries with one name, the later wins.
	configuration.extend_from_slice(saved);
	layer_parameters(defaults, configuration, environment, arguments)
}

use log::{info, trace};
use resource_management::parameters::CONFIGURATION_FILE_NAME;
use resource_management::parameters::Parameters;
use resource_management::parameters::layer_parameters;
use resource_management::parameters::read_configuration_file;

use super::Parameter;
use crate::configuration::{cache_directory, resolve_application_path, resolve_cache_parameters};
#[cfg(feature = "headed")]
use crate::editor::persistence::PersistentState;

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn saved_settings_replace_configuration_but_not_the_environment_or_arguments() {
		let one = |name: &str| vec![Parameter::new(name, "configuration")];
		let saved = [Parameter::new("physics.debug", "saved")];
		let environment = || vec![("BE_PHYSICS__DEBUG".to_owned(), "environment".to_owned())];
		let value = |environment, arguments: &[&str]| {
			let arguments = arguments.iter().map(|argument| (*argument).to_owned()).collect();
			let layered = layer_saved_parameters(&[], one("physics.debug"), &saved, environment, arguments);
			layered.get_parameter("physics.debug").unwrap().value().to_owned()
		};
		assert_eq!(value(Vec::new(), &[]), "saved");
		assert_eq!(value(environment(), &[]), "environment");
		assert_eq!(value(environment(), &["--physics.debug=argument"]), "argument");
		assert_eq!(value(Vec::new(), &["--unattended=30"]), "configuration");
	}

	#[test]
	fn trace_parameter_respects_explicit_false_and_bare_flag() {
		assert!(!trace_enabled(&[]));
		assert!(trace_enabled(&[Parameter::new("trace", "")]));
		assert!(trace_enabled(&[Parameter::new("trace", "true")]));
		assert!(trace_enabled(&[Parameter::new("trace", "1")]));
		assert!(!trace_enabled(&[Parameter::new("trace", "false")]));
		assert!(!trace_enabled(&[Parameter::new("trace", "FALSE")]));
		assert!(!trace_enabled(&[Parameter::new("trace", "0")]));
		assert!(!trace_enabled(&[Parameter::new("trace", "invalid")]));
	}
}
