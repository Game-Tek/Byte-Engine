#![cfg_attr(
	test,
	expect(
		clippy::disallowed_types,
		reason = "Not given one owner yet; see \"Give the remaining shared state one owner\" in todo.md"
	)
)]
use std::{
	io::{self, Write as _},
	net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener},
	time::Duration,
};

use oxhttp::{
	ListeningServer, Server,
	model::{
		Body, HeaderValue, Method, Request, Response, StatusCode,
		header::{
			ACCESS_CONTROL_ALLOW_HEADERS, ACCESS_CONTROL_ALLOW_METHODS, ACCESS_CONTROL_ALLOW_ORIGIN,
			ACCESS_CONTROL_EXPOSE_HEADERS, ACCESS_CONTROL_MAX_AGE, CONNECTION, VARY,
		},
	},
};
use resource_management::parameters::Parameters;
use serde::{Deserialize, Serialize};

use crate::{
	configuration::ConfigurationValue,
	core::{EntityHandle, execution::waker::LoopWaker, handle::Handle},
	inspector::{
		DebugCameraCommand, DefaultInspector, EventCursor, EventFilter, EventWaitError, LevelSubmitError, MAX_EVENT_WAIT,
		MAX_SCREENSHOT_CAPTURES, QuerySubmitError, ScreenshotError, ScreenshotFormat, ScreenshotSelection,
		ScreenshotSubmitError,
	},
	rendering::{Camera, renderer::ScreenshotCapture},
	simulation::space::Transform,
};

const SCREENSHOT_TIMEOUT: Duration = Duration::from_secs(5);
/// Spatial query (screen pick / physics raycast) timeout.
const QUERY_TIMEOUT: Duration = Duration::from_secs(5);
/// Level spawn timeout (longer than screenshots because prefabs may load from the store first).
const LEVEL_TIMEOUT: Duration = Duration::from_secs(30);
/// Maximum body size accepted by JSON `POST` routes (`/messages`, `/configuration`, `/screenshots`).
const MAX_JSON_BODY_BYTES: u64 = 1024 * 1024;
/// Maximum body size accepted by `POST /levels`.
const MAX_LEVEL_BODY_BYTES: u64 = 4 * 1024 * 1024;
/// Maximum byte length of a configuration parameter name submitted over HTTP.
const MAX_CONFIGURATION_PARAMETER_LEN: usize = 256;
/// Maximum byte length of a text configuration value submitted over HTTP.
const MAX_CONFIGURATION_TEXT_VALUE_LEN: usize = 4096;

/// HTTP transport over a shared [`DefaultInspector`] exposing entities, messages ([`DefaultInspector::register_message`], [`Transform`](crate::simulation::space::Transform), [`Value`](crate::input::Value)), configuration, screenshots, metrics, assets, levels, and event streaming.
/// See the [inspector reference](/docs/reference/inspector) for endpoint schemas and limits.
pub struct HttpInspectorServer {
	_server: ListeningServer,
}

/// Default inspector port unless `inspector.port` overrides it or it is already in use.
pub const DEFAULT_PORT: u16 = 6680;

/// Default loopback bind addresses so only the local machine can reach the unauthenticated inspector.
const LOOPBACK: [IpAddr; 2] = [IpAddr::V4(Ipv4Addr::LOCALHOST), IpAddr::V6(Ipv6Addr::LOCALHOST)];

impl HttpInspectorServer {
	/// Starts the HTTP inspector using `inspector.address` (default loopback; warns if remote) and `inspector.port` (default [`DEFAULT_PORT`] with OS fallback).
	pub fn new(inspector: EntityHandle<DefaultInspector>, waker: LoopWaker, parameters: impl Parameters) -> Self {
		let address: Option<IpAddr> = parameters
			.get_parameter("address")
			.map(|address| address.parse().unwrap_or_else(|error| panic!("{error}")));
		let addresses = match &address {
			Some(address) => std::slice::from_ref(address),
			None => &LOOPBACK,
		};
		if let Some(address) = addresses.iter().find(|address| !address.is_loopback()) {
			log::warn!(
				"HTTP inspector serves on {address}, which other machines can reach. The inspector has no authentication, so anyone who reaches it can read the application, send it messages, or close it. Leave `inspector.address` unset to serve only this machine."
			);
		}
		let port = match parameters.get_parameter("port") {
			Some(port) => port.parse().unwrap_or_else(|error| panic!("{error}")),
			None => free_port(addresses, DEFAULT_PORT).unwrap_or_else(|error| {
				panic!(
					"HTTP inspector could not find a free port. The most likely cause is that no network interface has the inspector's address, or it does not accept listeners: {error}"
				)
			}),
		};
		Self::spawn(inspector, waker, addresses.iter().map(|&address| SocketAddr::new(address, port)))
		.unwrap_or_else(|error| {
			panic!(
				"HTTP inspector could not start. The most likely cause is that port {port} is already in use, for example by another running application; give one of them a different `inspector.port`: {error}"
			)
		})
	}

	/// Starts the inspector on each requested socket address.
	fn spawn(
		inspector: EntityHandle<DefaultInspector>,
		waker: LoopWaker,
		addresses: impl IntoIterator<Item = SocketAddr>,
	) -> io::Result<Self> {
		let mut server = Server::new(move |request| {
			// Don't wake an idle loop for passive `/events` waits or CORS preflight requests.
			let passive = request.method() == Method::OPTIONS
				|| (request.method() == Method::GET && request.uri().path() == "/events");
			let response = handle_request(&inspector, &waker, request);
			// A request is input to the application, like a window event, so an idle loop runs after it.
			if !passive
				&& !matches!(
					response.status(),
					StatusCode::FORBIDDEN | StatusCode::PAYLOAD_TOO_LARGE | StatusCode::UNSUPPORTED_MEDIA_TYPE
				) {
				waker.wake();
			}
			response
		});

		for address in addresses {
			server = server.bind(address);
		}
		server = server.with_global_timeout(Duration::from_secs(10));
		server = server.with_max_concurrent_connections(8);

		let server = server.spawn()?;

		Ok(Self { _server: server })
	}
}

/// Probes `preferred` across all `addresses` (falling back to an OS-picked port) before binding so partial binds don't leak.
fn free_port(addresses: &[IpAddr], preferred: u16) -> io::Result<u16> {
	// Port 0 lets the system pick for the first address; the later addresses then probe that same port.
	let bind_all = |port| {
		addresses.iter().try_fold(port, |port, &address| {
			TcpListener::bind((address, port))?.local_addr().map(|a| a.port())
		})
	};
	bind_all(preferred).or_else(|_| {
		// The system picks a port that is free on the first address only, so pick again while a later one uses it.
		let port = (0..8).fold(bind_all(0), |port, _| port.or_else(|_| bind_all(0)))?;
		log::warn!("HTTP inspector port {preferred} is in use, so the inspector serves on port {port} instead.");
		Ok(port)
	})
}

/// Answers one inspector request.
fn handle_request(inspector: &DefaultInspector, waker: &LoopWaker, request: &mut Request<Body>) -> Response<Body> {
	if let Some(refusal) = check_loopback_request(request) {
		abort_request_body(request);
		return refusal;
	}
	let loopback_origin = request
		.headers()
		.get("origin")
		.and_then(|value| value.to_str().ok())
		.filter(|origin| is_loopback_origin(origin))
		.map(str::to_owned);
	if request.method() == Method::OPTIONS {
		let mut res = response(StatusCode::NO_CONTENT, Body::empty());
		if let Some(origin) = loopback_origin {
			apply_cors_headers(&mut res, &origin, true);
		}
		return res;
	}
	let mut res = match (request.method(), request.uri().path()) {
		(&Method::GET, "/screenshots") => screenshot_response(inspector, waker, request.uri().query()),
		(&Method::POST, "/screenshots") => screenshots_response(inspector, waker, request),
		(&Method::GET, "/messages") => messages_response(inspector),
		(&Method::GET, "/messages/types") => message_types_response(inspector),
		(&Method::POST, "/messages") => message_response(inspector, request),
		(&Method::GET, "/configuration") => json_response(&inspector.configuration_events()),
		(&Method::GET, "/configuration/parameters") => json_response(&inspector.configuration_parameters()),
		(&Method::POST, "/configuration") => configuration_response(inspector, request),
		#[cfg(feature = "headed")]
		(&Method::GET, "/debug-views") => json_response(&inspector.debug_views()),
		(&Method::GET, "/streams") => streams_response(inspector),
		(&Method::GET, "/metrics") => metrics_response(inspector, request.uri().query()),
		(&Method::GET, "/metrics/frames") => metrics_frames_response(inspector, request.uri().query()),
		(&Method::GET, "/entities") => entities_response(inspector, request.uri().query()),
		(&Method::POST, "/levels") => level_response(inspector, waker, request),
		(&Method::GET, "/resources") => resources_response(inspector, request.uri().query()),
		(&Method::GET, "/assets") => assets_response(inspector, request.uri().query()),
		(&Method::GET, "/assets/source") => source_asset_response(inspector, request.uri().query()),
		(&Method::GET, "/assets/folders") => source_folders_response(inspector),
		(&Method::GET, "/assets/mesh") => mesh_response(inspector, request.uri().query()),
		(&Method::GET, "/assets/thumbnail") => thumbnail_response(inspector, request.uri().query()),
		(&Method::GET, "/assets/image-settings") => image_settings_response(inspector, request.uri().query()),
		(&Method::GET, "/assets/model") => model_response(inspector, request.uri().query()),
		(&Method::POST, "/queries/pick") => pick_response(inspector, waker, request),
		(&Method::POST, "/queries/raycast") => raycast_response(inspector, waker, request),
		(&Method::GET, "/viewport") => json_response(&inspector.viewport()),
		(&Method::POST, "/viewport/camera") => viewport_camera_response(inspector, request),
		(&Method::DELETE, "/viewport/camera") => {
			inspector.set_debug_camera(DebugCameraCommand::Release);
			response(StatusCode::NO_CONTENT, Body::empty())
		}
		(&Method::GET, "/helpers") => helpers_response(inspector),
		(&Method::POST, "/helpers") => update_helpers_response(inspector, waker, request),
		(&Method::GET, "/time") => json_response(&inspector.time()),
		(&Method::POST, "/time") => update_time_response(inspector, waker, request),
		(&Method::GET, "/events") => events_response(inspector, request.uri().query()),
		(&Method::DELETE, "/") => {
			inspector.close_application();
			response(StatusCode::OK, Body::empty())
		}
		_ => response(StatusCode::NOT_FOUND, Body::empty()),
	};
	if let Some(origin) = loopback_origin {
		apply_cors_headers(&mut res, &origin, false);
	}
	res
}

/// Attaches loopback-only CORS headers so local debug webpages can call every inspector route via `fetch()`.
fn apply_cors_headers(res: &mut Response<Body>, origin: &str, preflight: bool) {
	if let Ok(value) = HeaderValue::try_from(origin) {
		res.headers_mut().insert(ACCESS_CONTROL_ALLOW_ORIGIN, value);
	}
	res.headers_mut().insert(VARY, HeaderValue::from_static("Origin"));
	res.headers_mut().insert(
		ACCESS_CONTROL_EXPOSE_HEADERS,
		HeaderValue::from_static(
			"X-Byte-Engine-Frame, X-Byte-Engine-Sink, X-Byte-Engine-Format, X-Byte-Engine-Width, X-Byte-Engine-Height, X-Byte-Engine-Bytes-Per-Row",
		),
	);
	if preflight {
		// Note: `oxhttp` 0.3.3 has a typo in `encoder::is_forbidden_name` that filters
		// `ACCESS_CONTROL_ALLOW_METHODS` (intending `ACCESS_CONTROL_REQUEST_METHOD`). Keep setting
		// it here so future `oxhttp` releases emit it automatically; CORS-safelisted `GET`/`POST`
		// requests with JSON `Content-Type` still pass browser preflight via `Allow-Headers`.
		res.headers_mut().insert(
			ACCESS_CONTROL_ALLOW_METHODS,
			HeaderValue::from_static("GET, POST, DELETE, OPTIONS"),
		);
		res.headers_mut()
			.insert(ACCESS_CONTROL_ALLOW_HEADERS, HeaderValue::from_static("Content-Type"));
		res.headers_mut()
			.insert(ACCESS_CONTROL_MAX_AGE, HeaderValue::from_static("600"));
	}
}

/// Rejects DNS-rebinding `Host` headers and cross-origin browser `Origin` headers with `403 Forbidden`.
fn check_loopback_request(request: &Request<Body>) -> Option<Response<Body>> {
	if let Some(authority) = request.uri().authority()
		&& !is_loopback_host(authority.as_str())
	{
		return Some(forbidden_host());
	}
	let mut host_headers = request.headers().get_all("host").iter();
	if let Some(host) = host_headers.next()
		&& (host_headers.next().is_some() || !host.to_str().is_ok_and(is_loopback_host))
	{
		return Some(forbidden_host());
	}
	let mut origin_headers = request.headers().get_all("origin").iter();
	if let Some(origin) = origin_headers.next()
		&& (origin_headers.next().is_some() || !origin.to_str().is_ok_and(is_loopback_origin))
	{
		return Some(response(
			StatusCode::FORBIDDEN,
			"Inspector request was refused due to a cross-origin `Origin` header. The most likely cause is a browser page on another origin attempting to reach the local inspector. Send requests from a local tool or a loopback `http://` origin.",
		));
	}
	None
}

fn forbidden_host() -> Response<Body> {
	response(
		StatusCode::FORBIDDEN,
		"Inspector request was refused due to a non-loopback `Host` header. The most likely cause is a DNS rebinding attempt or an external hostname. Send requests with a loopback `Host` such as `localhost`, `127.0.0.1`, or `[::1]`.",
	)
}

/// Returns whether an HTTP `Host` or `Origin` authority names `localhost`, `127.0.0.1`, or `[::1]` with an optional port.
fn is_loopback_host(host: &str) -> bool {
	let host = host.trim();
	if let Some(rest) = host.strip_prefix("[::1]") {
		return match rest {
			"" => true,
			port => port.strip_prefix(':').is_some_and(is_valid_port),
		};
	}
	let (name, port) = match host.rsplit_once(':') {
		Some((name, port)) => (name, Some(port)),
		None => (host, None),
	};
	let host_ok = name.eq_ignore_ascii_case("localhost") || name == "127.0.0.1";
	host_ok && port.is_none_or(is_valid_port)
}

/// Returns whether `port` is a non-empty ASCII decimal TCP port (`0..=65535`).
fn is_valid_port(port: &str) -> bool {
	!port.is_empty() && port.bytes().all(|byte| byte.is_ascii_digit()) && port.parse::<u16>().is_ok()
}

/// Returns whether an HTTP `Origin` header names a plain-HTTP loopback origin.
fn is_loopback_origin(origin: &str) -> bool {
	let origin = origin.trim();
	let Some(scheme) = origin.get(..7) else {
		return false;
	};
	scheme.eq_ignore_ascii_case("http://") && is_loopback_host(&origin[7..])
}

/// Requires `application/json` whenever a JSON `POST` request sends a `Content-Type` header, blocking browser simple-request CSRF.
fn check_json_content_type(request: &Request<Body>) -> Option<Response<Body>> {
	let mut headers = request.headers().get_all("content-type").iter();
	let header = headers.next()?;
	let valid = headers.next().is_none()
		&& header.to_str().is_ok_and(|value| {
			value
				.split(';')
				.next()
				.is_some_and(|media_type| media_type.trim().eq_ignore_ascii_case("application/json"))
		});
	if !valid {
		return Some(response(
			StatusCode::UNSUPPORTED_MEDIA_TYPE,
			"Inspector JSON request has an unsupported `Content-Type`. The most likely cause is a browser simple request (`text/plain`, `application/x-www-form-urlencoded`, or `multipart/form-data`) or a missing `application/json` media type. Send `Content-Type: application/json`.",
		));
	}
	None
}

/// Drops any unread request body and forces connection close so `oxhttp` neither drains attacker bytes nor reuses a desynced socket.
fn abort_request_body(request: &mut Request<Body>) {
	*request.body_mut() = Body::empty();
	request.headers_mut().insert(CONNECTION, HeaderValue::from_static("close"));
}

/// Reads a request body up to `max_bytes`, returning `413 Payload Too Large` when `Content-Length` or the stream exceeds it.
fn read_bounded_body(request: &mut Request<Body>, max_bytes: u64) -> Result<Vec<u8>, Box<Response<Body>>> {
	for header in request.headers().get_all("content-length") {
		if let Ok(text) = header.to_str()
			&& let Ok(length) = text.trim().parse::<u64>()
			&& length > max_bytes
		{
			abort_request_body(request);
			return Err(Box::new(payload_too_large(max_bytes)));
		}
	}
	let mut bytes = Vec::new();
	let mut limited = std::io::Read::take(request.body_mut(), max_bytes.saturating_add(1));
	if let Err(error) = std::io::Read::read_to_end(&mut limited, &mut bytes) {
		abort_request_body(request);
		return Err(Box::new(response(
			StatusCode::BAD_REQUEST,
			format!(
				"Inspector request body could not be read. The most likely cause is a truncated or closed connection: {error}. Retry sending the complete request body."
			),
		)));
	}
	if bytes.len() as u64 > max_bytes {
		abort_request_body(request);
		return Err(Box::new(payload_too_large(max_bytes)));
	}
	Ok(bytes)
}

fn payload_too_large(max_bytes: u64) -> Response<Body> {
	response(
		StatusCode::PAYLOAD_TOO_LARGE,
		format!(
			"Inspector request body exceeds the {max_bytes}-byte limit. The most likely cause is an oversized payload. Send a request body of at most {max_bytes} bytes."
		),
	)
}

/// Serializes the current factory-backed entity catalog.
fn entities_response(inspector: &DefaultInspector, query: Option<&str>) -> Response<Body> {
	let query = match parse_entity_query(query) {
		Ok(query) => query,
		Err(()) => {
			return response(
				StatusCode::BAD_REQUEST,
				"Entity query is malformed. The most likely cause is an unknown, duplicate, empty, or invalidly encoded `type`, `class`, or `name` parameter.",
			);
		}
	};
	json_response(&inspector.entities(query.entity_type.as_deref(), query.name.as_deref()))
}

/// Has the application spawn the level whose source is the request body and answers with its root.
fn level_response(inspector: &DefaultInspector, waker: &LoopWaker, request: &mut Request<Body>) -> Response<Body> {
	let bytes = match read_bounded_body(request, MAX_LEVEL_BODY_BYTES) {
		Ok(bytes) => bytes,
		Err(error) => return *error,
	};
	let source = match String::from_utf8(bytes) {
		Ok(source) => source,
		Err(error) => {
			return response(
				StatusCode::BAD_REQUEST,
				format!(
					"Level request is invalid. The most likely cause is a body that isn't UTF-8 text: {error}. Send the level's source as UTF-8 JSON."
				),
			);
		}
	};
	// The application spawns the level at the start of a tick, so its loop must run before this thread waits.
	let spawned = match inspector.request_level(source) {
		Ok(spawned) => spawned,
		Err(LevelSubmitError::QueueFull) => {
			return response(
				StatusCode::TOO_MANY_REQUESTS,
				"Level request queue is full. The most likely cause is that level requests arrive faster than application ticks can spawn them. Retry once the application processes pending levels.",
			);
		}
	};
	waker.wake();
	match spawned.recv_timeout(LEVEL_TIMEOUT) {
		Ok(Ok(root)) => json_response(&serde_json::json!({ "root": root.id() })),
		Ok(Err(error)) => response(StatusCode::BAD_REQUEST, error),
		Err(_) => response(
			StatusCode::GATEWAY_TIMEOUT,
			"Level request timed out. The most likely cause is that the application didn't run a tick before the deadline, because it's paused, closing, or loading. Send the level again once the application ticks.",
		),
	}
}

/// Lists the IDs of the stored resources of the class the query names.
fn resources_response(inspector: &DefaultInspector, query: Option<&str>) -> Response<Body> {
	let class = match single_parameter("Resource query", query, "class", "Mesh") {
		Ok(class) => class,
		Err(refusal) => return response(StatusCode::BAD_REQUEST, refusal),
	};
	match inspector.resources(&class) {
		Ok(ids) => json_response(&ids),
		Err(error) => response(StatusCode::SERVICE_UNAVAILABLE, error),
	}
}

/// Lists the assets of one class, or the source assets with one extension, from a query naming exactly one `class` or
/// one `extension`.
fn assets_response(inspector: &DefaultInspector, query: Option<&str>) -> Response<Body> {
	let listed = match query.map(|query| parse_query(query, [&["class"], &["extension"]])) {
		Some(Ok([Some(class), None])) => inspector.assets(&[&class]).map(|assets| json_response(&assets)),
		Some(Ok([None, Some(extension)])) => inspector.source_assets(&extension).map(|ids| json_response(&ids)),
		_ => {
			return response(
				StatusCode::BAD_REQUEST,
				"Asset query is malformed. The most likely cause is a missing, empty, duplicate, or unknown parameter, or both of the known ones. Send exactly one `class`, such as `class=Mesh`, or one `extension`, such as `extension=bemx`.",
			);
		}
	};
	match listed {
		Ok(answer) => answer,
		Err(error) => response(StatusCode::SERVICE_UNAVAILABLE, error),
	}
}

/// Streams raw source asset bytes (read-only because the HTTP inspector has no authentication).
fn source_asset_response(inspector: &DefaultInspector, query: Option<&str>) -> Response<Body> {
	let id = match single_parameter("Source asset request", query, "id", "materials/floor.bemx") {
		Ok(id) => id,
		Err(refusal) => return response(StatusCode::BAD_REQUEST, refusal),
	};
	match inspector.read_source_asset(&id) {
		Ok(bytes) => Response::builder()
			.header("Content-Type", "application/octet-stream")
			.body(Body::from(bytes))
			.expect("Inspector text response is valid. The most likely cause is an invalid static header name."),
		Err(error) => response(StatusCode::NOT_FOUND, error),
	}
}

/// Lists retained debug data stream records keyed by stream name.
fn streams_response(inspector: &DefaultInspector) -> Response<Body> {
	let map: serde_json::Map<String, serde_json::Value> = inspector.streams().all().into_iter().collect();
	json_response(&map)
}

/// Lists source folders under the asset directory.
fn source_folders_response(inspector: &DefaultInspector) -> Response<Body> {
	match inspector.source_folders() {
		Ok(folders) => json_response(&folders),
		Err(error) => response(StatusCode::SERVICE_UNAVAILABLE, error),
	}
}

/// Describes one stored mesh's primitives, bounds, materials, and skeleton without geometry buffers.
fn mesh_response(inspector: &DefaultInspector, query: Option<&str>) -> Response<Body> {
	let id = match single_parameter("Mesh query", query, "id", "props/crate.glb") {
		Ok(id) => id,
		Err(refusal) => return response(StatusCode::BAD_REQUEST, refusal),
	};
	match inspector.mesh(&id) {
		Ok(mesh) => {
			let bounds = mesh.bounding_box().map(|aabb| {
				let (center, half) = (aabb.center(), aabb.half_extents());
				serde_json::json!({
					"center": [center.x(), center.y(), center.z()],
					"half_extents": [half.x(), half.y(), half.z()],
				})
			});
			let primitives: Vec<_> = mesh
				.primitives()
				.map(|primitive| {
					serde_json::json!({
						"material": mesh.material(primitive).id().as_str(),
						"vertices": primitive.vertex_count,
						"detail_levels": primitive.lods.len(),
						"skinned": primitive.skin.is_some(),
					})
				})
				.collect();
			let materials: Vec<&str> = mesh.materials.iter().map(|material| material.id().as_str()).collect();
			json_response(&serde_json::json!({
				"id": id,
				"bounds": bounds,
				"detail_levels": mesh.level_count(),
				"materials": materials,
				"has_skeleton": mesh.skeleton.is_some(),
				"primitives": primitives,
			}))
		}
		Err(error) => response(StatusCode::NOT_FOUND, error),
	}
}

/// Returns the 128×128 sRGB PNG thumbnail of one stored asset so webpages can embed it directly.
fn thumbnail_response(inspector: &DefaultInspector, query: Option<&str>) -> Response<Body> {
	let id = match single_parameter("Thumbnail request", query, "id", "props/crate.glb") {
		Ok(id) => id,
		Err(refusal) => return response(StatusCode::BAD_REQUEST, refusal),
	};
	let pixels = match inspector.thumbnail(&id) {
		Ok(pixels) => pixels,
		Err(error) => return response(StatusCode::NOT_FOUND, error),
	};
	let mut encoded = Vec::new();
	{
		let mut encoder = png::Encoder::new(&mut encoded, 128, 128);
		encoder.set_color(png::ColorType::Rgba);
		encoder.set_depth(png::BitDepth::Eight);
		let Ok(mut writer) = encoder.write_header() else {
			return response(
				StatusCode::INTERNAL_SERVER_ERROR,
				"Thumbnail PNG header could not be written. The most likely cause is an internal encoder error.",
			);
		};
		if let Err(error) = writer.write_image_data(&pixels) {
			return response(
				StatusCode::INTERNAL_SERVER_ERROR,
				format!("Thumbnail PNG pixels could not be encoded: {error}"),
			);
		}
	}
	Response::builder()
		.header("Content-Type", "image/png")
		.body(Body::from(encoded))
		.expect("Thumbnail PNG response is valid.")
}

/// Returns resolved bake settings for one standalone image source asset.
fn image_settings_response(inspector: &DefaultInspector, query: Option<&str>) -> Response<Body> {
	let id = match single_parameter("Image settings request", query, "id", "textures/rock_albedo.png") {
		Ok(id) => id,
		Err(refusal) => return response(StatusCode::BAD_REQUEST, refusal),
	};
	match inspector.image_settings(&id) {
		Ok(resolved) => json_response(&serde_json::json!({
			"id": id,
			"semantic": format!("{:?}", resolved.semantic),
			"sidecar": resolved.sidecar,
			"mips": resolved.settings.mips,
			"compression": resolved.settings.compression,
			"coverage": resolved.settings.coverage,
			"cpu_readable": resolved.settings.cpu_readable,
			"ignored": resolved.ignored,
		})),
		Err(error) => response(StatusCode::NOT_FOUND, error),
	}
}

/// Returns what one glTF source asset or mesh part holds and the settings it bakes with.
fn model_response(inspector: &DefaultInspector, query: Option<&str>) -> Response<Body> {
	let id = match single_parameter("Model request", query, "id", "props/kit.glb") {
		Ok(id) => id,
		Err(refusal) => return response(StatusCode::BAD_REQUEST, refusal),
	};
	match inspector.model(&id) {
		Ok(model) => json_response(&model),
		Err(error) => response(StatusCode::NOT_FOUND, error),
	}
}

/// Body of `POST /queries/pick`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PickBody {
	camera: u32,
	pixel: [u32; 2],
}

/// Performs one non-blocking screen scene pick and returns `{ "entity": <handle | null> }`.
fn pick_response(inspector: &DefaultInspector, waker: &LoopWaker, request: &mut Request<Body>) -> Response<Body> {
	if let Some(refusal) = check_json_content_type(request) {
		abort_request_body(request);
		return refusal;
	}
	let bytes = match read_bounded_body(request, MAX_JSON_BODY_BYTES) {
		Ok(bytes) => bytes,
		Err(error) => return *error,
	};
	let body: PickBody = match serde_json::from_slice(&bytes) {
		Ok(body) => body,
		Err(error) => {
			return response(
				StatusCode::BAD_REQUEST,
				format!(
					"Pick query is invalid. The most likely cause is a body other than `{{\"camera\": <handle>, \"pixel\": [x, y]}}`: {error}"
				),
			);
		}
	};
	if body.camera == 0 {
		return response(
			StatusCode::BAD_REQUEST,
			"Pick query camera handle is invalid. Zero is reserved for absent entities. Pass a camera handle from `GET /viewport` or `GET /entities`.",
		);
	}
	let pending = match inspector.request_screen_pick(Handle::from_id(body.camera), body.pixel) {
		Ok(pending) => pending,
		Err(QuerySubmitError::QueueFull) => {
			return response(
				StatusCode::TOO_MANY_REQUESTS,
				"Pick query queue is full. The most likely cause is too many concurrent pick requests. Retry once the application completes pending queries.",
			);
		}
	};
	waker.wake();
	match pending.recv_timeout(QUERY_TIMEOUT) {
		Ok(entity) => json_response(&serde_json::json!({ "entity": entity.map(Handle::id) })),
		Err(_) => response(
			StatusCode::GATEWAY_TIMEOUT,
			"Pick query timed out. The most likely cause is that the application did not render a frame before the deadline. Retry once the application is rendering.",
		),
	}
}

/// Body of `POST /queries/raycast`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RaycastBody {
	origin: [f32; 3],
	direction: [f32; 3],
	max_distance: Option<f32>,
}

/// Performs one physics raycast and returns `{ "hit": <RayHitInfo | null> }`.
fn raycast_response(inspector: &DefaultInspector, waker: &LoopWaker, request: &mut Request<Body>) -> Response<Body> {
	if let Some(refusal) = check_json_content_type(request) {
		abort_request_body(request);
		return refusal;
	}
	let bytes = match read_bounded_body(request, MAX_JSON_BODY_BYTES) {
		Ok(bytes) => bytes,
		Err(error) => return *error,
	};
	let body: RaycastBody = match serde_json::from_slice(&bytes) {
		Ok(body) => body,
		Err(error) => {
			return response(
				StatusCode::BAD_REQUEST,
				format!(
					"Raycast query is invalid. The most likely cause is a body other than `{{\"origin\": [x, y, z], \"direction\": [x, y, z], \"max_distance\": <number?>}}`: {error}"
				),
			);
		}
	};
	let direction = match crate::math::Vector::new(body.direction[0], body.direction[1], body.direction[2]).normalized() {
		Ok(direction) => direction,
		Err(_) => {
			return response(
				StatusCode::BAD_REQUEST,
				"Raycast direction is invalid. The most likely cause is a zero or non-finite direction vector. Send a non-zero finite direction.",
			);
		}
	};
	let ray = crate::math::Ray::new(
		crate::math::Point::new(body.origin[0], body.origin[1], body.origin[2]),
		direction,
	);
	let max_distance = body.max_distance.unwrap_or(f32::INFINITY);
	let pending = match inspector.request_raycast(ray, max_distance) {
		Ok(pending) => pending,
		Err(QuerySubmitError::QueueFull) => {
			return response(
				StatusCode::TOO_MANY_REQUESTS,
				"Raycast query queue is full. The most likely cause is too many concurrent raycast requests. Retry once the application completes pending queries.",
			);
		}
	};
	waker.wake();
	match pending.recv_timeout(QUERY_TIMEOUT) {
		Ok(hit) => json_response(&serde_json::json!({ "hit": hit })),
		Err(_) => response(
			StatusCode::GATEWAY_TIMEOUT,
			"Raycast query timed out. The most likely cause is that physics did not step before the deadline. Retry once the application is ticking.",
		),
	}
}

/// Body of `POST /viewport/camera`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ViewportCameraBody {
	transform: Option<Transform>,
	camera: Option<Camera>,
	#[serde(default)]
	release: bool,
}

/// Attaches, updates, or releases the engine-managed debug camera on the main window.
fn viewport_camera_response(inspector: &DefaultInspector, request: &mut Request<Body>) -> Response<Body> {
	if let Some(refusal) = check_json_content_type(request) {
		abort_request_body(request);
		return refusal;
	}
	let bytes = match read_bounded_body(request, MAX_JSON_BODY_BYTES) {
		Ok(bytes) => bytes,
		Err(error) => return *error,
	};
	let body: ViewportCameraBody = match serde_json::from_slice(&bytes) {
		Ok(body) => body,
		Err(error) => {
			return response(
				StatusCode::BAD_REQUEST,
				format!(
					"Viewport camera request is invalid. The most likely cause is a malformed `transform`, `camera`, or `release` payload: {error}"
				),
			);
		}
	};
	let command = if body.release {
		if body.transform.is_some() || body.camera.is_some() {
			return response(
				StatusCode::BAD_REQUEST,
				"Viewport camera request cannot combine `release: true` with `transform` or `camera`. Send either `{\"release\": true}` to restore the game camera or a `transform` to set the debug camera.",
			);
		}
		DebugCameraCommand::Release
	} else if let Some(transform) = body.transform {
		DebugCameraCommand::Set {
			camera: body.camera,
			transform,
		}
	} else {
		return response(
			StatusCode::BAD_REQUEST,
			"Viewport camera request is missing `transform`. Send `{\"transform\": ...}` to set the debug camera or `{\"release\": true}` to restore the game camera.",
		);
	};
	inspector.set_debug_camera(command);
	response(StatusCode::NO_CONTENT, Body::empty())
}

/// JSON representation of [`crate::inspector::HelperOverlayState`] for `GET /helpers` and `POST /helpers`.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct HelpersBody {
	#[serde(default)]
	active: bool,
	#[serde(default)]
	categories: crate::inspector::HelperSettings,
	#[serde(default)]
	selected: Option<u32>,
	#[serde(default)]
	hovered: Option<u32>,
	#[serde(default)]
	selection_bounds: Option<crate::inspector::SelectionBounds>,
}

/// Returns the current scene-helper overlay state.
fn helpers_response(inspector: &DefaultInspector) -> Response<Body> {
	let state = inspector.helpers();
	json_response(&HelpersBody {
		active: state.active,
		categories: state.categories,
		selected: state.selected.map(Handle::id),
		hovered: state.hovered.map(Handle::id),
		selection_bounds: state.selection_bounds,
	})
}

/// Updates the scene-helper overlay state (active categories, selection, and hover) from a debug client or webpage.
fn update_helpers_response(
	inspector: &DefaultInspector,
	waker: &LoopWaker,
	request: &mut Request<Body>,
) -> Response<Body> {
	if let Some(refusal) = check_json_content_type(request) {
		abort_request_body(request);
		return refusal;
	}
	let bytes = match read_bounded_body(request, MAX_JSON_BODY_BYTES) {
		Ok(bytes) => bytes,
		Err(error) => return *error,
	};
	let body: HelpersBody = match serde_json::from_slice(&bytes) {
		Ok(body) => body,
		Err(error) => {
			return response(
				StatusCode::BAD_REQUEST,
				format!(
					"Helpers request is invalid. The most likely cause is an unknown field or malformed boolean/handle value: {error}"
				),
			);
		}
	};
	let parse_handle = |id: Option<u32>, field: &str| -> Result<Option<Handle>, String> {
		match id {
			None => Ok(None),
			Some(0) => Err(format!(
				"Helpers `{field}` handle 0 is invalid. Pass a non-zero entity handle from `GET /entities` or null."
			)),
			Some(id) => Ok(Some(Handle::from_id(id))),
		}
	};
	let selected = match parse_handle(body.selected, "selected") {
		Ok(handle) => handle,
		Err(error) => return response(StatusCode::BAD_REQUEST, error),
	};
	let hovered = match parse_handle(body.hovered, "hovered") {
		Ok(handle) => handle,
		Err(error) => return response(StatusCode::BAD_REQUEST, error),
	};
	if let Some(bounds) = body.selection_bounds
		&& !bounds.is_valid()
	{
		return response(
			StatusCode::BAD_REQUEST,
			"Helpers `selection_bounds` is invalid. Pass finite `center` and finite non-negative `half_extents`.",
		);
	}
	let next = crate::inspector::HelperOverlayState {
		active: body.active,
		categories: body.categories,
		selected,
		hovered,
		selection_bounds: body.selection_bounds,
		extra_selected: Vec::new(),
	};
	if inspector.set_helpers(next) {
		waker.wake();
	}
	helpers_response(inspector)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TimeUpdateBody {
	#[serde(default)]
	paused: Option<bool>,
	#[serde(default)]
	scale: Option<f32>,
	#[serde(default)]
	step: Option<u32>,
	#[serde(default)]
	step_ms: Option<f64>,
}

/// Updates world time pause, speed scale, or queues single-step frames from a debug client or webpage.
fn update_time_response(inspector: &DefaultInspector, waker: &LoopWaker, request: &mut Request<Body>) -> Response<Body> {
	if let Some(refusal) = check_json_content_type(request) {
		abort_request_body(request);
		return refusal;
	}
	let bytes = match read_bounded_body(request, MAX_JSON_BODY_BYTES) {
		Ok(bytes) => bytes,
		Err(error) => return *error,
	};
	let body: TimeUpdateBody = match serde_json::from_slice(&bytes) {
		Ok(body) => body,
		Err(error) => {
			return response(
				StatusCode::BAD_REQUEST,
				format!(
					"Time request is invalid. The most likely cause is an unknown field or malformed value: {error}"
				),
			);
		}
	};
	let step_delta = match body.step_ms {
		Some(ms) if !ms.is_finite() || ms <= 0.0 || ms > 10_000.0 => {
			return response(
				StatusCode::BAD_REQUEST,
				format!(
					"Time `step_ms` value `{ms}` is invalid. Pass a finite duration above 0 and at most 10000 ms."
				),
			);
		}
		Some(ms) => Some(crate::simulation::time::MediaTime::from_seconds_f64(ms / 1_000.0)),
		None => None,
	};
	if let Some(scale) = body.scale
		&& let Err(error) = inspector.set_time_scale(scale)
	{
		return response(StatusCode::BAD_REQUEST, error);
	}
	if let Some(paused) = body.paused {
		inspector.set_time_paused(paused);
	}
	if let Some(frames) = body.step {
		inspector.step_time(frames, step_delta);
	} else if step_delta.is_some() {
		inspector.step_time(1, step_delta);
	}
	waker.wake();
	json_response(&inspector.time())
}

/// Extracts a single required query parameter `name`, or returns a formatted error with `example`.
fn single_parameter(request: &str, query: Option<&str>, name: &str, example: &str) -> Result<String, String> {
	match query.map(|query| parse_query(query, [&[name]])) {
		Some(Ok([Some(value)])) => Ok(value),
		_ => Err(format!(
			"{request} is malformed. The most likely cause is a missing, empty, duplicate, or unknown parameter. Send exactly one `{name}`, such as `{name}={example}`."
		)),
	}
}

#[derive(Debug, Default, PartialEq, Eq)]
/// The `EntityQuery` struct contains the exact-match filters accepted by the entity endpoint.
struct EntityQuery {
	entity_type: Option<String>,
	name: Option<String>,
}

/// Parses optional entity filters without accepting unknown or duplicate parameters.
fn parse_entity_query(query: Option<&str>) -> Result<EntityQuery, ()> {
	let Some(query) = query else {
		return Ok(EntityQuery::default());
	};
	let [entity_type, name] = parse_query(query, [&["type", "class"], &["name"]])?;
	Ok(EntityQuery { entity_type, name })
}

/// Drains and serializes passive message publications without payloads.
fn messages_response(inspector: &DefaultInspector) -> Response<Body> {
	let messages = inspector.drain_messages();
	json_response(&serde_json::json!({ "messages": messages }))
}

/// Serializes the protocol message types accepted by the posting endpoint.
fn message_types_response(inspector: &DefaultInspector) -> Response<Body> {
	let types = inspector.message_types();
	json_response(&serde_json::json!({ "types": types }))
}

/// The filters the metrics endpoints share.
struct MetricsQuery {
	/// Only ticks after this one.
	since: Option<u64>,
	/// Only ticks that could reach the screen.
	presented: bool,
	/// At most this many of the newest rows.
	limit: Option<usize>,
}

/// Parses `since`, `presented`, and `limit`, rejecting unknown fields and malformed numbers.
fn parse_metrics_query(query: Option<&str>) -> Result<MetricsQuery, ()> {
	let Some(query) = query else {
		return Ok(MetricsQuery {
			since: None,
			presented: false,
			limit: None,
		});
	};
	let [since, presented, limit] = parse_query(query, [&["since"], &["presented"], &["limit"]])?;
	Ok(MetricsQuery {
		since: since.map(|since| since.parse()).transpose().map_err(|_| ())?,
		presented: parse_bool_param(presented.as_deref())?,
		limit: limit.map(|limit| limit.parse()).transpose().map_err(|_| ())?,
	})
}

const METRICS_QUERY_ERROR: &str = "Metrics query is invalid. The most likely cause is a field other than `since`, `presented`, or `limit`, or a value that is not a number or `true`/`false`.";

/// Summarizes the retained ticks as JSON.
fn metrics_response(inspector: &DefaultInspector, query: Option<&str>) -> Response<Body> {
	let Ok(query) = parse_metrics_query(query) else {
		return response(StatusCode::BAD_REQUEST, METRICS_QUERY_ERROR);
	};
	json_response(&inspector.metrics().summary(query.since, query.presented))
}

/// Streams the retained ticks as NDJSON, oldest first.
fn metrics_frames_response(inspector: &DefaultInspector, query: Option<&str>) -> Response<Body> {
	let Ok(query) = parse_metrics_query(query) else {
		return response(StatusCode::BAD_REQUEST, METRICS_QUERY_ERROR);
	};
	let rows = inspector.metrics().ticks_since(query.since);
	let rows: Vec<_> = rows.iter().filter(|row| !query.presented || row.tick().presented).collect();
	let rows = match query.limit {
		Some(limit) => &rows[rows.len().saturating_sub(limit)..],
		None => &rows,
	};
	let mut body = Vec::new();
	for row in rows {
		if let Err(error) = serde_json::to_writer(&mut body, row) {
			return response(
				StatusCode::INTERNAL_SERVER_ERROR,
				format!("Metrics row could not be serialized. The most likely cause is an unsupported value: {error}"),
			);
		}
		body.push(b'\n');
	}
	Response::builder()
		.header("Content-Type", "application/x-ndjson")
		.body(Body::from(body))
		.expect("Inspector NDJSON response is valid. The most likely cause is an invalid static header name.")
}

const EVENTS_QUERY_ERROR: &str = "Events query is invalid. The most likely cause is a field other than `after`, `wait`, or `events`, a cursor that no response returned, a `wait` that isn't a number of milliseconds up to 30000, or an event other than `tick`, `gpu`, `configuration`, `entity`, or `log`. Pass the `cursor` of the previous response unchanged.";

/// Parses `after`, `wait` (<= [`MAX_EVENT_WAIT`]), and `events`, rejecting unknown or invalid fields.
fn parse_events_query(query: Option<&str>) -> Result<(Option<EventCursor>, Duration, EventFilter), ()> {
	let [after, wait, events] = match query {
		Some(query) => parse_query(query, [&["after"], &["wait"], &["events"]])?,
		None => [None, None, None],
	};
	let wait = Duration::from_millis(wait.map(|wait| wait.parse()).transpose().map_err(|_| ())?.unwrap_or(0));
	if wait > MAX_EVENT_WAIT {
		return Err(());
	}
	Ok((
		after.map(|after| after.parse()).transpose()?,
		wait,
		events.map(|events| events.parse()).transpose()?.unwrap_or_default(),
	))
}

/// Returns the events after the `after` cursor, waiting up to `wait` milliseconds for one.
fn events_response(inspector: &DefaultInspector, query: Option<&str>) -> Response<Body> {
	let Ok((after, wait, filter)) = parse_events_query(query) else {
		return response(StatusCode::BAD_REQUEST, EVENTS_QUERY_ERROR);
	};
	match inspector.wait_for_events(after, filter, wait) {
		Ok(batch) => json_response(&batch),
		Err(EventWaitError::Busy) => response(
			StatusCode::SERVICE_UNAVAILABLE,
			"Events request could not wait. The most likely cause is that four other requests already wait for events. Retry without `wait`, or after one of them returns.",
		),
	}
}

fn json_response(value: &impl Serialize) -> Response<Body> {
	json_response_with_status(StatusCode::OK, value)
}

fn json_response_with_status(status: StatusCode, value: &impl Serialize) -> Response<Body> {
	match serde_json::to_vec(value) {
		Ok(body) => Response::builder()
			.status(status)
			.header("Content-Type", "application/json")
			.body(Body::from(body))
			.expect("Inspector JSON response is valid. The most likely cause is an invalid static header name."),
		Err(error) => response(
			StatusCode::INTERNAL_SERVER_ERROR,
			format!("Inspector response could not be serialized. The most likely cause is an unsupported value: {error}"),
		),
	}
}

/// The `MessageRequest` struct defines the complete message envelope accepted over HTTP.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MessageRequest {
	#[serde(rename = "type")]
	message_type: String,
	target: u32,
	/// The payload text, which the registered message parses once against its reflected shape.
	payload: Box<serde_json::value::RawValue>,
}

/// Parses and posts one complete message envelope from the HTTP request body.
fn message_response(inspector: &DefaultInspector, request: &mut Request<Body>) -> Response<Body> {
	if let Some(refusal) = check_json_content_type(request) {
		abort_request_body(request);
		return refusal;
	}
	let bytes = match read_bounded_body(request, MAX_JSON_BODY_BYTES) {
		Ok(bytes) => bytes,
		Err(error) => return *error,
	};
	let request: MessageRequest = match serde_json::from_slice(&bytes) {
		Ok(request) => request,
		Err(error) => {
			return response(
				StatusCode::BAD_REQUEST,
				format!(
					"Inspector message request is invalid. The most likely cause is a malformed or incomplete request body: {error}"
				),
			);
		}
	};
	if request.target == 0 {
		return response(
			StatusCode::BAD_REQUEST,
			"Inspector message target is invalid. Zero is reserved for absent entities. Use a target returned by the entities endpoint.",
		);
	}
	match inspector.post_message(&request.message_type, Handle::from_id(request.target), request.payload.get()) {
		Ok(()) => response(StatusCode::NO_CONTENT, Body::empty()),
		Err(error) => response(StatusCode::BAD_REQUEST, error),
	}
}

/// Body of `POST /configuration` for updating a runtime parameter.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfigurationRequest {
	/// The full parameter name, as on the command line without the leading dashes, such as `render.lod.force`.
	parameter: String,
	value: ConfigurationValue,
}

/// Queues a configuration update and returns its pending (or immediately rejected) event.
fn configuration_response(inspector: &DefaultInspector, request: &mut Request<Body>) -> Response<Body> {
	if let Some(refusal) = check_json_content_type(request) {
		abort_request_body(request);
		return refusal;
	}
	let bytes = match read_bounded_body(request, MAX_JSON_BODY_BYTES) {
		Ok(bytes) => bytes,
		Err(error) => return *error,
	};
	let request: ConfigurationRequest = match serde_json::from_slice(&bytes) {
		Ok(request) => request,
		Err(error) => {
			return response(
				StatusCode::BAD_REQUEST,
				format!(
					"Configuration request is invalid. The most likely cause is a body other than `{{\"parameter\": <name>, \"value\": <boolean, number, or text>}}`: {error}"
				),
			);
		}
	};
	if request.parameter.is_empty() || request.parameter.len() > MAX_CONFIGURATION_PARAMETER_LEN {
		return response(
			StatusCode::BAD_REQUEST,
			format!(
				"Configuration parameter name is invalid. The most likely cause is an empty name or one longer than {MAX_CONFIGURATION_PARAMETER_LEN} bytes. Send a valid parameter name such as `render.lod.force`."
			),
		);
	}
	if let ConfigurationValue::Text(text) = &request.value
		&& text.len() > MAX_CONFIGURATION_TEXT_VALUE_LEN
	{
		return response(
			StatusCode::BAD_REQUEST,
			format!(
				"Configuration text value exceeds the {MAX_CONFIGURATION_TEXT_VALUE_LEN}-byte limit. The most likely cause is an oversized string value. Send a text value of at most {MAX_CONFIGURATION_TEXT_VALUE_LEN} bytes."
			),
		);
	}
	let event = inspector.update_configuration(&request.parameter, request.value);
	json_response_with_status(StatusCode::ACCEPTED, &event)
}

/// The `CaptureRequest` struct pairs one capture with the encoding its client asked for.
#[derive(Debug, PartialEq, Eq)]
struct CaptureRequest {
	selection: ScreenshotSelection,
	format: ScreenshotFormat,
}

/// The `EncodedCapture` struct keeps an encoded image with the texture layout that its HTTP headers describe.
struct EncodedCapture {
	format: ghi::Formats,
	extent: utils::Extent,
	bytes_per_row: usize,
	image: Vec<u8>,
}

/// Handles one single-image screenshot request after HTTP routing has selected the endpoint.
fn screenshot_response(inspector: &DefaultInspector, waker: &LoopWaker, query: Option<&str>) -> Response<Body> {
	let Ok(capture) = parse_screenshot_query(query) else {
		return response(
			StatusCode::BAD_REQUEST,
			"Screenshot query is malformed. The most likely cause is a missing sink, an unknown or duplicate parameter, `pass` without `target`, `previous` with `pass`, or an unknown `format`.",
		);
	};
	let (frame, mut encoded) = match capture_screenshots(inspector, waker, std::slice::from_ref(&capture)) {
		Ok(captures) => captures,
		Err((status, message)) => return response(status, message),
	};
	let encoded = encoded
		.pop()
		.expect("A completed screenshot request has one result per capture.");

	let mut builder = Response::builder()
		.status(StatusCode::OK)
		.header("X-Byte-Engine-Frame", frame.to_string());
	for (name, value) in capture_headers(&capture, &encoded) {
		builder = builder.header(name, value);
	}
	builder
		.body(Body::from(encoded.image))
		.expect("Screenshot HTTP response is valid. The most likely cause of failure is an invalid static header name.")
}

/// The `ScreenshotsBody` struct defines the JSON body of a same-frame screenshot batch.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScreenshotsBody {
	captures: Vec<CaptureFields>,
}

/// The `CaptureFields` struct holds the capture fields shared by the single-image query and each batch capture.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CaptureFields {
	sink: usize,
	pass: Option<String>,
	target: Option<String>,
	#[serde(default)]
	previous: bool,
	format: Option<String>,
}

impl CaptureFields {
	/// Resolves the fields into a capture, rejecting empty names and combinations that select nothing.
	fn resolve(self) -> Result<CaptureRequest, ()> {
		if self.pass.as_deref() == Some("") || self.target.as_deref() == Some("") {
			return Err(());
		}
		let capture = match (self.pass, self.target, self.previous) {
			(None, None, false) => ScreenshotCapture::FinalSwapchain,
			(Some(pass), Some(target), false) => ScreenshotCapture::AfterPass { pass, target },
			(None, Some(target), false) => ScreenshotCapture::SceneTarget { target },
			(None, Some(target), true) => ScreenshotCapture::PreviousSceneTarget { target },
			_ => return Err(()),
		};
		let format = match self.format.as_deref() {
			None | Some("png") => ScreenshotFormat::Png,
			Some("exr") => ScreenshotFormat::Exr,
			Some("raw") => ScreenshotFormat::Raw,
			Some(_) => return Err(()),
		};
		Ok(CaptureRequest {
			selection: ScreenshotSelection {
				sink: self.sink,
				capture,
			},
			format,
		})
	}
}

/// Handles one same-frame screenshot batch and returns every image as one `multipart/form-data` part.
fn screenshots_response(inspector: &DefaultInspector, waker: &LoopWaker, request: &mut Request<Body>) -> Response<Body> {
	if let Some(refusal) = check_json_content_type(request) {
		abort_request_body(request);
		return refusal;
	}
	let bytes = match read_bounded_body(request, MAX_JSON_BODY_BYTES) {
		Ok(bytes) => bytes,
		Err(error) => return *error,
	};
	let captures = serde_json::from_slice::<ScreenshotsBody>(&bytes)
		.map_err(|error| error.to_string())
		.and_then(|body| {
			body.captures
				.into_iter()
				.enumerate()
				.map(|(index, capture)| {
					capture.resolve().map_err(|()| {
						format!(
							"capture {index} has an empty name, `pass` without `target`, `previous` with `pass`, or an unknown `format`"
						)
					})
				})
				.collect::<Result<Vec<_>, _>>()
		});
	let captures = match captures {
		Ok(captures) => captures,
		Err(error) => {
			return response(
				StatusCode::BAD_REQUEST,
				format!(
					"Screenshot request is invalid. The most likely cause is a malformed body or an invalid capture: {error}"
				),
			);
		}
	};
	let (frame, encoded) = match capture_screenshots(inspector, waker, &captures) {
		Ok(captures) => captures,
		Err((status, message)) => return response(status, message),
	};

	let boundary = multipart_boundary(frame, &encoded);
	let mut body = Vec::with_capacity(encoded.iter().map(|capture| capture.image.len() + 512).sum());
	for (index, (capture, encoded)) in captures.iter().zip(encoded).enumerate() {
		// Writing into a vector cannot fail.
		let _ = write!(
			body,
			"--{boundary}\r\nContent-Disposition: form-data; name=\"{index}\"; filename=\"{}\"\r\n",
			capture_file_name(index, capture)
		);
		for (name, value) in capture_headers(capture, &encoded) {
			let _ = write!(body, "{name}: {value}\r\n");
		}
		body.extend_from_slice(b"\r\n");
		body.extend_from_slice(&encoded.image);
		body.extend_from_slice(b"\r\n");
	}
	let _ = write!(body, "--{boundary}--\r\n");

	Response::builder()
		.status(StatusCode::OK)
		.header("Content-Type", format!("multipart/form-data; boundary={boundary}"))
		.header("X-Byte-Engine-Frame", frame.to_string())
		.body(Body::from(body))
		.expect("Screenshot HTTP response is valid. The most likely cause of failure is an invalid static header name.")
}

/// Captures `captures` in one frame and encodes on this HTTP thread so HDR encoding never stalls rendering.
fn capture_screenshots(
	inspector: &DefaultInspector,
	waker: &LoopWaker,
	captures: &[CaptureRequest],
) -> Result<(u64, Vec<EncodedCapture>), (StatusCode, String)> {
	let selections = captures.iter().map(|capture| capture.selection.clone()).collect();
	let response_receiver = match inspector.request_screenshots(selections) {
		// Only a rendered frame answers the request, so the loop must run before this thread waits for it.
		Ok(receiver) => {
			waker.wake();
			receiver
		}
		Err(ScreenshotSubmitError::QueueFull) => {
			return Err((
				StatusCode::TOO_MANY_REQUESTS,
				"Screenshot queue is full. The most likely cause is that capture requests arrive faster than graphics frames can complete them.".to_string(),
			));
		}
		Err(ScreenshotSubmitError::CaptureCount) => {
			return Err((
				StatusCode::BAD_REQUEST,
				format!(
					"Screenshot request has an unsupported number of captures. The most likely cause is an empty `captures` list or more than {MAX_SCREENSHOT_CAPTURES} captures."
				),
			));
		}
	};
	let Ok(screenshots) = response_receiver.recv_timeout(SCREENSHOT_TIMEOUT) else {
		return Err((
			StatusCode::GATEWAY_TIMEOUT,
			"Screenshot request timed out. The most likely cause is that the graphics thread did not complete a frame before the deadline.".to_string(),
		));
	};

	// Name the failing capture only in a batch, where the client cannot otherwise tell which one failed.
	let batch = captures.len() > 1;
	let encoded = captures
		.iter()
		.zip(screenshots.captures)
		.enumerate()
		.map(|(index, (capture, result))| {
			result
				.map_err(screenshot_error)
				.and_then(|readback| {
					let (format, extent, bytes_per_row) = (readback.format, readback.extent, readback.bytes_per_row);
					let image = capture
						.format
						.encode(readback)
						.map_err(|error| (StatusCode::INTERNAL_SERVER_ERROR, error))?;
					Ok(EncodedCapture {
						format,
						extent,
						bytes_per_row,
						image,
					})
				})
				.map_err(|(status, message)| {
					(
						status,
						if batch {
							format!("Capture {index}: {message}")
						} else {
							message
						},
					)
				})
		})
		.collect::<Result<Vec<_>, _>>()?;
	Ok((screenshots.frame, encoded))
}

/// Maps a capture failure to its HTTP status and client message.
fn screenshot_error(error: ScreenshotError) -> (StatusCode, String) {
	let (status, message) = match error {
		ScreenshotError::SinkNotFound => (
			StatusCode::NOT_FOUND,
			"Screenshot sink was not found. The most likely cause is that the sink index does not identify a renderer window.",
		),
		ScreenshotError::SinkUnavailable => (
			StatusCode::CONFLICT,
			"Screenshot sink is unavailable. The most likely cause is that its swapchain image could not be acquired for this frame.",
		),
		ScreenshotError::PassNotFound => (
			StatusCode::NOT_FOUND,
			"Screenshot render pass was not found. The most likely cause is that the selected sink has no pass with the requested name.",
		),
		ScreenshotError::PassAmbiguous => (
			StatusCode::CONFLICT,
			"Screenshot render pass is ambiguous. The most likely cause is that the selected sink has multiple passes with the requested name.",
		),
		ScreenshotError::TargetNotWritten => (
			StatusCode::NOT_FOUND,
			"Screenshot target was not written by the render pass. The most likely cause is that the target name is missing, read-only, or belongs to another pass.",
		),
		ScreenshotError::TargetHasNoHistory => (
			StatusCode::NOT_FOUND,
			"Screenshot target has no previous frame. The most likely cause is that the target was not created as a history target, so each frame overwrites it.",
		),
		ScreenshotError::Internal(error) => return (StatusCode::INTERNAL_SERVER_ERROR, error),
	};
	(status, message.to_string())
}

/// Builds HTTP metadata headers for an encoded capture (including row pitch for raw GPU readbacks).
fn capture_headers(capture: &CaptureRequest, encoded: &EncodedCapture) -> impl Iterator<Item = (&'static str, String)> {
	[
		Some(("Content-Type", capture.format.content_type().to_string())),
		Some(("X-Byte-Engine-Sink", capture.selection.sink.to_string())),
		Some(("X-Byte-Engine-Format", format!("{:?}", encoded.format))),
		Some(("X-Byte-Engine-Width", encoded.extent.width().to_string())),
		Some(("X-Byte-Engine-Height", encoded.extent.height().to_string())),
		(capture.format == ScreenshotFormat::Raw).then(|| ("X-Byte-Engine-Bytes-Per-Row", encoded.bytes_per_row.to_string())),
	]
	.into_iter()
	.flatten()
}

/// Names one batch part after its capture, so clients that save parts as files can tell them apart.
fn capture_file_name(index: usize, capture: &CaptureRequest) -> String {
	let sink = capture.selection.sink;
	let label = match &capture.selection.capture {
		ScreenshotCapture::FinalSwapchain => "swapchain".to_string(),
		ScreenshotCapture::AfterPass { pass, target } => format!("{pass}-{target}"),
		ScreenshotCapture::SceneTarget { target } => target.clone(),
		ScreenshotCapture::PreviousSceneTarget { target } => format!("{target}-previous"),
	};
	// Keep only characters that are safe in a quoted header value and in file names on every platform.
	let label = label
		.chars()
		.map(|character| {
			if character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.') {
				character
			} else {
				'_'
			}
		})
		.collect::<String>();
	format!("{index}-sink{sink}-{label}.{}", capture.format.extension())
}

/// Returns a multipart boundary that no encoded image contains, so no part can end early.
fn multipart_boundary(frame: u64, captures: &[EncodedCapture]) -> String {
	(0u32..)
		.map(|attempt| format!("byte-engine-frame-{frame}-{attempt}"))
		.find(|boundary| {
			let boundary = boundary.as_bytes();
			captures
				.iter()
				.all(|capture| !capture.image.windows(boundary.len()).any(|window| window == boundary))
		})
		.expect("An unbounded attempt counter always finds a boundary absent from finite images.")
}

/// Parses the complete screenshot query without accepting unknown or duplicate parameters.
fn parse_screenshot_query(query: Option<&str>) -> Result<CaptureRequest, ()> {
	let [sink, pass, target, previous, format] = parse_query(
		query.ok_or(())?,
		[&["sink"], &["pass"], &["target"], &["previous"], &["format"]],
	)?;
	CaptureFields {
		sink: sink.ok_or(())?.parse().map_err(|_| ())?,
		pass,
		target,
		previous: parse_bool_param(previous.as_deref())?,
		format,
	}
	.resolve()
}

/// Parses an optional boolean query parameter (`true`/`false`, defaulting to `false`).
fn parse_bool_param(value: Option<&str>) -> Result<bool, ()> {
	match value {
		None | Some("false") => Ok(false),
		Some("true") => Ok(true),
		Some(_) => Err(()),
	}
}

/// Parses and decodes a fixed set of query fields without duplicates.
fn parse_query<const N: usize>(query: &str, names: [&[&str]; N]) -> Result<[Option<String>; N], ()> {
	let mut values = std::array::from_fn(|_| None);
	for parameter in query.split('&') {
		let (name, value) = parameter.split_once('=').ok_or(())?;
		let value = decode_query_component(value)?;
		if value.is_empty() {
			return Err(());
		}
		let slot = names
			.iter()
			.position(|accepted| accepted.contains(&name))
			.and_then(|index| values.get_mut(index))
			.ok_or(())?;
		if slot.replace(value).is_some() {
			return Err(());
		}
	}
	Ok(values)
}

/// Decodes one URL query component and rejects incomplete escapes and non-UTF-8 bytes.
fn decode_query_component(value: &str) -> Result<String, ()> {
	let bytes = value.as_bytes();
	let mut decoded = Vec::with_capacity(bytes.len());
	let mut index = 0;
	while index < bytes.len() {
		match bytes[index] {
			b'+' => decoded.push(b' '),
			b'%' => {
				let digit = |offset: usize| {
					let digit = bytes.get(index + offset).and_then(|&byte| char::from(byte).to_digit(16));
					digit.map(|digit| digit as u8).ok_or(())
				};
				let (high, low) = (digit(1)?, digit(2)?);
				decoded.push(high << 4 | low);
				index += 2;
			}
			byte => decoded.push(byte),
		}
		index += 1;
	}
	String::from_utf8(decoded).map_err(|_| ())
}

fn response(status: StatusCode, body: impl Into<Body>) -> Response<Body> {
	Response::builder()
		.status(status)
		.body(body.into())
		.expect("Inspector HTTP error response is valid. The most likely cause of failure is an invalid status code.")
}

#[cfg(test)]
mod tests {
	use std::{
		io::{Read, Write},
		net::{Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream},
		sync::Arc,
		time::{Duration, Instant},
	};

	use math::Point;
	use resource_management::parameters::Parameter;

	use super::HttpInspectorServer;
	use crate::{
		configuration::{Configuration, ConfigurationValue},
		core::{
			Creator as _, EntityHandle,
			execution::thread::Events,
			handle::Handle,
			messaging::{
				channel::Channel as _,
				listener::{DefaultListener, Listener as _},
				message::DeleteMessage,
				message_bus::{MessageBus, MessageScope},
			},
			metrics::{MetricKind, Metrics, TickClock},
		},
		gameplay::Name,
		inspector::{
			DESTROY_MESSAGE_TYPE, DefaultInspector, ScreenshotError, ScreenshotFormat, ScreenshotSelection, Screenshots,
			TRANSFORMATION_UPDATE_MESSAGE_TYPE, screenshot::ScreenshotBroker,
		},
		rendering::renderer::ScreenshotCapture,
		simulation::space::{Transform, TransformationUpdate},
	};

	fn observed_inspector(scope: &str) -> (DefaultInspector, MessageScope) {
		let bus = MessageBus::default();
		bus.observe().expect("attach observer");
		let messages = bus.new_scope(scope);
		let inspector = DefaultInspector::new(
			crate::core::standalone::channel(),
			Configuration::new(),
			messages.clone(),
			Arc::new(Metrics::new()),
		);
		(inspector, messages)
	}

	fn test_inspector(
		configuration: Configuration,
	) -> (
		EntityHandle<DefaultInspector>,
		DefaultListener<Events>,
		DefaultListener<TransformationUpdate>,
	) {
		let events = crate::core::standalone::channel();
		let event_listener = events.listener();
		let bus = MessageBus::default();
		bus.observe().expect("attach observer");
		let messages = bus.new_scope("http-inspector-test-world");
		let transforms = messages.channel();
		let transform_listener = transforms.listener();
		let inspector = DefaultInspector::new(events, configuration, messages, Arc::new(Metrics::new()));
		inspector.register_message(TRANSFORMATION_UPDATE_MESSAGE_TYPE, transforms);
		(EntityHandle::from(inspector), event_listener, transform_listener)
	}

	fn default_server() -> (EntityHandle<DefaultInspector>, TestServer) {
		let (inspector, _events, _transforms) = test_inspector(Configuration::new());
		let server = TestServer::new(inspector.clone());
		(inspector, server)
	}

	struct TestServer {
		_server: HttpInspectorServer,
		address: SocketAddr,
	}

	impl TestServer {
		fn new(inspector: EntityHandle<DefaultInspector>) -> Self {
			let reservation = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("reserve port");
			let address = reservation.local_addr().expect("read address");
			drop(reservation);
			let server = HttpInspectorServer::spawn(inspector, super::LoopWaker::default(), [address])
				.expect("start test server");
			Self {
				_server: server,
				address,
			}
		}

		fn request(&self, method: &str, path: &str, body: &str) -> Vec<u8> {
			self.request_with_headers(method, path, "localhost", &[], body)
		}

		fn request_with_headers(
			&self,
			method: &str,
			path: &str,
			host: &str,
			extra_headers: &[(&str, &str)],
			body: &str,
		) -> Vec<u8> {
			let mut stream = TcpStream::connect(self.address).expect("connect");
			stream.set_read_timeout(Some(Duration::from_secs(2))).expect("timeout");
			let mut raw = format!("{method} {path} HTTP/1.1\r\n");
			if !host.is_empty() {
				raw.push_str(&format!("Host: {host}\r\n"));
			}
			for (name, value) in extra_headers {
				raw.push_str(&format!("{name}: {value}\r\n"));
			}
			if !extra_headers.iter().any(|(name, _)| name.eq_ignore_ascii_case("content-length")) {
				raw.push_str(&format!("Content-Length: {}\r\n", body.len()));
			}
			raw.push_str("Connection: close\r\n\r\n");
			raw.push_str(body);
			stream.write_all(raw.as_bytes()).expect("write request");
			let mut response = Vec::new();
			stream.read_to_end(&mut response).expect("read response");
			response
		}

		fn send(&self, method: &str, path: &str, body: &str, status: u16) -> Vec<u8> {
			let response = self.request(method, path, body);
			assert!(
				response.starts_with(format!("HTTP/1.1 {status}").as_bytes()),
				"{method} {path} {body}: {response:?}"
			);
			response
		}

		fn json(&self, method: &str, path: &str, body: &str, status: u16) -> serde_json::Value {
			serde_json::from_slice(split_headers(&self.send(method, path, body, status)).1).expect("parse JSON")
		}

		fn get_json(&self, path: &str) -> serde_json::Value {
			self.json("GET", path, "", 200)
		}

		fn post_json(&self, path: &str, body: &str, status: u16) -> serde_json::Value {
			self.json("POST", path, body, status)
		}

		fn get_ndjson(&self, path: &str) -> (String, Vec<serde_json::Value>) {
			let response = self.send("GET", path, "", 200);
			let (headers, body) = split_headers(&response);
			let rows = std::str::from_utf8(body)
				.unwrap()
				.lines()
				.map(|line| serde_json::from_str(line).unwrap())
				.collect();
			(headers.to_owned(), rows)
		}

		fn cursor(&self) -> String {
			self.get_json("/events")["cursor"].as_str().unwrap().to_owned()
		}

		/// Sends a screenshot request while answering the broker on a background thread.
		fn screenshot(
			&self,
			inspector: &DefaultInspector,
			method: &str,
			path: &str,
			body: &str,
			status: u16,
			respond: impl FnOnce(&[ScreenshotSelection]) -> Screenshots + Send + 'static,
		) -> Vec<u8> {
			let responder = respond_to_next_screenshot(inspector.screenshot_broker(), respond);
			let response = self.send(method, path, body, status);
			responder.join().expect("join responder");
			response
		}
	}

	fn split_headers(bytes: &[u8]) -> (&str, &[u8]) {
		let end = bytes.windows(4).position(|w| w == b"\r\n\r\n").expect("HTTP headers");
		(std::str::from_utf8(&bytes[..end]).expect("UTF-8 headers"), &bytes[end + 4..])
	}

	fn assert_headers(headers: &str, expected: &[&str]) {
		for header in expected {
			assert!(headers.contains(header), "missing `{header}` in {headers}");
		}
	}

	fn split_bytes<'a>(mut bytes: &'a [u8], separator: &[u8]) -> Vec<&'a [u8]> {
		let mut parts = Vec::new();
		while let Some(pos) = bytes.windows(separator.len()).position(|w| w == separator) {
			parts.push(&bytes[..pos]);
			bytes = &bytes[pos + separator.len()..];
		}
		parts.push(bytes);
		parts
	}

	fn respond_to_next_screenshot(
		screenshots: Arc<ScreenshotBroker>,
		respond: impl FnOnce(&[ScreenshotSelection]) -> Screenshots + Send + 'static,
	) -> std::thread::JoinHandle<()> {
		std::thread::spawn(move || {
			let request = (0..100)
				.find_map(|_| {
					let req = screenshots.drain().pop();
					if req.is_none() {
						std::thread::sleep(Duration::from_millis(2));
					}
					req
				})
				.expect("receive screenshot request");
			let result = respond(&request.captures);
			request.complete(result);
		})
	}

	fn pixel(format: ghi::Formats, bytes: &[u8]) -> ghi::TextureReadback {
		ghi::TextureReadback {
			bytes: bytes.to_vec(),
			extent: utils::Extent::rectangle(1, 1),
			format,
			bytes_per_row: bytes.len(),
			bytes_per_image: bytes.len(),
		}
	}

	fn record_test_ticks(metrics: &Metrics) {
		let tick = metrics.register(MetricKind::Cpu, "GraphicsApplication::tick").unwrap();
		let bloom = metrics.register(MetricKind::Gpu, "pass.Bloom").unwrap();
		for (index, presented) in [(0, false), (1, true)] {
			metrics.add_cpu(tick, Duration::from_millis(2 + index));
			metrics.end_tick(TickClock {
				tick: index,
				frame: Some(index),
				time: Duration::from_millis(100 * (index + 1)),
				delta: Duration::from_micros(16_667),
				presented,
			});
		}
		metrics.set_gpu(0, bloom, Duration::from_micros(500));
	}

	fn end_test_tick(inspector: &DefaultInspector, tick: u64) {
		inspector.metrics().end_tick(TickClock {
			tick,
			frame: Some(tick),
			time: Duration::from_millis(100 * (tick + 1)),
			delta: Duration::from_micros(16_667),
			presented: true,
		});
		inspector.event_signal().notify();
	}

	fn event_names(batch: &serde_json::Value) -> Vec<&str> {
		batch["events"]
			.as_array()
			.unwrap()
			.iter()
			.map(|e| e["event"].as_str().unwrap())
			.collect()
	}

	fn capture(sink: usize, capture: ScreenshotCapture, format: ScreenshotFormat) -> super::CaptureRequest {
		super::CaptureRequest {
			selection: ScreenshotSelection { sink, capture },
			format,
		}
	}

	#[test]
	fn server_binds_only_configured_address() {
		let (inspector, _events, _transforms) = test_inspector(Configuration::new());
		// Holding the IPv6 loopback port proves the inspector binds only 127.0.0.1.
		let _ipv6_hold = TcpListener::bind((Ipv6Addr::LOCALHOST, 0)).expect("reserve port");
		let port = _ipv6_hold.local_addr().unwrap().port();
		let parameters = [
			Parameter::new("address", "127.0.0.1"),
			Parameter::new("port", &port.to_string()),
		];
		let server = TestServer {
			_server: HttpInspectorServer::new(inspector, super::LoopWaker::default(), &parameters[..]),
			address: SocketAddr::from((Ipv4Addr::LOCALHOST, port)),
		};

		assert!(server.get_json("/entities").is_array());
	}

	#[test]
	fn message_types_endpoint_reports_payload_shapes() {
		let (_, server) = default_server();
		let body = server.get_json("/messages/types");

		assert_eq!(body["types"].as_array().unwrap().len(), 1);
		assert_eq!(body["types"][0]["type"], TRANSFORMATION_UPDATE_MESSAGE_TYPE);
		assert_eq!(body["types"][0]["payload"]["type"], "object");
		assert_eq!(body["types"][0]["payload"]["additional_fields"], false);
		assert_eq!(body["types"][0]["payload"]["fields"].as_array().unwrap().len(), 3);
	}

	#[test]
	fn entities_endpoint_filters_by_type() {
		let (inspector, messages) = observed_inspector("http-entity-type-test");
		let entity: Handle = messages.create("crate".to_string()).with(Transform::identity()).handle();
		let server = TestServer::new(EntityHandle::from(inspector));

		let entities = server.get_json("/entities?type=alloc%3A%3Astring%3A%3AString");
		assert_eq!(entities[0]["target"], entity.id());
		assert_eq!(entities[0]["types"][0], std::any::type_name::<String>());
	}

	#[test]
	fn messages_endpoint_reports_generic_and_factory_publications() {
		let (inspector, messages) = observed_inspector("http-observation-test");
		let _entity: Handle = messages.create("crate".to_string()).with(Transform::identity()).handle();
		let generic_messages = messages.channel::<Option<u32>>();
		let _generic_listener = generic_messages.listener();
		generic_messages.send(Some(7));
		let server = TestServer::new(EntityHandle::from(inspector));

		let body = server.get_json("/messages");
		let publications = body["messages"].as_array().unwrap();
		let find = |ty: &str| {
			publications
				.iter()
				.find(|p| p["type"] == ty)
				.unwrap_or_else(|| panic!("missing {ty} in {publications:?}"))
		};

		let generic = find(std::any::type_name::<Option<u32>>());
		assert_eq!(generic["scope"], "http-observation-test");
		assert_eq!(generic["first_sequence"], 0);
		assert_eq!(generic["count"], 1);
		// Publications are recorded even before any listener exists.
		let creation = find(std::any::type_name::<crate::core::factory::CreateMessage<String>>());
		assert_eq!(creation["count"], 1);
	}

	#[test]
	fn entities_endpoint_returns_tracked_properties_and_filters_by_exact_name() {
		let (inspector, messages) = observed_inspector("named-http-entity-test");
		let labels = messages.factory::<String>();
		let named = labels.create("crate-model".to_string());
		messages.factory::<Name>().derive(named, Name::new("shipping crate"));
		let mut transform = Transform::from_position(Point::new(1.0, 2.0, 3.0));
		transform.set_scale(math::Scale::new(2.0, 2.0, 2.0));
		messages.factory::<Transform>().derive(named, transform);
		let _unnamed = labels.create("barrel-model".to_string());

		let query = |q| -> serde_json::Value {
			let response = super::entities_response(&inspector, Some(q));
			assert_eq!(response.status(), oxhttp::model::StatusCode::OK);
			serde_json::from_reader(response.into_body()).unwrap()
		};

		let entities = query("name=shipping+crate");
		assert_eq!(entities.as_array().unwrap().len(), 1);
		assert_eq!(entities[0]["target"], named.id());
		assert_eq!(
			entities[0]["properties"],
			serde_json::json!({
				"name": "shipping crate",
				"transform": { "position": [1.0, 2.0, 3.0], "scale": [2.0, 2.0, 2.0], "orientation": [0.0, 0.0, 0.0, 1.0] },
			})
		);
		assert!(
			entities[0]["types"]
				.as_array()
				.unwrap()
				.iter()
				.any(|t| t == std::any::type_name::<Name>())
		);
		assert!(query("name=crate").as_array().unwrap().is_empty());
	}

	#[test]
	fn delete_root_publishes_close_event() {
		let (inspector, mut events, _transforms) = test_inspector(Configuration::new());
		TestServer::new(inspector).send("DELETE", "/", "", 200);
		assert_eq!(events.read(), Some(Events::Close));
	}

	#[test]
	fn screenshot_png_returns_image_and_capture_headers() {
		let (inspector, server) = default_server();
		let response = server.screenshot(&inspector, "GET", "/screenshots?sink=2", "", 200, |captures| {
			assert_eq!(
				captures,
				[ScreenshotSelection {
					sink: 2,
					capture: ScreenshotCapture::FinalSwapchain,
				}]
			);
			Screenshots {
				frame: 41,
				captures: vec![Ok(pixel(ghi::Formats::BGRAu8, &[1, 2, 3, 255]))],
			}
		});

		let (headers, body) = split_headers(&response);
		assert_headers(
			headers,
			&[
				"content-type: image/png",
				"x-byte-engine-frame: 41",
				"x-byte-engine-sink: 2",
				"x-byte-engine-format: BGRAu8",
			],
		);
		assert!(body.starts_with(b"\x89PNG\r\n\x1a\n"));
	}

	#[test]
	fn screenshot_raw_previous_frame_returns_bytes_and_layout_headers() {
		let (inspector, server) = default_server();
		let half = half::f16::from_f32(8.0).to_bits().to_ne_bytes();
		let bytes = [half, half, half, half].concat();
		let stored = bytes.clone();
		let response = server.screenshot(
			&inspector,
			"GET",
			"/screenshots?sink=0&target=Diffuse+Radiance&previous=true&format=raw",
			"",
			200,
			move |captures| {
				assert_eq!(
					captures[0].capture,
					ScreenshotCapture::PreviousSceneTarget {
						target: "Diffuse Radiance".to_string(),
					}
				);
				Screenshots {
					frame: 7,
					captures: vec![Ok(pixel(ghi::Formats::RGBA16F, &stored))],
				}
			},
		);

		let (headers, body) = split_headers(&response);
		assert_headers(
			headers,
			&[
				"content-type: application/octet-stream",
				"x-byte-engine-format: RGBA16F",
				"x-byte-engine-width: 1",
				"x-byte-engine-height: 1",
				"x-byte-engine-bytes-per-row: 8",
			],
		);
		assert_eq!(body, bytes);
	}

	#[test]
	fn screenshot_batch_returns_multipart_parts() {
		let (inspector, server) = default_server();
		let response = server.screenshot(
			&inspector,
			"POST",
			"/screenshots",
			r#"{"captures":[{"sink":0,"target":"Sun Visibility","format":"exr"},{"sink":1,"pass":"bloom","target":"main","format":"raw"}]}"#,
			200,
			|captures| {
				assert_eq!(captures.len(), 2);
				assert_eq!(
					captures[1].capture,
					ScreenshotCapture::AfterPass {
						pass: "bloom".to_string(),
						target: "main".to_string(),
					}
				);
				Screenshots {
					frame: 12,
					captures: vec![
						Ok(pixel(ghi::Formats::R8UNORM, &[200])),
						Ok(pixel(ghi::Formats::RGBA8UNORM, &[1, 2, 3, 4])),
					],
				}
			},
		);

		let (headers, body) = split_headers(&response);
		assert!(headers.contains("x-byte-engine-frame: 12"));
		let boundary = headers
			.lines()
			.find_map(|line| line.strip_prefix("content-type: multipart/form-data; boundary="))
			.expect("multipart boundary")
			.trim();

		let parts = split_bytes(body, format!("--{boundary}").as_bytes());
		assert_eq!(parts.len(), 4);
		assert_eq!(parts[3], b"--\r\n");

		let (exr_headers, exr) = split_headers(parts[1]);
		assert_headers(
			exr_headers,
			&[
				r#"name="0"; filename="0-sink0-Sun_Visibility.exr""#,
				"Content-Type: image/x-exr",
			],
		);
		assert!(exr.starts_with(b"\x76\x2f\x31\x01"));

		let (raw_headers, raw) = split_headers(parts[2]);
		assert_headers(
			raw_headers,
			&[
				r#"filename="1-sink1-bloom-main.bin""#,
				"X-Byte-Engine-Sink: 1",
				"X-Byte-Engine-Format: RGBA8UNORM",
				"X-Byte-Engine-Bytes-Per-Row: 4",
			],
		);
		assert_eq!(raw, b"\x01\x02\x03\x04\r\n");
	}

	#[test]
	fn screenshot_batch_failure_identifies_failing_capture() {
		let (inspector, server) = default_server();
		let response = server.screenshot(
			&inspector,
			"POST",
			"/screenshots",
			r#"{"captures":[{"sink":0},{"sink":0,"target":"Sun Visibility","previous":true}]}"#,
			404,
			|_| Screenshots {
				frame: 3,
				captures: vec![
					Ok(pixel(ghi::Formats::R8UNORM, &[0])),
					Err(ScreenshotError::TargetHasNoHistory),
				],
			},
		);

		assert!(split_headers(&response).1.starts_with(b"Capture 1: Screenshot target has no previous frame."));
	}

	#[test]
	fn invalid_or_unanswerable_requests_return_expected_error_status() {
		let (_, server) = default_server();
		let cases = [
			("POST", "/screenshots", r#"{"captures":[]}"#, 400),
			("POST", "/screenshots", r#"{"captures":[{"sink":0,"pass":"bloom"}]}"#, 400),
			(
				"POST",
				"/screenshots",
				r#"{"captures":[{"sink":0,"pass":"bloom","target":"main","previous":true}]}"#,
				400,
			),
			("POST", "/screenshots", r#"{"captures":[{"sink":0,"format":"tiff"}]}"#, 400),
			("POST", "/screenshots", r#"{"captures":[{"sink":0,"extra":1}]}"#, 400),
			("GET", "/metrics?window=5", "", 400),
			("GET", "/events?events=bogus", "", 400),
			("GET", "/events?after=1-2", "", 400),
			("GET", "/events?after=a-b-c", "", 400),
			("GET", "/events?wait=30001", "", 400),
			("GET", "/events?since=0", "", 400),
			("GET", "/resources", "", 400),
			("GET", "/resources?class=", "", 400),
			("GET", "/resources?class=Mesh&class=Image", "", 400),
			("GET", "/resources?kind=Mesh", "", 400),
			("GET", "/assets", "", 400),
			("GET", "/assets?extension=", "", 400),
			("GET", "/assets?kind=bemx", "", 400),
			("GET", "/assets?class=Mesh&extension=glb", "", 400),
			("GET", "/assets/source", "", 400),
			("GET", "/assets/source?id=", "", 400),
			// Valid queries without a resource manager.
			("GET", "/resources?class=Mesh", "", 503),
			("GET", "/assets?extension=bemx", "", 503),
			("GET", "/assets?class=Mesh", "", 503),
			("GET", "/assets/source?id=a.bemx", "", 404),
			(
				"POST",
				"/configuration",
				r#"{"parameter":"render.lod.force","value":0,"when":"now"}"#,
				400,
			),
		];
		for (method, path, body, status) in cases {
			server.send(method, path, body, status);
		}
		// Unauthenticated HTTP inspector rejects source writes.
		for method in ["POST", "PUT"] {
			let answer = server.request(method, "/assets/source?id=a.bemx", "{}");
			assert!(!answer.starts_with(b"HTTP/1.1 2"), "{method}: {answer:?}");
		}
	}

	#[test]
	fn metrics_summary_aggregates_cpu_gpu_and_presented_filter() {
		let (inspector, server) = default_server();
		record_test_ticks(inspector.metrics());

		let summary = server.get_json("/metrics");
		assert_eq!(summary["ticks"], 2);
		assert_eq!(summary["presented_ticks"], 1);
		assert_eq!(summary["time_to_first_frame"], 200.0);
		let metrics = summary["metrics"].as_array().unwrap();
		let tick = metrics.iter().find(|m| m["name"] == "GraphicsApplication::tick").unwrap();
		assert_eq!((tick["kind"].as_str(), tick["count"].as_u64()), (Some("cpu"), Some(2)));
		assert_eq!(
			(tick["min"].as_f64(), tick["max"].as_f64(), tick["mean"].as_f64()),
			(Some(2.0), Some(3.0), Some(2.5))
		);
		let bloom = metrics.iter().find(|m| m["name"] == "pass.Bloom").unwrap();
		assert_eq!(
			(bloom["kind"].as_str(), bloom["count"].as_u64(), bloom["p99"].as_f64()),
			(Some("gpu"), Some(1), Some(0.5))
		);

		let presented = server.get_json("/metrics?presented=true");
		assert_eq!(presented["ticks"], 1);
		assert_eq!(presented["first_tick"], 1);
	}

	#[test]
	fn metrics_frames_streams_ndjson_with_since_and_limit() {
		let (inspector, server) = default_server();
		record_test_ticks(inspector.metrics());

		let (headers, rows) = server.get_ndjson("/metrics/frames");
		assert!(headers.to_ascii_lowercase().contains("content-type: application/x-ndjson"));
		assert_eq!(rows.len(), 2);
		assert_eq!(rows[0]["tick"], 0);
		assert_eq!(rows[0]["frame"], 0);
		assert_eq!(rows[0]["cpu"]["GraphicsApplication::tick"], 2.0);
		assert_eq!(rows[0]["gpu"]["pass.Bloom"], 0.5);
		assert_eq!(rows[1]["presented"], true);
		assert!(rows[1]["gpu"].as_object().unwrap().is_empty());

		assert_eq!(server.get_ndjson("/metrics/frames?since=0&limit=1").1.len(), 1);
		assert_eq!(server.get_ndjson("/metrics/frames?limit=1").1[0]["tick"], 1);
	}

	#[test]
	fn events_stream_reports_gpu_tick_and_configuration_after_cursor() {
		let configuration = Configuration::new();
		let port = configuration.register("render.pass.");
		let id = configuration.update("render.pass.bloom", "bypassed");
		let (inspector, _events, _transforms) = test_inspector(configuration);
		record_test_ticks(inspector.metrics());
		inspector.metrics().complete_frame(0);
		let server = TestServer::new(inspector.clone());

		let start = server.get_json("/events");
		assert_eq!(event_names(&start), ["configuration"]);
		assert_eq!(start["events"][0]["data"]["parameter"], "render.pass.bloom");
		assert_eq!(start["events"][0]["data"]["state"]["status"], "pending");

		let bloom = inspector.metrics().register(MetricKind::Gpu, "pass.Bloom").unwrap();
		inspector.metrics().set_gpu(1, bloom, Duration::from_micros(250));
		inspector.metrics().complete_frame(1);
		end_test_tick(&inspector, 2);
		port.set(id, "bypassed".into());

		let start_cursor = start["cursor"].as_str().unwrap();
		let batch = server.get_json(&format!("/events?after={start_cursor}"));
		assert_eq!(event_names(&batch), ["gpu", "tick", "configuration"]);
		assert_eq!(batch["events"][0]["data"]["tick"], 1);
		assert_eq!(batch["events"][0]["data"]["gpu"]["pass.Bloom"], 0.25);
		assert_eq!(batch["events"][1]["data"]["tick"], 2);
		assert_eq!(batch["events"][2]["data"]["state"]["status"], "set");

		let filtered = server.get_json(&format!("/events?after={start_cursor}&events=tick"));
		assert_eq!(event_names(&filtered), ["tick"]);

		let empty = server.get_json(&format!("/events?after={}&wait=20", batch["cursor"].as_str().unwrap()));
		assert_eq!(event_names(&empty), [] as [&str; 0]);
		assert_eq!(empty["cursor"], batch["cursor"]);
	}

	#[test]
	fn events_long_poll_wakes_on_tick() {
		let (inspector, server) = default_server();
		let cursor = server.cursor();

		let ticker = std::thread::spawn(move || {
			std::thread::sleep(Duration::from_millis(100));
			end_test_tick(&inspector, 0);
		});
		let started = Instant::now();
		let batch = server.get_json(&format!("/events?after={cursor}&wait=900"));
		ticker.join().unwrap();

		assert_eq!(event_names(&batch), ["tick"]);
		assert!(started.elapsed() < Duration::from_millis(800));
	}

	#[test]
	fn events_report_lagged_ticks_and_closing() {
		let (inspector, server) = default_server();
		let cursor = server.cursor();
		for tick in 0..(crate::core::metrics::TICK_CAPACITY as u64 + 6) {
			end_test_tick(&inspector, tick);
		}

		let batch = server.get_json(&format!("/events?after={cursor}&events=configuration"));
		assert_eq!(event_names(&batch), ["lagged"]);
		assert_eq!(batch["events"][0]["data"]["first"], 6);
		assert_eq!(batch["events"][0]["data"]["missed"], 6);

		inspector.event_signal().close();
		let started = Instant::now();
		let closing = server.get_json(&format!("/events?after={}&wait=900", batch["cursor"].as_str().unwrap()));
		assert_eq!(event_names(&closing), ["closing"]);
		assert!(closing["events"][0].get("data").is_none());
		assert!(started.elapsed() < Duration::from_millis(800));
	}

	#[test]
	fn events_reject_waiters_above_limit() {
		let (_, server) = default_server();
		let server = Arc::new(server);
		let cursor = server.cursor();

		let waiters: Vec<_> = (0..crate::inspector::events::MAX_EVENT_WAITERS)
			.map(|_| {
				let (server, cursor) = (Arc::clone(&server), cursor.clone());
				std::thread::spawn(move || server.get_json(&format!("/events?after={cursor}&wait=600")))
			})
			.collect();
		std::thread::sleep(Duration::from_millis(200));
		server.send("GET", &format!("/events?after={cursor}&wait=600"), "", 503);
		for waiter in waiters {
			assert_eq!(event_names(&waiter.join().unwrap()), [] as [&str; 0]);
		}
	}

	#[test]
	fn levels_endpoint_spawns_and_validates_payload() {
		let (inspector, server) = default_server();
		inspector.set_spawner(Arc::new(crate::gameplay::Spawner::with_engine_kinds()));
		let done = std::sync::atomic::AtomicBool::new(false);

		std::thread::scope(|scope| {
			let app = scope.spawn(|| {
				let mut alley = crate::core::execution::alley::Alley::with_parallelism(2);
				while !done.load(std::sync::atomic::Ordering::Acquire) {
					inspector.spawn_requested_levels(&mut alley);
					std::thread::sleep(Duration::from_millis(1));
				}
			});

			let root = server.post_json(
				"/levels",
				r#"{"entities":[{"components":{"name":"crate","transform":{}}}]}"#,
				200,
			)["root"]
				.as_u64()
				.unwrap() as u32;
			let spawned = inspector.entities(None, Some("crate"));
			assert_eq!(spawned.first().map(|e| e.handle()), Some(Handle::from_id(root + 1)));

			server.send("POST", "/levels", r#"{"entities":[{"parent":"missing"}]}"#, 400);

			done.store(true, std::sync::atomic::Ordering::Release);
			app.join().unwrap();
		});
	}

	#[test]
	fn post_message_delivers_transform_update_and_rejects_zero_handle() {
		let (inspector, _events, mut transforms) = test_inspector(Configuration::new());
		let server = TestServer::new(inspector);
		let target = Handle::from_id(47);
		let body = format!(
			r#"{{"type":"{TRANSFORMATION_UPDATE_MESSAGE_TYPE}","target":{},"payload":{{"position":[4.0,5.0,6.0],"scale":[1.0,2.0,3.0],"orientation":[0.0,0.0,0.0,1.0]}}}}"#,
			target.id()
		);
		server.send("POST", "/messages", &body, 204);
		let update = transforms.read().expect("transform update");
		assert_eq!(update.handle(), target);
		assert_eq!(update.transform().get_position(), Point::new(4.0, 5.0, 6.0));
		assert_eq!(update.transform().scale(), math::Scale::new(1.0, 2.0, 3.0));

		// Handle zero names no entity.
		let zero_body = body.replace(&format!("\"target\":{}", target.id()), "\"target\":0");
		server.send("POST", "/messages", &zero_body, 400);
		assert!(transforms.read().is_none());
	}

	#[test]
	fn post_destroy_message_retires_entity() {
		let (inspector, messages) = observed_inspector("http-destroy-test-world");
		let deletion_messages = messages.channel::<DeleteMessage>();
		let mut deletions = deletion_messages.listener();
		let entities = messages.factory::<String>();
		inspector.register_message(DESTROY_MESSAGE_TYPE, deletion_messages);
		let inspector = EntityHandle::from(inspector);
		let server = TestServer::new(inspector.clone());
		let target = entities.create("temporary".to_string());
		let body = format!(
			r#"{{"type":"{DESTROY_MESSAGE_TYPE}","target":{},"payload":null}}"#,
			target.id()
		);

		server.send("POST", "/messages", &body, 204);
		assert_eq!(deletions.read().expect("deletion").into_handle(), target);
		assert!(inspector.entities(None, None).is_empty());
	}

	#[test]
	fn screenshot_query_parsing_handles_valid_and_malformed_queries() {
		for (query, pass, target) in [
			("sink=2&pass=bloom&target=main", "bloom", "main"),
			("target=main&sink=2&pass=bloom", "bloom", "main"),
			("sink=2&pass=atmosphere%20sky&target=lit%20main", "atmosphere sky", "lit main"),
			("sink=2&pass=atmosphere+sky&target=lit+main", "atmosphere sky", "lit main"),
		] {
			assert_eq!(
				super::parse_screenshot_query(Some(query)),
				Ok(capture(
					2,
					ScreenshotCapture::AfterPass {
						pass: pass.to_string(),
						target: target.to_string(),
					},
					ScreenshotFormat::Png,
				))
			);
		}
		assert_eq!(super::parse_screenshot_query(None), Err(()));
		for query in [
			"sink=2&pass=bad%&target=main",
			"sink=2&pass=bad%2G&target=main",
			"sink=2&pass=%FF&target=main",
			"sink=2&pass=bloom",
			"sink=2&pass=bloom&target=main&extra=x",
			"sink=2&sink=3",
			"sink=2&previous=true",
			"sink=2&pass=bloom&target=main&previous=true",
			"sink=2&target=main&previous=yes",
			"sink=2&format=tiff",
		] {
			assert_eq!(super::parse_screenshot_query(Some(query)), Err(()));
		}
	}

	#[test]
	fn entity_query_parsing_handles_valid_and_malformed_queries() {
		assert_eq!(
			super::parse_entity_query(Some("class=alloc%3A%3Astring%3A%3AString&name=shipping+crate")),
			Ok(super::EntityQuery {
				entity_type: Some("alloc::string::String".to_string()),
				name: Some("shipping crate".to_string()),
			})
		);
		for query in [
			"type=String&class=String",
			"name=crate&name=barrel",
			"unknown=String",
			"type=",
			"type=bad%2G",
		] {
			assert_eq!(super::parse_entity_query(Some(query)), Err(()));
		}
	}

	#[test]
	fn configuration_post_routes_to_owning_port_or_marks_not_set() {
		let configuration = Configuration::new();
		let port = configuration.register("render.lod.");
		let (inspector, _events, _transforms) = test_inspector(configuration);
		let server = TestServer::new(inspector);

		let event = server.post_json("/configuration", r#"{"parameter":"render.lod.force","value":0}"#, 202);
		assert_eq!(event["parameter"], "render.lod.force");
		assert_eq!(event["state"]["status"], "pending");

		let update = port.read().expect("queued update");
		assert_eq!(update.parameter(), "force");
		assert_eq!(update.value(), &ConfigurationValue::Integer(0));
		port.set(update.id(), update.value().clone());
		let events = server.get_json("/configuration");
		assert_eq!(events[0]["state"], serde_json::json!({ "status": "set", "value": 0 }));

		let unowned = server.post_json(
			"/configuration",
			r#"{"parameter":"render.unknown.knob","value":"on"}"#,
			202,
		);
		assert_eq!(unowned["state"]["status"], "not-set");
	}

	#[test]
	fn csrf_and_dns_rebinding_defenses_block_untrusted_host_origin_and_simple_content_types() {
		let (_, server) = default_server();

		// Loopback Host headers (with or without port) are accepted.
		for host in ["localhost", "localhost:6680", "127.0.0.1", "127.0.0.1:6680", "[::1]", "[::1]:6680"] {
			let response = server.request_with_headers("GET", "/entities", host, &[], "");
			assert!(response.starts_with(b"HTTP/1.1 200"), "host {host}: {response:?}");
		}

		// Non-loopback Host headers are rejected with 403 (DNS rebinding defense).
		for host in [
			"evil.example",
			"evil.example:6680",
			"localhost.evil.example",
			"127.0.0.1.evil.example",
			"[::1].evil.example",
			"localhost:99999",
		] {
			let response = server.request_with_headers("GET", "/entities", host, &[], "");
			assert!(response.starts_with(b"HTTP/1.1 403"), "host {host}: {response:?}");
		}

		// Loopback Origin headers are allowed; cross-origin and null Origins are rejected with 403.
		for origin in ["http://localhost", "http://localhost:3000", "http://127.0.0.1:6680", "http://[::1]:6680"] {
			let response = server.request_with_headers("GET", "/entities", "localhost", &[("Origin", origin)], "");
			assert!(response.starts_with(b"HTTP/1.1 200"), "origin {origin}: {response:?}");
		}
		for origin in [
			"http://evil.example",
			"https://localhost:6680",
			"http://localhost.evil.example",
			"http://127.0.0.1@evil.example",
			"null",
		] {
			let response = server.request_with_headers("DELETE", "/", "localhost", &[("Origin", origin)], "");
			assert!(response.starts_with(b"HTTP/1.1 403"), "origin {origin}: {response:?}");
		}

		// Browser simple-request Content-Types are rejected on JSON POST endpoints with 415.
		for path in ["/messages", "/configuration", "/screenshots"] {
			for content_type in [
				"text/plain",
				"text/plain; charset=utf-8",
				"application/x-www-form-urlencoded",
				"multipart/form-data; boundary=abc",
			] {
				let response = server.request_with_headers(
					"POST",
					path,
					"localhost",
					&[("Content-Type", content_type)],
					"{}",
				);
				assert!(
					response.starts_with(b"HTTP/1.1 415"),
					"{path} {content_type}: {response:?}"
				);
			}
		}

		// Explicit `application/json` (with optional charset) is accepted.
		let response = server.request_with_headers(
			"POST",
			"/configuration",
			"localhost",
			&[("Content-Type", "application/json; charset=utf-8")],
			r#"{"parameter":"render.unknown.knob","value":"on"}"#,
		);
		assert!(response.starts_with(b"HTTP/1.1 202"), "{response:?}");
	}

	#[test]
	fn oversized_post_bodies_and_configuration_strings_are_rejected() {
		let (_, server) = default_server();

		// Oversized Content-Length is rejected up front with 413 on all POST endpoints.
		for (path, over_limit) in [
			("/messages", super::MAX_JSON_BODY_BYTES + 1),
			("/configuration", super::MAX_JSON_BODY_BYTES + 1),
			("/screenshots", super::MAX_JSON_BODY_BYTES + 1),
			("/levels", super::MAX_LEVEL_BODY_BYTES + 1),
		] {
			let length = over_limit.to_string();
			let response = server.request_with_headers(
				"POST",
				path,
				"localhost",
				&[("Content-Type", "application/json"), ("Content-Length", &length)],
				"",
			);
			assert!(response.starts_with(b"HTTP/1.1 413"), "{path}: {response:?}");
		}

		// Streaming/body read also enforces the byte limit when Content-Length header is absent.
		let oversized = vec![b' '; (super::MAX_JSON_BODY_BYTES + 1) as usize];
		let mut request = oxhttp::model::Request::builder()
			.method(oxhttp::model::Method::POST)
			.uri("/configuration")
			.header("Host", "localhost")
			.body(oxhttp::model::Body::from(oversized))
			.expect("request");
		assert_eq!(
			super::read_bounded_body(&mut request, super::MAX_JSON_BODY_BYTES)
				.unwrap_err()
				.status(),
			oxhttp::model::StatusCode::PAYLOAD_TOO_LARGE
		);

		// Oversized parameter names and text values are rejected with 400.
		let long_name = "a".repeat(super::MAX_CONFIGURATION_PARAMETER_LEN + 1);
		server.send(
			"POST",
			"/configuration",
			&format!(r#"{{"parameter":"{long_name}","value":1}}"#),
			400,
		);
		let long_value = "x".repeat(super::MAX_CONFIGURATION_TEXT_VALUE_LEN + 1);
		server.send(
			"POST",
			"/configuration",
			&format!(r#"{{"parameter":"render.pass.bloom","value":"{long_value}"}}"#),
			400,
		);
	}

	#[test]
	fn levels_endpoint_returns_429_when_queue_is_full() {
		let (inspector, server) = default_server();
		// Fill the queue without draining so the HTTP route hits QueueFull immediately instead of blocking.
		let mut held = Vec::new();
		while let Ok(response) = inspector.request_level(r#"{"entities":[]}"#.to_owned()) {
			held.push(response);
		}

		server.send("POST", "/levels", r#"{"entities":[]}"#, 429);
		drop(held);
	}

	#[test]
	fn loopback_origin_gets_cors_headers_and_options_preflight_while_foreign_origin_is_forbidden() {
		let (_, server) = default_server();

		let preflight = server.request_with_headers(
			"OPTIONS",
			"/messages",
			"localhost",
			&[
				("Origin", "http://localhost:3000"),
				("Access-Control-Request-Method", "POST"),
				("Access-Control-Request-Headers", "Content-Type"),
			],
			"",
		);
		assert!(preflight.starts_with(b"HTTP/1.1 204"), "{preflight:?}");
		let (headers, _) = split_headers(&preflight);
		let lower = headers.to_ascii_lowercase();
		assert!(lower.contains("access-control-allow-origin: http://localhost:3000"), "{headers}");
		assert!(lower.contains("vary: origin"), "{headers}");
		assert!(lower.contains("access-control-allow-headers: content-type"), "{headers}");
		assert!(lower.contains("access-control-max-age: 600"), "{headers}");

		let get = server.request_with_headers(
			"GET",
			"/entities",
			"127.0.0.1",
			&[("Origin", "http://127.0.0.1:5173")],
			"",
		);
		assert!(get.starts_with(b"HTTP/1.1 200"), "{get:?}");
		let (headers, _) = split_headers(&get);
		assert!(
			headers
				.to_ascii_lowercase()
				.contains("access-control-allow-origin: http://127.0.0.1:5173"),
			"{headers}"
		);

		let foreign = server.request_with_headers(
			"OPTIONS",
			"/messages",
			"localhost",
			&[("Origin", "https://evil.example")],
			"",
		);
		assert!(foreign.starts_with(b"HTTP/1.1 403"), "{foreign:?}");
		let (headers, _) = split_headers(&foreign);
		assert!(!headers.to_ascii_lowercase().contains("access-control-allow-origin"), "{headers}");
	}

	#[test]
	fn http_lists_a_parameter_of_every_kind_with_what_it_accepts() {
		use crate::configuration::Accepts;

		let configuration = Configuration::new();
		let off = || ConfigurationValue::from("off");
		configuration.register("test.").declare([
			("bool", Accepts::Bool, ConfigurationValue::Bool(true)),
			("choice", Accepts::Choice { words: &["off", "on"] }, off()),
			("number", Accepts::Number { min: -4.0 }, ConfigurationValue::Float(0.5)),
			("number-or", Accepts::NumberOr { min: 0.0, word: "off" }, off()),
			(
				"whole",
				Accepts::Whole { min: 2, max: 8, step: 2 },
				ConfigurationValue::Integer(4),
			),
			("whole-or", Accepts::WholeOr { word: "off" }, off()),
		]);
		let (inspector, _events, _transforms) = test_inspector(configuration);
		let server = TestServer::new(inspector);

		assert_eq!(
			server.get_json("/configuration/parameters"),
			serde_json::json!([
				{ "name": "test.bool", "accepts": { "type": "bool" }, "value": true },
				{ "name": "test.choice", "accepts": { "type": "choice", "words": ["off", "on"] }, "value": "off" },
				{ "name": "test.number", "accepts": { "type": "number", "min": -4.0 }, "value": 0.5 },
				{ "name": "test.number-or", "accepts": { "type": "number-or", "min": 0.0, "word": "off" }, "value": "off" },
				{ "name": "test.whole", "accepts": { "type": "whole", "min": 2, "max": 8, "step": 2 }, "value": 4 },
				{ "name": "test.whole-or", "accepts": { "type": "whole-or", "word": "off" }, "value": "off" },
			])
		);
	}

	#[test]
	fn http_exposes_parameters_streams_viewport_and_spatial_queries() {
		use crate::configuration::Accepts;
		use crate::inspector::{DebugCameraCommand, RayHitInfo, ViewportSnapshot};
		use crate::simulation::space::Transform;

		let configuration = Configuration::new();
		let port = configuration.register("render.test.");
		port.declare([("bias", Accepts::Number { min: -4.0 }, ConfigurationValue::Float(0.5))]);
		let (inspector, _events, _transforms) = test_inspector(configuration);
		let server = TestServer::new(inspector.clone());

		// Configuration parameter catalog.
		let params = server.get_json("/configuration/parameters");
		assert_eq!(params[0]["name"], "render.test.bias");
		assert_eq!(params[0]["value"], 0.5);

		// Debug data streams snapshot.
		let streams = server.get_json("/streams");
		assert!(streams.is_object());

		// Viewport snapshot & debug camera override/release.
		let camera_handle = Handle::new();
		inspector.viewport_service().publish(ViewportSnapshot {
			window: Some(Handle::new()),
			game_camera: Some(camera_handle),
			active_camera: Some(camera_handle),
			debug_camera_active: false,
			extent: Some([1280, 720]),
			view: None,
		});
		let viewport = server.get_json("/viewport");
		assert_eq!(viewport["active_camera"], camera_handle.id());
		assert_eq!(viewport["extent"], serde_json::json!([1280, 720]));
		assert_eq!(viewport["debug_camera_active"], false);

		server.send(
			"POST",
			"/viewport/camera",
			r#"{"transform":{"position":[1.0,2.0,3.0]}}"#,
			204,
		);
		assert!(matches!(
			inspector.viewport_service().take_debug_camera(),
			Some(DebugCameraCommand::Set { transform, .. }) if transform == Transform::from_position(crate::math::Point::new(1.0, 2.0, 3.0))
		));
		server.send("DELETE", "/viewport/camera", "", 204);
		assert!(matches!(
			inspector.viewport_service().take_debug_camera(),
			Some(DebugCameraCommand::Release)
		));
		server.send("POST", "/viewport/camera", r#"{"release":true}"#, 204);
		assert!(matches!(
			inspector.viewport_service().take_debug_camera(),
			Some(DebugCameraCommand::Release)
		));

		// Screen pick query fulfilled by a background engine thread.
		let picked = Handle::new();
		let pick_inspector = inspector.clone();
		let responder = std::thread::spawn(move || {
			let deadline = std::time::Instant::now() + Duration::from_secs(2);
			while std::time::Instant::now() < deadline {
				let picks = pick_inspector.query_broker().drain_picks();
				if let Some(req) = picks.into_iter().next() {
					assert_eq!(req.pixel, [100, 200]);
					req.complete(Some(picked));
					return;
				}
				std::thread::sleep(Duration::from_millis(2));
			}
			panic!("pick request did not arrive");
		});
		let pick_json = server.post_json(
			"/queries/pick",
			&format!(r#"{{"camera":{},"pixel":[100,200]}}"#, camera_handle.id()),
			200,
		);
		responder.join().expect("pick responder");
		assert_eq!(pick_json["entity"], picked.id());

		// Physics raycast query fulfilled by a background engine thread.
		let ray_inspector = inspector;
		let ray_responder = std::thread::spawn(move || {
			let deadline = std::time::Instant::now() + Duration::from_secs(2);
			while std::time::Instant::now() < deadline {
				let rays = ray_inspector.query_broker().drain_raycasts();
				if let Some(req) = rays.into_iter().next() {
					req.complete(Some(RayHitInfo {
						body: picked.id(),
						distance: 4.5,
						point: [0.0, 0.0, 4.5],
						normal: [0.0, 0.0, -1.0],
					}));
					return;
				}
				std::thread::sleep(Duration::from_millis(2));
			}
			panic!("raycast request did not arrive");
		});
		let ray_json = server.post_json(
			"/queries/raycast",
			r#"{"origin":[0.0,0.0,0.0],"direction":[0.0,0.0,1.0],"max_distance":10.0}"#,
			200,
		);
		ray_responder.join().expect("ray responder");
		assert_eq!(ray_json["hit"]["body"], picked.id());
		assert_eq!(ray_json["hit"]["distance"], 4.5);

		// Scene helpers overlay state over HTTP (`GET /helpers` & `POST /helpers`).
		let initial_helpers = server.get_json("/helpers");
		assert_eq!(initial_helpers["active"], false);
		let updated_helpers = server.post_json(
			"/helpers",
			&format!(
				r#"{{"active":true,"categories":{{"cameras":true,"lights":true,"extents":true}},"selected":{},"hovered":{}}}"#,
				picked.id(),
				camera_handle.id()
			),
			200,
		);
		assert_eq!(updated_helpers["active"], true);
		assert_eq!(updated_helpers["categories"]["cameras"], true);
		assert_eq!(updated_helpers["categories"]["extents"], true);
		assert_eq!(updated_helpers["selected"], picked.id());
		assert_eq!(updated_helpers["hovered"], camera_handle.id());

		// World time control over HTTP (`GET /time` & `POST /time`).
		let initial_time = server.get_json("/time");
		assert_eq!(initial_time["paused"], false);
		assert_eq!(initial_time["scale"], 1.0);
		let paused_time = server.post_json("/time", r#"{"paused":true,"scale":0.5,"step":1,"step_ms":16.0}"#, 200);
		assert_eq!(paused_time["paused"], true);
		assert_eq!(paused_time["scale"], 0.5);
		server.send("POST", "/time", r#"{"scale":-2.0}"#, 400);
		let resumed_time = server.post_json("/time", r#"{"paused":false,"scale":1.0}"#, 200);
		assert_eq!(resumed_time["paused"], false);
		assert_eq!(resumed_time["scale"], 1.0);
	}
}
