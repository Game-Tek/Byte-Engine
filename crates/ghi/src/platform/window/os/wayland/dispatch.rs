use super::*;

impl wayland_client::Dispatch<wayland_client::protocol::wl_registry::WlRegistry, ()> for Configuration {
	fn event(
		this: &mut Self,
		registry: &wl_registry::WlRegistry,
		event: wl_registry::Event,
		_: &(),
		_: &wayland_client::Connection,
		_: &wayland_client::QueueHandle<Configuration>,
	) {
		let qh = &this.app_data_queue;

		match event {
			wayland_client::protocol::wl_registry::Event::Global {
				name,
				interface,
				version,
			} => match interface.as_str() {
				"wl_compositor" => {
					this.compositor = Some(registry.bind(name, version, qh, ()));
				}
				"xdg_wm_base" => {
					this.xdg_wm_base = Some(registry.bind(name, version, qh, ()));
				}
				"wl_seat" => {
					this.wl_seat = Some(registry.bind(name, version, qh, ()));
				}
				"wl_output" => {
					this.wl_output = Some(registry.bind(name, version, qh, ()));
				}
				"wl_callback" => {
					this.wl_callback = Some(registry.bind(name, version, qh, ()));
				}
				"zwp_relative_pointer_manager_v1" => {
					this.zwp_relative_pointer_manager = Some(registry.bind(name, version, qh, ()));
				}
				"zwp_pointer_constraints_v1" => {
					this.zwp_pointer_constraints = Some(registry.bind(name, version, qh, ()));
				}
				"wp_cursor_shape_manager_v1" => {
					this.cursor_shape_manager = Some(registry.bind(name, version.min(1), qh, ()));
				}
				// Version 3 lets the window ask for a copy, which leaves the files where they are.
				"wl_data_device_manager" => {
					this.data_device_manager = Some(registry.bind(name, version.min(3), qh, ()));
				}
				"zxdg_decoration_manager_v1" => {
					this.decoration_manager = Some(registry.bind(name, version.min(1), qh, ()));
				}
				_ => {}
			},
			wayland_client::protocol::wl_registry::Event::GlobalRemove { .. } => {}
			_ => {}
		}
	}
}

impl wayland_client::Dispatch<wl_region::WlRegion, ()> for AppData {
	fn event(
		_: &mut Self,
		_: &wl_region::WlRegion,
		event: wl_region::Event,
		_: &(),
		_: &wayland_client::Connection,
		_: &wayland_client::QueueHandle<AppData>,
	) {
		match event {
			_ => {}
		}
	}
}

impl wayland_client::Dispatch<wl_callback::WlCallback, ()> for AppData {
	fn event(
		_: &mut Self,
		_: &wl_callback::WlCallback,
		event: wl_callback::Event,
		_: &(),
		_: &wayland_client::Connection,
		_: &wayland_client::QueueHandle<AppData>,
	) {
		match event {
			wl_callback::Event::Done { .. } => {}
			_ => {}
		}
	}
}

impl wayland_client::Dispatch<wl_compositor::WlCompositor, ()> for AppData {
	fn event(
		_: &mut Self,
		_: &wl_compositor::WlCompositor,
		event: wl_compositor::Event,
		_: &(),
		_: &wayland_client::Connection,
		_: &wayland_client::QueueHandle<AppData>,
	) {
		match event {
			_ => {}
		}
	}
}

impl wayland_client::Dispatch<wl_surface::WlSurface, WindowId> for AppData {
	fn event(
		this: &mut Self,
		surface: &wl_surface::WlSurface,
		event: wl_surface::Event,
		id: &WindowId,
		_: &wayland_client::Connection,
		_: &wayland_client::QueueHandle<AppData>,
	) {
		let Some(window) = this.window_mut(*id) else {
			return;
		};

		match event {
			wl_surface::Event::Enter { output } => {
				window.outputs.push(output);
				// The compositor has placed the window. A child would stay above its parent and minimize with it.
				if let Some(toplevel) = window.child.take() {
					toplevel.set_parent(None);
				}
				this.update_window_refresh(*id);
			}
			wl_surface::Event::Leave { output } => {
				window.extent = None;
				window.outputs.retain(|entered| *entered != output);
				this.update_window_refresh(*id);
			}
			// The compositor names the scale for the output the window is on, so it also falls when the window moves to a
			// lower density output, like AppKit's backing scale.
			wl_surface::Event::PreferredBufferScale { factor } => {
				window.scale = factor as _;
				surface.set_buffer_scale(factor);
				surface.commit();
				// The same size in surface units now takes a different number of pixels.
				this.resize_toplevel(*id, 0, 0);
			}
			wl_surface::Event::PreferredBufferTransform { .. } => {}
			_ => {}
		}
	}
}

impl wayland_client::Dispatch<xdg_wm_base::XdgWmBase, ()> for AppData {
	fn event(
		_: &mut Self,
		s: &xdg_wm_base::XdgWmBase,
		event: xdg_wm_base::Event,
		_: &(),
		_: &wayland_client::Connection,
		_: &wayland_client::QueueHandle<AppData>,
	) {
		match event {
			xdg_wm_base::Event::Ping { serial } => {
				s.pong(serial);
			}
			_ => {}
		}
	}
}

impl wayland_client::Dispatch<xdg_surface::XdgSurface, WindowId> for AppData {
	fn event(
		this: &mut Self,
		s: &xdg_surface::XdgSurface,
		event: xdg_surface::Event,
		id: &WindowId,
		_: &wayland_client::Connection,
		_: &wayland_client::QueueHandle<AppData>,
	) {
		match event {
			xdg_surface::Event::Configure { serial } => {
				s.ack_configure(serial);
				if let Some(window) = this.window_mut(*id) {
					window.configured = true;
				}
			}
			_ => {}
		}
	}
}

impl wayland_client::Dispatch<xdg_toplevel::XdgToplevel, WindowId> for AppData {
	fn event(
		this: &mut Self,
		_: &xdg_toplevel::XdgToplevel,
		event: xdg_toplevel::Event,
		id: &WindowId,
		_: &wayland_client::Connection,
		_: &wayland_client::QueueHandle<AppData>,
	) {
		match event {
			xdg_toplevel::Event::WmCapabilities { .. } => {}
			xdg_toplevel::Event::ConfigureBounds { .. } => {
				// Suggested size
			}
			xdg_toplevel::Event::Configure { width, height, .. } => {
				this.resize_toplevel(*id, width, height);
			}
			xdg_toplevel::Event::Close => {
				this.push(*id, Events::Close);
			}
			_ => {}
		}
	}
}

impl wayland_client::Dispatch<zxdg_decoration_manager_v1::ZxdgDecorationManagerV1, ()> for AppData {
	/// The manager sends no events.
	fn event(
		_: &mut Self,
		_: &zxdg_decoration_manager_v1::ZxdgDecorationManagerV1,
		_: zxdg_decoration_manager_v1::Event,
		_: &(),
		_: &wayland_client::Connection,
		_: &wayland_client::QueueHandle<AppData>,
	) {
	}
}

impl wayland_client::Dispatch<zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1, WindowId> for AppData {
	/// The compositor may still choose client-side decorations, which leaves the window undecorated, since the
	/// toplevel can't be handed to libdecor after it was created.
	fn event(
		_: &mut Self,
		_: &zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1,
		_: zxdg_toplevel_decoration_v1::Event,
		_: &WindowId,
		_: &wayland_client::Connection,
		_: &wayland_client::QueueHandle<AppData>,
	) {
	}
}
