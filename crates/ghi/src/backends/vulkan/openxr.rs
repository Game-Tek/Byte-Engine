//! The Vulkan side of the OpenXR runtime: the Vulkan instance and device created through `XR_KHR_vulkan_enable2`,
//! and the session bound to them.
//!
//! The runtime-agnostic part, the frames, views, and input, is [`crate::backends::openxr`]. See
//! [XR](/docs/reference/xr).

use ash::vk::{self, Handle as _};
use openxr as xr;

/// The connection the Vulkan instance and device are created through.
pub(crate) type Connection = crate::backends::openxr::Connection<xr::Vulkan>;
/// The running XR display of a Vulkan context.
pub(crate) type Session = crate::backends::openxr::Session<xr::Vulkan>;
/// The XR display of a Vulkan context, started on first use.
pub(crate) type LazySession = crate::backends::openxr::LazySession<xr::Vulkan>;

/// The sRGB formats a view's images may have, in the order they're preferred. The backend writes only BGRA images.
pub(crate) const VIEW_FORMATS: [u32; 1] = [vk::Format::B8G8R8A8_SRGB.as_raw() as u32];

impl crate::backends::openxr::Connection<xr::Vulkan> {

	/// Creates the Vulkan instance through the runtime, which adds the instance extensions it needs to `create_info`.
	pub(crate) fn create_instance(
		&self,
		entry: &ash::Entry,
		create_info: &vk::InstanceCreateInfo,
	) -> Result<ash::Instance, &'static str> {
		let get_instance_proc_addr = get_instance_proc_addr(entry);
		// SAFETY: `create_info` is a valid instance create info chain for the duration of the call, and the runtime calls
		// back only into the loader's own `vkGetInstanceProcAddr`.
		let raw = unsafe {
			self.instance
				.create_vulkan_instance(self.system, get_instance_proc_addr, std::ptr::from_ref(create_info).cast())
		};
		let raw = match raw {
			Ok(Ok(raw)) => raw,
			Ok(Err(result)) => {
				return Err(super::instance::creation_error(
					vk::Result::from_raw(result),
					"Failed to create a Vulkan instance through the XR runtime",
				));
			}
			Err(_) => return Err("Failed to create a Vulkan instance through the XR runtime"),
		};
		// SAFETY: The runtime returned a live instance created by the loader `entry` wraps.
		Ok(unsafe { ash::Instance::load(entry.static_fn(), vk::Instance::from_raw(raw as u64)) })
	}

	/// Returns the GPU the headset is connected to, which the device must be created on.
	pub(crate) fn physical_device(&self, instance: &ash::Instance) -> Result<vk::PhysicalDevice, &'static str> {
		// SAFETY: `instance` was created through this connection's runtime.
		let raw = unsafe {
			self.instance
				.vulkan_graphics_device(self.system, instance.handle().as_raw() as xr::sys::platform::VkInstance)
		};
		raw.map(|raw| vk::PhysicalDevice::from_raw(raw as u64))
			.or(Err("Failed to find the GPU the headset is connected to"))
	}

	/// Creates the Vulkan device through the runtime, which adds the device extensions it needs to `create_info`.
	pub(crate) fn create_device(
		&self,
		entry: &ash::Entry,
		instance: &ash::Instance,
		physical_device: vk::PhysicalDevice,
		create_info: &vk::DeviceCreateInfo,
	) -> Result<ash::Device, &'static str> {
		// SAFETY: `create_info` is a valid device create info chain for the call, and `physical_device` is the one
		// `Self::physical_device` returned for `instance`.
		let raw = unsafe {
			self.instance.create_vulkan_device(
				self.system,
				get_instance_proc_addr(entry),
				physical_device.as_raw() as xr::sys::platform::VkPhysicalDevice,
				std::ptr::from_ref(create_info).cast(),
			)
		};
		let raw = match raw {
			Ok(Ok(raw)) => raw,
			Ok(Err(result)) => {
				return Err(super::instance::creation_error(
					vk::Result::from_raw(result),
					"Failed to create a Vulkan device through the XR runtime",
				));
			}
			Err(_) => return Err("Failed to create a Vulkan device through the XR runtime"),
		};
		// SAFETY: The runtime returned a live device of `physical_device`.
		Ok(unsafe { ash::Device::load(instance.fp_v1_0(), vk::Device::from_raw(raw as u64)) })
	}
}

/// Returns the loader's `vkGetInstanceProcAddr` in the form OpenXR takes.
fn get_instance_proc_addr(entry: &ash::Entry) -> xr::sys::platform::VkGetInstanceProcAddr {
	// SAFETY: Both are `vkGetInstanceProcAddr` with the same C ABI; OpenXR spells the handle and the result as opaque
	// pointers where ash uses typed handles of the same size.
	unsafe { std::mem::transmute(entry.static_fn().get_instance_proc_addr) }
}

/// The Vulkan objects the session binds to, taken from the device the connection created.
#[derive(Clone, Copy)]
pub(crate) struct GraphicsBinding {
	pub instance: vk::Instance,
	pub physical_device: vk::PhysicalDevice,
	pub device: vk::Device,
	pub queue_family_index: u32,
	pub queue_index: u32,
	/// The index into the device's queue locks of the queue the session submits on.
	pub vk_queue_index: usize,
}


/// Starts the XR session on `binding`'s device and queue.
pub(crate) fn start_session(connection: &Connection, binding: GraphicsBinding) -> Result<Session, xr::sys::Result> {
	let info = xr::vulkan::SessionCreateInfo {
		instance: binding.instance.as_raw() as _,
		physical_device: binding.physical_device.as_raw() as _,
		device: binding.device.as_raw() as _,
		queue_family_index: binding.queue_family_index,
		queue_index: binding.queue_index,
	};
	// SAFETY: The handles are live objects of the device the connection created, and the queue is one of its queues.
	unsafe { Session::new(connection, &info, binding.vk_queue_index) }
}
