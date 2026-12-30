pub mod command_buffer;
pub mod context;
pub mod device;
mod dred;
pub mod factory;
pub mod frame;
pub mod instance {
	use crate::{QueueHandle, QueueSelection, device::Features};

	/// The `Instance` struct provides the entry point for creating an independently configured DX12 device.
	pub struct Instance;

	impl Instance {
		/// Creates a DX12 instance that defers runtime and validation configuration until device creation.
		pub fn new(_settings: Features) -> Result<Self, &'static str> {
			Ok(Self)
		}

		/// Creates a DX12 device and the requested queues.
		pub fn create_device(
			&mut self,
			settings: Features,
			queues: &mut [(QueueSelection, &mut Option<QueueHandle>)],
		) -> Result<super::Device, &'static str> {
			super::Device::new(settings, queues)
		}
	}
}
mod io;
mod pacing;
pub mod queue;
pub(crate) mod ray_tracing;

pub use self::command_buffer::{CommandBufferRecording, ComputeCommandBufferRecording};
pub use self::context::Context;
pub(crate) use self::context::Synchronizer;
pub use self::device::Device;
pub use self::factory::{ComputePipeline, DetachedImage, Factory, RasterPipeline, RayTracingPipeline, SharedBuffer};
pub use self::frame::Frame;
pub use self::instance::Instance;
pub use self::io::{GDeflateEncoder, ResourceIoQueue, ResourceIoTicket};
pub use self::queue::{Execution, FramePlan, Queue};

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn dxil_cache_path_changes_with_the_loaded_dxc_commit() {
		let first = Factory::hlsl_dxil_cache_path("dxc-1.9-5402-first", "source", "main", "cs_6_9")
			.expect("Expected a DXIL cache path for the first compiler identity");
		let second = Factory::hlsl_dxil_cache_path("dxc-1.9-5403-second", "source", "main", "cs_6_9")
			.expect("Expected a DXIL cache path for the second compiler identity");

		assert_ne!(first.file_name(), second.file_name());
	}

	#[test]
	fn agility_sdk_path_uses_the_deployed_default_and_validates_overrides() {
		assert_eq!(Device::agility_sdk_path(None).unwrap().to_bytes(), b".\\D3D12\\");
		assert_eq!(
			Device::agility_sdk_path(Some("C:\\byte-engine\\agility")).unwrap().to_bytes(),
			b"C:\\byte-engine\\agility\\"
		);
		assert_eq!(
			Device::agility_sdk_path(Some("C:\\byte-engine\\agility\\"))
				.unwrap()
				.to_bytes(),
			b"C:\\byte-engine\\agility\\"
		);
		assert!(Device::agility_sdk_path(Some("")).is_err());
		assert!(Device::agility_sdk_path(Some("D3D12\0payload")).is_err());
	}

	#[test]
	fn texture3d_uav_uses_the_selected_mip_depth() {
		let descriptor = Context::descriptor_texture_uav_desc(
			windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
			crate::TextureViewTypes::Texture3D,
			::utils::Extent::new(16, 8, 9),
			true,
			1,
			None,
			Some(2),
		);

		assert_eq!(
			descriptor.ViewDimension,
			windows::Win32::Graphics::Direct3D12::D3D12_UAV_DIMENSION_TEXTURE3D
		);
		let texture = unsafe { descriptor.Anonymous.Texture3D };
		assert_eq!(texture.MipSlice, 2);
		assert_eq!(texture.FirstWSlice, 0);
		assert_eq!(texture.WSize, 2);
	}
}
