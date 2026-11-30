//! Builders of the buffers and samplers the visibility passes and their scene data create.

/// Returns the builder of a storage buffer the CPU writes every frame, one copy per frame in flight, such as a pass's
/// parameters.
pub(crate) fn frame_buffer(name: &str) -> ghi::resources::buffer::Builder<'_> {
	ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
		.name(name)
		.host_access(ghi::HostAccess::Write)
		.copies(ghi::Copies::PerFrame)
}

/// Returns the builder of a storage buffer of `length` elements that only the GPU reads and writes, which starts
/// zeroed.
pub(crate) fn device_buffer(name: &str, length: u32) -> ghi::resources::buffer::Builder<'_> {
	ghi::resources::buffer::Builder::new(ghi::Uses::Storage)
		.name(name)
		.length(length as usize)
}

/// Returns the builder of a buffer each frame copies GPU results into, one copy per frame in flight, so the CPU reads a
/// completed frame's copy while later frames run.
pub(crate) fn readback_buffer(name: &str) -> ghi::resources::buffer::Builder<'_> {
	ghi::resources::buffer::Builder::new(ghi::Uses::TransferDestination)
		.name(name)
		.host_access(ghi::HostAccess::Read)
		.copies(ghi::Copies::PerFrame)
}

/// Returns the builder of a sampler that reads the texel nearest a coordinate in the nearest mip, for passes that fetch
/// or gather texels instead of filtering them.
pub(crate) fn point_sampler() -> ghi::resources::sampler::Builder {
	ghi::resources::sampler::Builder::new()
		.filtering_mode(ghi::FilteringModes::Closest)
		.mip_map_mode(ghi::FilteringModes::Closest)
}

/// Returns [`point_sampler`] with a border outside the image, so lookups past an edge, such as a shadow map's, read no
/// texel of the image.
pub(crate) fn border_sampler() -> ghi::resources::sampler::Builder {
	point_sampler().addressing_mode(ghi::SamplerAddressingModes::Border { integer: false })
}
