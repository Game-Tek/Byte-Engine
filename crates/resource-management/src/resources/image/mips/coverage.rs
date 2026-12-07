//! Provide the BESL alpha-coverage histogram and scaling kernels that keep alpha-tested mip chains on the GPU.

/// The BESL source of the coverage histogram (and buffer clear) compute kernel.
pub(crate) const COVERAGE_HISTOGRAM_KERNEL: &str = include_str!("coverage_histogram.besl");

/// The BESL source of the coverage threshold-solve and in-place scaling compute kernel.
pub(crate) const COVERAGE_SCALE_KERNEL: &str = include_str!("coverage_scale.besl");

/// Number of 32-bit bins in one 8-bit level histogram.
pub(crate) const HISTOGRAM_BINS: u32 = 256;

/// Maximum mip levels a single pyramid holds (up to 32768 × 32768).
pub(crate) const MAX_COVERAGE_LEVELS: u32 = 16;

/// Workgroup edge length for the 16×16 histogram and scale dispatches (256 lanes = 1 lane per histogram bin).
pub(crate) const COVERAGE_WORKGROUP_SIZE: u32 = 16;
