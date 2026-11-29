//! Tracked source identifiers.

/// Opaque identifier for a tracked source in the engine that created it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SoundSourceId(
    /// Monotonic engine-local value; never reused after source removal.
    pub(crate) u64,
);

impl std::fmt::Display for SoundSourceId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(formatter)
    }
}
