use super::spatial::ValidatedAcousticQuery;
use crate::acoustics::{AcousticQuery, GpuIrSnapshot};
use crate::core::error::SoundResult;
use crate::scene::SceneVersion;
use glam::Vec3;
use std::collections::VecDeque;

/// Shared public policy for acoustic impulse-response reuse.
pub use crate::core::config::IrCacheConfig;

/// Small GPU IR LRU cache keyed by scene and oriented source/listener state.
///
/// Entries retain reference-counted GPU buffers; eviction releases only the
/// cache's ownership and requires neither readback nor a hit-level snapshot.
pub(super) struct IrCache {
    config: IrCacheConfig,
    // Oldest to most recently used; lookup and eviction share one ordering.
    entries: VecDeque<GpuIrSnapshot>,
}

impl IrCache {
    /// Creates an empty IR cache with the provided reuse policy.
    pub(super) fn new(config: IrCacheConfig) -> SoundResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            entries: VecDeque::new(),
        })
    }

    /// Returns a reusable GPU IR when the full acoustic query remains within tolerance.
    pub(super) fn get_ir(
        &mut self,
        scene_version: SceneVersion,
        query: ValidatedAcousticQuery,
    ) -> Option<GpuIrSnapshot> {
        if !self.is_enabled() {
            return None;
        }

        // The cache is small and reuse depends on exact distances and orientation,
        // so a linear search avoids maintaining an index that cannot decide a hit.
        let index = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.scene_version() == scene_version)
            .filter_map(|(index, entry)| {
                self.reuse_score(entry.query(), query.as_query())
                    .map(|score| (index, score))
            })
            .min_by(|(_, left), (_, right)| left.total_cmp(right))
            .map(|(index, _)| index)?;
        let snapshot = self.entries.remove(index)?;
        self.entries.push_back(snapshot.clone());
        Some(snapshot)
    }

    /// Retains a response using its immutable scene/query provenance as the key,
    /// evicting the least recently used entries beyond `max_entries`.
    pub(super) fn insert_ir(&mut self, snapshot: GpuIrSnapshot) {
        if !self.is_enabled() {
            return;
        }
        self.entries.retain(|entry| {
            entry.scene_version() != snapshot.scene_version() || entry.query() != snapshot.query()
        });
        while self.entries.len() >= self.config.max_entries {
            self.entries.pop_front();
        }
        self.entries.push_back(snapshot);
    }

    /// Drops all cached snapshots.
    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }

    fn is_enabled(&self) -> bool {
        self.config.max_entries > 0
    }

    fn reuse_score(&self, cached: AcousticQuery, requested: AcousticQuery) -> Option<f32> {
        if cached.query_id != requested.query_id {
            return None;
        }
        let source_distance = cached
            .source
            .position
            .distance_squared(requested.source.position);
        let listener_distance = cached
            .listener
            .position
            .distance_squared(requested.listener.position);
        let forward_alignment =
            orientation_alignment(cached.listener.forward, requested.listener.forward);
        let up_alignment = orientation_alignment(cached.listener.up, requested.listener.up);
        let reusable = source_distance.sqrt() <= self.config.reuse_distance_meters
            && listener_distance.sqrt() <= self.config.reuse_distance_meters
            && forward_alignment >= self.config.listener_orientation_dot_threshold
            && up_alignment >= self.config.listener_orientation_dot_threshold;
        reusable.then_some(
            source_distance + listener_distance + (1.0 - forward_alignment) + (1.0 - up_alignment),
        )
    }
}

fn orientation_alignment(left: Vec3, right: Vec3) -> f32 {
    // Queries already have unit axes. Equal axes must match even at threshold 1;
    // f32 normalization and dot products can round to either side of that limit.
    if left == right {
        1.0
    } else {
        left.dot(right).clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/acoustics/cache.rs"]
mod tests;
