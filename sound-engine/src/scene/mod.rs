//! Scene ownership and GPU synchronization.
//!
//! The scene module owns the canonical CPU-side scene and keeps a lazy GPU
//! mirror for ray tracing. Callers mutate `SceneManager`, then request GPU
//! resources through `sync_gpu_if_needed`.

mod gpu;
mod manager;
mod materials;
mod partitions;
mod store;
mod types;
mod validation;

pub use gpu::GpuSceneResources;
pub use manager::SceneManager;
pub use materials::{
    AIR_IMPEDANCE, admittance_from_absorption, limp_panel_admittance,
    peak_random_incidence_absorption,
};
pub use partitions::Partition;
pub use store::SceneStore;
pub use types::{
    BAND_CENTERS_HZ, BAND_COUNT, BandComplex, BandValues, Complex, DiffractionEdge,
    DiffractionEdgeId, Material, MaterialId, MeshAsset, MeshId, ObjectId, SceneDescription,
    SceneObject, SceneUpdate, SceneUpdates, SceneVersion,
};
