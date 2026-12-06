use glam::{Mat4, Vec3};

/// Stable identifier for a triangle mesh asset.
pub type MeshId = u32;

/// Stable identifier for acoustic material parameters.
pub type MaterialId = u32;

/// Stable identifier for an object instance in the scene.
pub type ObjectId = u32;

/// Stable identifier for a manually authored diffraction edge.
pub type DiffractionEdgeId = u32;

/// Monotonic scene revision used to decide when GPU resources are stale.
pub type SceneVersion = u64;

/// CPU-side triangle mesh shared by one or more scene objects.
#[derive(Debug, Clone)]
pub struct MeshAsset {
    /// Application-provided mesh identifier.
    pub id: MeshId,
    /// Vertex positions in mesh-local space.
    pub vertices: Vec<Vec3>,
    /// Optional triangle indices; empty means vertices are consumed as triples.
    pub indices: Vec<u32>,
}

/// Number of octave bands in [`BandValues`], and the most bands a trace can
/// carry (`AcousticsConfig::band_count`).
pub const BAND_COUNT: usize = 8;

/// Octave band centres in hertz of [`BandValues`]. A trace with fewer bands
/// merges neighbouring octaves.
pub const BAND_CENTERS_HZ: [f32; BAND_COUNT] =
    [62.5, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0];

/// One coefficient per octave band of [`BAND_CENTERS_HZ`].
pub type BandValues = [f32; BAND_COUNT];

/// A complex number in single precision.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Complex {
    /// Real part.
    pub re: f32,
    /// Imaginary part.
    pub im: f32,
}

impl Complex {
    /// Zero.
    pub const ZERO: Self = Self::new(0.0, 0.0);

    /// `re + j im`.
    pub const fn new(re: f32, im: f32) -> Self {
        Self {
            re,
            im,
        }
    }

    /// A real number.
    pub const fn real(re: f32) -> Self {
        Self::new(re, 0.0)
    }
}

/// One complex value per octave band of [`BAND_CENTERS_HZ`].
pub type BandComplex = [Complex; BAND_COUNT];

/// Acoustic material parameters referenced by scene objects.
///
/// A surface is described by how easily it gives way to sound, as two
/// normalized admittances per octave band: `Y = rho c / Z`, where `Z` is the
/// impedance (pressure over normal particle velocity) and `rho c` that of air,
/// with phases under the `exp(j omega t)` convention. Any wall that is the same
/// seen from both sides is the sum of two simple responses:
///
/// - the even one, to the same pressure on both faces, which only the faces
///   themselves give way to;
/// - the odd one, to opposite pressures, which also moves the wall as a whole.
///
/// For a plane wave arriving at an angle with cosine `c`, each gives a
/// reflection factor `r = (c - Y) / (c + Y)`, and the surface reflects
/// `R = (r_even + r_odd) / 2` and lets `T = (r_even - r_odd) / 2` through, both
/// complex pressure factors. Equal admittances make the surface opaque; zero
/// makes it rigid. Absorption is what is neither reflected nor let through,
/// `1 - |R|^2 - |T|^2`, which a non-negative real part in both admittances
/// keeps non-negative. A surface whose two admittances differ in any band is
/// transmissive, and must then be a closed mesh whose triangles wind
/// counter-clockwise seen from outside: the sound passes through on entering
/// the object, and leaving it is free.
///
/// In each admittance, the real part is loss: how much of the motion turns
/// into heat; it must not be negative. The imaginary part is how the
/// surface moves without losing energy: negative like a mass, which lags the
/// pressure, positive like a spring, which leads it. So, per band:
///
/// - even real part: how much the faces absorb. For a real admittance the
///   random-incidence absorption is 0.016 at 0.002, 0.073 at 0.01, 0.30 at
///   0.05, 0.49 at 0.1, and peaks at 0.95 at 0.64; larger values absorb less
///   again.
/// - even imaginary part: the faces' springiness or mass; it changes the
///   phase of the reflection and how absorption varies with angle. Tables do
///   not give it, so it is usually zero.
/// - odd real part: the loss while the whole wall moves, which includes the
///   faces' own; usually equal to the even real part.
/// - odd imaginary part: how easily the whole wall moves, which is what lets
///   sound through. A wall that moves as a mass `m` (kg/m^2) at angular
///   frequency `omega` has `-2 rho c / (omega m)`
///   ([`limp_panel_admittance`](super::limp_panel_admittance)). With hard
///   faces, `-0.1` gives a random-incidence transmission loss of 13 dB,
///   `-0.01` 30 dB, `-0.001` 49 dB: about 17 dB more per factor of ten.
///
/// [`Material::from_absorption`] builds an opaque surface from tabulated
/// absorption; `Material::concrete_block_wall` and the other presets give
/// measured walls, doors and windows.
#[derive(Debug, Clone)]
pub struct Material {
    /// Application-provided material identifier.
    pub id: MaterialId,
    /// Normalized admittance to the same pressure on both faces, per octave
    /// band. Its real part must be non-negative.
    pub even_admittance: BandComplex,
    /// Normalized admittance to opposite pressures on the two faces, per
    /// octave band. Its real part must be non-negative.
    pub odd_admittance: BandComplex,
    /// Fraction in `[0, 1]` per octave band of the reflected energy scattered
    /// diffusely (Lambert); the remainder reflects specularly.
    pub scattering: BandValues,
}

/// One placeable object instance in world space.
#[derive(Debug, Clone)]
pub struct SceneObject {
    /// Application-provided object identifier.
    pub id: ObjectId,
    /// Mesh asset instanced by this object.
    pub mesh_id: MeshId,
    /// Acoustic material used by this object.
    pub material_id: MaterialId,
    /// Object-to-world transform used for scene placement and TLAS instances.
    pub transform: Mat4,
    /// Inactive objects stay in CPU state but are excluded from the TLAS.
    pub active: bool,
}

/// Manually authored geometry that can diffract acoustic rays.
/// The edge direction and bisector must permit finite, nonzero f32 normalization.
/// Remove an edge from the scene to disable its diffraction contribution.
#[derive(Debug, Clone)]
pub struct DiffractionEdge {
    /// Application-provided diffraction edge identifier.
    pub id: DiffractionEdgeId,
    /// First endpoint of the finite edge segment in world meters.
    pub start: Vec3,
    /// Second endpoint of the finite edge segment in world meters.
    pub end: Vec3,
    /// Direction perpendicular to the edge bisecting the exterior air wedge.
    /// For a thin screen, points away from the screen into its open continuation.
    pub bisector_dir: Vec3,
    /// Exterior air angle in radians: 3*PI/2 for a solid right-angle corner,
    /// TAU for a zero-thickness screen. Must match the physical mesh faces.
    pub edge_angle_radians: f32,
    /// Width in meters of the exterior virtual strip over the edge.
    ///
    /// Rays crossing the strip pick the edge point beside the crossing and
    /// connect it to the source as an edge source. The width only sets how
    /// many rays sample the edge: wider strips give less noise, at the cost
    /// of more connections. Flat wedges (exterior angle of PI or less) never
    /// diffract.
    pub diffraction_radius: f32,
}

/// Complete scene replacement payload.
#[derive(Debug, Default, Clone)]
pub struct SceneDescription {
    /// Mesh assets available to scene objects.
    pub meshes: Vec<MeshAsset>,
    /// Material table available to scene objects.
    pub materials: Vec<Material>,
    /// Object instances placed in the scene.
    pub objects: Vec<SceneObject>,
    /// Manually authored diffraction edges placed in world space.
    pub diffraction_edges: Vec<DiffractionEdge>,
}

/// Incremental scene changes applied to the canonical CPU store.
#[derive(Debug, Default, Clone)]
pub struct SceneUpdates {
    /// Ordered updates applied atomically to the scene store.
    pub updates: Vec<SceneUpdate>,
}

/// One ordered scene mutation.
#[derive(Debug, Clone)]
pub enum SceneUpdate {
    /// Insert a new mesh asset.
    AddMesh(MeshAsset),
    /// Replace an existing mesh asset and rebuild its GPU geometry.
    ReplaceMesh(MeshAsset),
    /// Remove an unreferenced mesh asset.
    RemoveMesh(MeshId),
    /// Insert a new material.
    AddMaterial(Material),
    /// Replace an existing material.
    ReplaceMaterial(Material),
    /// Remove a material that is not referenced by any object.
    RemoveMaterial(MaterialId),
    /// Insert a new object instance.
    AddObject(SceneObject),
    /// Replace an existing object instance.
    ReplaceObject(SceneObject),
    /// Remove an object instance.
    RemoveObject(ObjectId),
    /// Insert a new manually authored diffraction edge.
    AddDiffractionEdge(DiffractionEdge),
    /// Replace an existing manually authored diffraction edge.
    ReplaceDiffractionEdge(DiffractionEdge),
    /// Remove a manually authored diffraction edge.
    RemoveDiffractionEdge(DiffractionEdgeId),
    /// Replace an object's world transform.
    SetTransform {
        /// Object to mutate.
        id: ObjectId,
        /// New object-to-world transform.
        transform: Mat4,
    },
    /// Include or exclude an object from future GPU TLAS builds.
    SetActive {
        /// Object to mutate.
        id: ObjectId,
        /// New active state.
        active: bool,
    },
    /// Reassign an object to another existing material.
    SetMaterial {
        /// Object to mutate.
        id: ObjectId,
        /// Existing material to use.
        material_id: MaterialId,
    },
}
