//! Validation of authored records before scene storage or incremental replacement.

use super::types::{Complex, DiffractionEdge, Material, MeshAsset};
use crate::core::error::{SoundError, SoundResult};

/// Checks complete triangle data and valid indices before storing a mesh.
pub(super) fn validate_mesh(mesh: &MeshAsset) -> SoundResult<()> {
    crate::core::geometry::validate_triangle_mesh(
        &mesh.vertices,
        (!mesh.indices.is_empty()).then_some(mesh.indices.as_slice()),
    )
}

/// Tolerance on `|R + T|^2 <= 1` and `|R - T|^2 <= 1`, for factors built in
/// single precision from fractions that sum to one.
const ENERGY_TOLERANCE: f32 = 1.0e-5;

/// Checks finite scattering in the unit interval and finite factors that do
/// not give back more energy than arrives.
///
/// A material is the same seen from either side, so per band it scatters
/// with the two-port matrix `[[R, T], [T, R]]`. Sound arriving on both faces
/// in phase meets `R + T`, and in opposition `R - T`; any other arrival is a
/// mix of the two. The material is passive when neither gives back more than
/// arrives. Their average is `|R|^2 + |T|^2`, which alone would let a real
/// `R` and `T` with `|R|^2 + |T|^2 = 1` return `(|R| + |T|)^2 > 1`.
pub(super) fn validate_material(material: &Material) -> SoundResult<()> {
    if material
        .scattering
        .iter()
        .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
    {
        return Err(SoundError::invalid_argument(format!(
            "Material {} scattering must be finite and in [0, 1]",
            material.id
        )));
    }
    for (reflection, transmission) in material.reflection.iter().zip(&material.transmission) {
        let in_phase = Complex::new(
            reflection.re + transmission.re,
            reflection.im + transmission.im,
        );
        let opposed = Complex::new(
            reflection.re - transmission.re,
            reflection.im - transmission.im,
        );
        let passive = [in_phase, opposed].iter().all(|factor| {
            let energy = factor.norm_sqr();
            energy.is_finite() && energy <= 1.0 + ENERGY_TOLERANCE
        });
        if !passive {
            return Err(SoundError::invalid_argument(format!(
                "Material {} reflection and transmission must be finite and keep |R + T| and |R - T| at most 1",
                material.id
            )));
        }
    }
    Ok(())
}

/// Checks finite edge geometry whose direction and bisector can be normalized in f32.
pub(super) fn validate_diffraction_edge(edge: &DiffractionEdge) -> SoundResult<()> {
    if !edge.start.is_finite() || !edge.end.is_finite() {
        return Err(SoundError::invalid_argument(format!(
            "Diffraction edge {} endpoints must be finite",
            edge.id
        )));
    }
    // Finite endpoints can still overflow when subtracted or squared for normalization.
    let direction = edge.end - edge.start;
    let direction_length_squared = direction.length_squared();
    if !direction_length_squared.is_finite() || direction_length_squared <= f32::EPSILON {
        return Err(SoundError::invalid_argument(format!(
            "Diffraction edge {} direction must have finite, nonzero length",
            edge.id
        )));
    }
    let bisector_length_squared = edge.bisector_dir.length_squared();
    if !bisector_length_squared.is_finite() || bisector_length_squared <= f32::EPSILON {
        return Err(SoundError::invalid_argument(format!(
            "Diffraction edge {} bisector must be finite and nonzero",
            edge.id
        )));
    }
    let edge_dir = direction.normalize();
    let bisector = edge.bisector_dir.normalize();
    if edge_dir.cross(bisector).length_squared() <= 1.0e-6 {
        return Err(SoundError::invalid_argument(format!(
            "Diffraction edge {} bisector must not be parallel to the edge",
            edge.id
        )));
    }
    if !edge.edge_angle_radians.is_finite()
        || !(std::f32::consts::PI..=std::f32::consts::TAU).contains(&edge.edge_angle_radians)
    {
        return Err(SoundError::invalid_argument(format!(
            "Diffraction edge {} angle must be finite and in [PI, 2*PI]",
            edge.id
        )));
    }
    if !edge.diffraction_radius.is_finite() || edge.diffraction_radius <= 0.0 {
        return Err(SoundError::invalid_argument(format!(
            "Diffraction edge {} radius must be finite and > 0",
            edge.id
        )));
    }
    Ok(())
}
