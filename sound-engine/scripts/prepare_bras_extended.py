"""Prepare the BRAS v3 fixtures the bench's measured group reads.

Run download_bras_reference.ps1, prepare_bras_reference.py and
download_bras_extended.py first. Writes, under the fixtures directory:

- `<setup>.scene` and `<setup>.csv`: geometry, materials and positions
  (RS5 and RS6 get no `.scene`: the bench builds them, in
  `bench/src/scenes/bras.rs`);
- `measured/<case>.f32`: each measured response, little-endian float32 at
  44.1 kHz (pairs without a valid measurement are left out);
- `source.f32`: the Genelec on-axis FIR scaled to 80 dB SPL at 1 kHz and 2 m;
- `setups.csv`: per setup, the reflection order, the comparison window in
  seconds and the fixed source advance in samples.

Then run `cargo run --release -p bench -- --bras <fixtures directory>`.

Geometry uses source drawings or the original SketchUp mesh, never measured IRs.
Materials are given per traced octave band (62.5 Hz to 8 kHz) from the
arithmetic mean of the published third-octave coefficients inside each octave.
The engine's materials are the same at every angle, so each one takes the
absorption BRAS gives for it (documentation, Table 5): room materials and
floor tiles their tabulated values, MDF boards their normal-incidence tube
measurement, and the stone-wool absorber, measured at 0 (tube), 30, 45 and
60 degrees, the mean of the angles valid in each band.
"""

import csv
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "output/measured-reference-research"
OUT = ROOT / "output/bras-extended-20260909"
DATA = OUT / "data"
FIX = OUT / "fixtures"
# Octave centres traced by the engine (BAND_CENTERS_HZ in the scene module).
OCTAVES = [62.5, 125, 250, 500, 1000, 2000, 4000, 8000]
# The stone-wool absorber, measured at several angles of incidence: one file
# per angle, all with the same scattering coefficients.
ABSORBER = "mat_RockFonSonarG"
ABSORBER_ANGLES = [0, 30, 45, 60]
# Frequency ranges in which BRAS documents each measurement as valid (Table 5):
# the normal-incidence impedance tube and the angle-dependent in-situ method.
TUBE_RANGE = (100, 4000)
IN_SITU_RANGE = (300, 15000)
# Setups whose geometry the bench builds itself, with transmission the scene
# format cannot express.
BENCH_BUILT = {"RS5", "RS6"}


def octave_bands(name):
    """Absorption and scattering per traced octave from a BRAS material file."""
    data = np.loadtxt(OUT / "materials" / f"{name}.csv", delimiter=",")
    # The three nominal third-octave centres inside each octave.
    bands = np.array(
        [
            np.clip(
                data[1:3, (data[0] >= f / 2**0.5) & (data[0] < f * 2**0.5)].mean(axis=1),
                0,
                1,
            )
            for f in OCTAVES
        ]
    )
    return bands[:, 0], bands[:, 1]


def absorber_absorption():
    """Per-octave absorption of the stone-wool absorber from its four angles.

    A band takes the mean of the measurements whose documented valid range
    holds its centre, or the tube's value where none does (below 100 Hz,
    where BRAS extrapolated).
    """
    alpha = np.array([octave_bands(f"{ABSORBER}_{a:02d}deg")[0] for a in ABSORBER_ANGLES])
    absorption = []
    for band, f in enumerate(OCTAVES):
        valid = [
            i
            for i, angle in enumerate(ABSORBER_ANGLES)
            if (TUBE_RANGE if angle == 0 else IN_SITU_RANGE)[0]
            <= f
            <= (TUBE_RANGE if angle == 0 else IN_SITU_RANGE)[1]
        ]
        absorption.append(alpha[valid, band].mean() if valid else alpha[0, band])
    return np.array(absorption)


class Fixture:
    """Own one text fixture with engine-coordinate triangles and edge proxies."""

    def __init__(self):
        self.lines, self.materials, self.triangles, self.edges = [], {}, [], []

    def material(self, name):
        if name not in self.materials:
            mid = len(self.materials) + 1
            entry = {"id": mid}
            if name == ABSORBER:
                alpha = absorber_absorption()
                _, scatter = octave_bands(f"{ABSORBER}_00deg")
            else:
                alpha, scatter = octave_bands(name)
            entry["absorption"] = alpha.tolist()
            entry["scattering"] = scatter.tolist()
            values = " ".join(f"{v:.9g}" for v in [*alpha, *scatter])
            self.lines.append(f"material {mid} {values}")
            self.materials[name] = entry
        return self.materials[name]["id"]

    def tri(self, points, material):
        points = np.array(points)
        mid = self.material(material)
        self.lines.append("tri " + str(mid) + " " + " ".join(f"{v:.9g}" for v in points.ravel()))
        self.triangles.append(points.tolist())

    def quad(self, points, material):
        for indices in [[0, 1, 2], [0, 2, 3]]:
            self.tri(np.array(points)[indices], material)

    def edge(self, a, b, bisector, angle=2 * np.pi):
        d = np.array(bisector, dtype=float)
        d /= np.linalg.norm(d)
        values = [*a, *b, *d, angle, 1.25]
        self.lines.append("edge " + " ".join(f"{v:.9g}" for v in values))
        self.edges.append(values)

    def plate(self, x, y0, y1, z0, z1, material):
        p = np.array([[x, y0, z0], [x, y1, z0], [x, y1, z1], [x, y0, z1]])
        self.quad(p, material)
        for i in range(4):
            a, b = p[i], p[(i + 1) % 4]
            self.edge(a, b, (a + b) / 2 - p.mean(0))

    def floor(self, y=0):
        self.quad([[-20, y, -20], [20, y, -20], [20, y, 20], [-20, y, 20]], "mat_Tiles")

    def block(self, x0, x1, height, z0, z1, y0=0):
        m = "mat_MDF12mm_plane_00deg"
        top = y0 + height
        self.quad([[x0, y0, z0], [x0, top, z0], [x0, top, z1], [x0, y0, z1]], m)
        self.quad([[x1, y0, z0], [x1, top, z0], [x1, top, z1], [x1, y0, z1]], m)
        self.quad([[x0, top, z0], [x1, top, z0], [x1, top, z1], [x0, top, z1]], m)
        for z in [z0, z1]:
            self.quad([[x0, y0, z], [x1, y0, z], [x1, top, z], [x0, top, z]], m)
        for x, s in [(x0, -1), (x1, 1)]:
            self.edge([x, top, z0], [x, top, z1], [s, 1, 0], 1.5 * np.pi)
            for z, t in [(z0, -1), (z1, 1)]:
                self.edge([x, y0, z], [x, top, z], [s, 0, t], 1.5 * np.pi)
        for z, t in [(z0, -1), (z1, 1)]:
            self.edge([x0, top, z], [x1, top, z], [0, 1, t], 1.5 * np.pi)


def geometry(scene, variant):
    f = Fixture()
    notes = []
    if scene == "RS1":
        if variant == "Rigid":
            f.floor()
        elif variant == "Absorbing":
            f.floor(-0.02)
            f.quad(
                [[3.397, 0, 0.881], [7.603, 0, 0.881], [7.603, 0, 5.089], [3.397, 0, 5.089]],
                ABSORBER,
            )
            notes.append(
                "SOFA heights retained; geometry translated -20 mm to the absorber top reference. Absorber 4.206 x 4.208 m footprint; absorption the mean of the absorber's valid measured angles."
            )
        else:
            f.floor(-0.24)
            for i in range(33):
                x = 3.505 + i * 0.121
                f.block(x, x + 0.12, 0.12 if i % 2 == 0 else 0.24, 0.915, 5.055, y0=-0.24)
            notes.append(
                "SOFA heights retained; diffuser translated -240 mm to its top reference. 33 alternating 120/240 mm profiles, 1 mm gaps, hollow profiles represented by outer surfaces; no transmission."
            )
    elif scene == "RS2":
        size = 1 if variant.startswith("1m") else 2
        m = (
            ABSORBER
            if variant.endswith("absorbing")
            else "mat_MDF25mmA_plane_00deg"
        )
        f.plate(0, 1.02 - size / 2, 1.02 + size / 2, -size / 2, size / 2, m)
        notes.append(
            "25 mm plate represented by its front plane and four thin-screen edges; supporting stand omitted as allowed by BRAS documentation. Absorber absorption the mean of its valid measured angles."
        )
    elif scene == "RS3":
        for x in [0, 10]:
            f.plate(x, 0.02, 2.02, -1, 1, "mat_MDF25mmA_plane_00deg")
        notes.append(
            "Two 2 m plates 10 m apart, front-face thin-screen approximation; stands omitted. Source is directional in the measurement and omnidirectional in this runtime."
        )
    elif scene == "RS4":
        j = json.loads((DATA / scene / f"geometry-{variant}.json").read_text())
        # Preserve surveyed panel offsets/rotations. Select their front faces;
        # source and microphone visualization meshes are deliberately excluded.
        faces = [
            np.array(t["vertices"])
            for t in j["triangles"]
            if t["material"] == "MDF12mm" and np.max(np.abs(np.array(t["vertices"])[:, 0])) < 1e-6
        ]
        assert len(faces) == 18
        boundaries = {}
        for p in faces:
            f.tri(p, "mat_MDF25mmA_plane_00deg")
            for i in range(3):
                a, b = p[i], p[(i + 1) % 3]
                key = tuple(sorted([tuple(np.round(a, 6)), tuple(np.round(b, 6))]))
                boundaries.setdefault(key, []).append(p.mean(0))
        for (a, b), centers in boundaries.items():
            if len(centers) == 1:
                a, b = np.array(a), np.array(b)
                d = (a + b) / 2 - centers[0]
                tangent = (b - a) / np.linalg.norm(b - a)
                d -= np.dot(d, tangent) * tangent
                f.edge(a, b, d)
        assert len(f.edges) == 36
        notes.append(
            "Nine surveyed panel front faces imported from SketchUp; 25 mm thickness approximated by thin screens. Original MDF12mm visual material tag mapped to documented 25 mm MDF material."
        )
    elif scene == "RS7":
        f.floor()
        for i in range(15):
            x = 3.958 + i * 0.34
            f.block(x - 0.06, x + 0.06, 0.24, 2.985 - 2.07, 2.985 + 2.07)
        notes.append(
            "15 hollow blocks represented by outer surfaces; 0.22 m clear spacing. Current runtime permits at most two diffraction events, even when the interaction budget is larger."
        )
    else:
        suffix = variant[-1] if scene == "CR1" else ""
        j = json.loads((DATA / scene / f"geometry{suffix}.json").read_text())
        for t in j["triangles"]:
            material = t["material"]
            if material == "unassigned":
                assert scene == "CR1" and suffix == "1"
                material = "mat_CR1_concrete"
            f.tri(t["vertices"], material)
        notes.append(
            "Original surveyed room geometry and initial_estimates materials; no measured-decay fitted materials. Room diffraction edges not authored here: the bench infers them from the mesh. Genelec directivity omitted; on-axis FIR retained."
        )
        if scene == "CR1":
            notes.append(
                "DoorAngle1 unassigned 17.3028 m2 wall uses concrete, matching the same wall in DoorAngle3."
            )
    return f, notes


def source_fir():
    """The measured on-axis FIR scaled to 80 dB SPL at 1 kHz and 2 m."""
    with (REFERENCE / "genelec-on-axis.csv").open() as stream:
        row = stream.readline().strip().split(",")
    assert row[0] == "P000T000"
    fir = np.array([float(v) for v in row[1:] if v])
    response_1khz = np.sum(fir * np.exp(-2j * np.pi * 1000 * np.arange(len(fir)) / 44100))
    return fir * (2 * 20e-6 * 10 ** (80 / 20) / abs(response_1khz))


def window_seconds(scene):
    """Early-response window that keeps later chamber contamination out."""
    return 0.25 if scene == "RS3" else (0.08 if scene.startswith("CR") else 0.04)


def main():
    (FIX / "measured").mkdir(parents=True, exist_ok=True)
    source_fir().astype("<f4").tofile(FIX / "source.f32")
    advance = json.loads((REFERENCE / "source-latency.json").read_text(encoding="utf-8"))
    assert advance["sample_rate"] == 44100
    setups = []
    manifest = []
    for scene in ["RS1", "RS3", "RS2", "RS4", "RS5", "RS6", "RS7", "CR2", "CR1", "CR3", "CR4"]:
        # prepare_bras_reference.py extracts RS5 and RS6 elsewhere.
        folder = REFERENCE / scene if scene in BENCH_BUILT else DATA / scene
        for sofa in sorted(folder.glob("*RIRs*.sofa")):
            if "Dodecahedron" in sofa.name:
                continue
            variant = sofa.stem.replace(scene + "_RIRs", "").strip("_").replace("_Genelec8020c", "")
            if variant == "Genelec8020c":
                variant = "room"
            if not variant:
                variant = "default"
            name = scene + "_" + variant
            if scene in BENCH_BUILT:
                f, notes = None, ["Geometry, edges and mass-law transmission built by the bench."]
            else:
                f, notes = geometry(scene, variant)
                (FIX / f"{name}.scene").write_text("\n".join(f.lines) + "\n")
            pairs = []
            with h5py.File(sofa) as h:
                assert int(h["Data.SamplingRate"][0]) == 44100
                if scene.startswith("RS"):
                    for i in range(len(h["EmitterID"])):
                        ls, mp = int(h["EmitterID"][i, 0]), int(h["ReceiverID"][i, 0])
                        pairs.append(
                            {
                                "case": f"{name}_LS{ls}_MP{mp}",
                                "index": [i, 0],
                                "source": h["EmitterPosition"][0, :, i][[0, 2, 1]].tolist(),
                                "receiver": h["ReceiverPosition"][0, :, i][[0, 2, 1]].tolist(),
                            }
                        )
                else:
                    for r in range(h["Data.IR"].shape[1]):
                        for e in range(h["Data.IR"].shape[2]):
                            ls, mp = int(h["EmitterID"][e, 0]), int(h["ReceiverID"][r, 0])
                            pairs.append(
                                {
                                    "case": f"{name}_LS{ls}_MP{mp}",
                                    "index": [0, r, e],
                                    "source": h["EmitterPosition"][e, :, 0][[0, 2, 1]].tolist(),
                                    "receiver": h["ReceiverPosition"][r, :, 0][[0, 2, 1]].tolist(),
                                }
                            )
                samples = h["Data.IR"].shape[-1]
                for p in pairs:
                    measured = np.asarray(h["Data.IR"][tuple(p["index"])], dtype=np.float64)
                    if np.all(np.isfinite(measured)) and np.any(measured):
                        measured.astype("<f4").tofile(FIX / "measured" / f"{p['case']}.f32")
            with (FIX / f"{name}.csv").open("w", newline="") as stream:
                w = csv.writer(stream)
                w.writerow(["case", "sx", "sy", "sz", "rx", "ry", "rz"])
                for p in pairs:
                    w.writerow([p["case"], *p["source"], *p["receiver"]])
            # Full recorded duration is retained; path length is still bounded
            # by the runtime interaction count, a limit reported in decay tests.
            duration = samples / 44100
            manifest.append(
                {
                    "name": name,
                    "scene": scene,
                    "variant": variant,
                    "sofa": str(sofa.relative_to(ROOT)),
                    "seconds": duration,
                    "bounces": 30 if scene.startswith("CR") or scene == "RS3" else 3,
                    "pairs": pairs,
                    "materials": f.materials if f else None,
                    "notes": notes,
                    "triangles": len(f.triangles) if f else None,
                    "edges": len(f.edges) if f else None,
                }
            )
            setups.append(
                [name, manifest[-1]["bounces"], window_seconds(scene), advance["advance_samples"]]
            )
            print(name, len(pairs), "pairs")
    (FIX / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (FIX / "setups.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["setup", "bounces", "window", "advance"])
        w.writerows(setups)


if __name__ == "__main__":
    main()
