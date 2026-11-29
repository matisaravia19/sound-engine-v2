"""Per-octave accuracy of extended BRAS runs against the measured responses.

For every measured pair of a completed setup, averages the seed IRs, applies
the same Genelec on-axis FIR and 130-sample advance as
report_bras_extended.py, and compares octave bands from 63 Hz to 8 kHz:
- early level: energy in the first `--early` seconds,
- total level: energy of the whole simulated length,
- T20 and EDT from the uncorrected Schroeder decay (see `decay`).

Writes <base>/octave-errors.csv (one row per pair and octave) and prints the
mean and RMS errors per setup and octave.
"""

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import fftconvolve

from bras_reference import source_calibration
from report_bras_extended import RATE, ROOT, decay

OCTAVES = [63, 125, 250, 500, 1000, 2000, 4000, 8000]


def octave_levels(wave, seconds):
    """Octave-band energy in dB of the first `seconds` of `wave`."""
    wave = np.array(wave[: round(seconds * RATE)], copy=True)
    fade = min(round(0.003 * RATE), len(wave))
    wave[-fade:] *= np.cos(np.linspace(0, np.pi / 2, fade)) ** 2
    nfft = 2 ** int(np.ceil(np.log2(max(32768, len(wave)))))
    frequency = np.fft.rfftfreq(nfft, 1 / RATE)
    power = abs(np.fft.rfft(wave, nfft)) ** 2
    return np.array(
        [
            10 * np.log10(max(np.sum(power[(frequency >= f / 2**0.5) & (frequency < f * 2**0.5)]), 1e-30))
            for f in OCTAVES
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--prefix", default="CR", help="only setups whose scene starts with this")
    parser.add_argument("--early", type=float, default=0.08)
    parser.add_argument(
        "--calibration", type=Path, default=ROOT / "output/measured-reference-research"
    )
    args = parser.parse_args()
    manifest = json.loads((args.base / "fixtures/manifest.json").read_text(encoding="utf-8"))
    fir = source_calibration(args.calibration)
    advance = json.loads((args.calibration / "source-latency.json").read_text(encoding="utf-8"))[
        "advance_samples"
    ]
    rows = []
    for item in manifest:
        folder = args.base / "full" / item["name"]
        if not item["scene"].startswith(args.prefix) or not (folder / "runs.csv").exists():
            continue
        with h5py.File(ROOT / item["sofa"]) as h:
            for pair in item["pairs"]:
                case = pair["case"]
                raw = np.mean(
                    [np.fromfile(folder / f"{case}-seed{s}.f32", dtype="<f4").astype(float) for s in range(7, 10)],
                    axis=0,
                )
                prediction = fftconvolve(raw, fir)[: len(raw)]
                prediction = np.pad(prediction[advance:], (0, advance))
                actual = np.array(h["Data.IR"][tuple(pair["index"])], dtype=float)
                length = min(len(actual), len(prediction)) / RATE
                early = octave_levels(prediction, args.early) - octave_levels(actual, args.early)
                total = octave_levels(prediction, length) - octave_levels(actual, length)
                for k, f in enumerate(OCTAVES):
                    m_edt, m_t20 = (fit and fit["seconds"] for fit in decay(actual[: round(length * RATE)], f)[1:])
                    p_edt, p_t20 = (fit and fit["seconds"] for fit in decay(prediction[: round(length * RATE)], f)[1:])
                    rows.append(
                        {
                            "setup": item["name"],
                            "case": case,
                            "octave_hz": f,
                            "early_error_db": early[k],
                            "total_error_db": total[k],
                            "measured_t20": m_t20,
                            "simulated_t20": p_t20,
                            "measured_edt": m_edt,
                            "simulated_edt": p_edt,
                        }
                    )
    if not rows:
        raise SystemExit("No completed setups found")
    with (args.base / "octave-errors.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def summary(label, selected):
        print(f"\n== {label} ({len({r['case'] for r in selected})} pairs)")
        print("octave  early mean/rms (dB)  total mean/rms (dB)  T20 meas/sim (s)  T20 err %  EDT err %")
        for f in OCTAVES:
            band = [r for r in selected if r["octave_hz"] == f]
            early = np.array([r["early_error_db"] for r in band])
            total = np.array([r["total_error_db"] for r in band])
            t20 = [(r["measured_t20"], r["simulated_t20"]) for r in band if r["measured_t20"] and r["simulated_t20"]]
            edt = [(r["measured_edt"], r["simulated_edt"]) for r in band if r["measured_edt"] and r["simulated_edt"]]
            t20_text = (
                f"{np.median([m for m, _ in t20]):5.2f}/{np.median([s for _, s in t20]):5.2f}  "
                f"{100 * np.median([(s - m) / m for m, s in t20]):+6.0f}"
                if t20
                else "   --/--        --"
            )
            edt_text = f"{100 * np.median([(s - m) / m for m, s in edt]):+6.0f}" if edt else "    --"
            print(
                f"{f:6d}  {early.mean():+6.2f} / {np.sqrt(np.mean(early**2)):5.2f}      "
                f"{total.mean():+6.2f} / {np.sqrt(np.mean(total**2)):5.2f}     {t20_text}    {edt_text}"
            )

    for setup in dict.fromkeys(r["setup"] for r in rows):
        summary(setup, [r for r in rows if r["setup"] == setup])
    summary("All setups", rows)


if __name__ == "__main__":
    main()
