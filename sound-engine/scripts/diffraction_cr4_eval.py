"""Score CR4 traces with inferred edges against the measured BRAS responses.

Usage: diffraction_cr4_eval.py IR_DIR [--output JSON]

IR_DIR holds cr4_diffraction_eval output (mono 44.1 kHz, seeds 7+). Unlike the
BRAS reports, seeds are not averaged: a listener hears one trace, so every
trace is scored on its own. Uses the same fixed Genelec on-axis FIR and
130-sample advance as the BRAS reports; nothing is fitted. Absolute errors
include the room model's own approximations (materials, source directivity),
so compare models by their differences, and against a run without edges.
"""

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import butter, fftconvolve, sosfiltfilt

from bras_reference import source_calibration
from report_bras_extended import RATE, levels

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/bras-extended-20260909"
WINDOW = 0.08


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ir_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = json.loads((OUT / "fixtures/manifest.json").read_text(encoding="utf-8"))
    item = next(m for m in manifest if m["name"] == "CR4_room")
    calibration = ROOT / "output/measured-reference-research"
    fir = source_calibration(calibration)
    advance = json.loads((calibration / "source-latency.json").read_text())["advance_samples"]
    runs = list(csv.DictReader((args.ir_dir / "runs.csv").open(encoding="utf-8")))
    seeds = sorted({int(r["seed"]) for r in runs})
    peaks = [float(r["peak_over_direct"]) for r in runs]
    sos = butter(4, [100, 1800], fs=RATE, btype="bandpass", output="sos")

    band_rmse, early_db, late_db, spreads = [], [], [], []
    with h5py.File(ROOT / item["sofa"]) as h:
        for pair in item["pairs"]:
            actual = np.array(h["Data.IR"][tuple(pair["index"])], dtype=float)
            measured_levels = levels(actual, WINDOW)
            af = sosfiltfilt(sos, actual)
            start, stop = round(WINDOW * RATE), None
            measured_early = np.sum(af[:start] ** 2)
            pair_early = []
            for seed in seeds:
                raw = np.fromfile(args.ir_dir / f"{pair['case']}-seed{seed}.f32", dtype="<f4")
                raw = raw.astype(float)
                prediction = fftconvolve(raw, fir)[: len(raw)]
                prediction = np.pad(prediction[advance:], (0, advance))
                error = levels(prediction, WINDOW) - measured_levels
                band_rmse.append(float(np.sqrt(np.mean(error**2))))
                pf = sosfiltfilt(sos, prediction)
                n = min(len(af), len(pf))
                early = 10 * np.log10(np.sum(pf[:start] ** 2) / measured_early)
                late = 10 * np.log10(np.sum(pf[start:n] ** 2) / np.sum(af[start:n] ** 2))
                early_db.append(float(early))
                late_db.append(float(late))
                pair_early.append(float(early))
            spreads.append(max(pair_early) - min(pair_early))

    def stats(values):
        values = np.array(values)
        return {
            "mean": float(np.mean(values)),
            "max_abs": float(np.max(np.abs(values))),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }

    summary = {
        "traces": len(band_rmse),
        "band_rmse_db": stats(band_rmse),
        "early_energy_error_db": stats(early_db),
        "late_energy_error_db": stats(late_db),
        "early_seed_spread_db": {"median": float(np.median(spreads)), "max": float(np.max(spreads))},
        "peak_over_direct": {"median": float(np.median(peaks)), "max": float(np.max(peaks))},
    }
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
