"""Run the shared diffraction evaluation on one checkout and collect a summary.

Usage: diffraction_model_eval.py --root CHECKOUT --out DIR [--quick]

Runs, in order and never in parallel (GPU timings are part of the result):
1. diffraction_eval: rigid wedges against exact solutions, 1.25 m and 0.2 m
   strips, three seeds scored separately.
2. cr4_diffraction_eval + diffraction_cr4_eval.py: CR4 with the sandbox's
   inferred edges at sandbox settings (1M rays, 3 bounces), each trace
   against the measured responses, plus build time and spikes.
3. bras_diffraction + bras_reference.py: BRAS RS5 and RS6 (65,536 rays,
   12 seeds, 3 bounces, 1.25 m strips) against measurements.
Writes DIR/summary.json. --quick runs one seed and skips BRAS, for smoke
tests while developing a model.
"""

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np


def run(command, cwd, log):
    with open(log, "w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise SystemExit(f"failed ({result.returncode}): {' '.join(map(str, command))}; see {log}")


def bras_spreads(run_dir):
    spreads = {}
    for f in glob.glob(f"{run_dir}/*-seed*.csv"):
        case = re.sub(r"-seed\d+\.csv$", "", os.path.basename(f))
        data = np.loadtxt(f, delimiter=",", comments="#", skiprows=7)
        spreads.setdefault(case, []).append(float(np.sum(data[:, 2] ** 2)))
    return {c: max(v) / max(min(v), 1e-30) for c, v in spreads.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    python = sys.executable
    scripts = root / "sound-engine/scripts"
    seeds = "1" if args.quick else "3"
    summary = {"root": str(root)}

    for radius in ["1.25", "0.2"]:
        target = out / f"wedge-r{radius}"
        run(
            ["cargo", "run", "-q", "--release", "-p", "sound-engine", "--example",
             "diffraction_eval", "--", "--seeds", seeds, "--radius", radius,
             "--output", str(target)],
            root, out / f"wedge-r{radius}.log",
        )
        summary[f"wedge_r{radius}"] = json.loads((target / "wedge-summary.json").read_text())

    cr4 = out / "cr4"
    run(
        ["cargo", "run", "-q", "--release", "--example", "cr4_diffraction_eval", "--",
         "--seeds", seeds, "--output", str(cr4)],
        root / "sandbox", out / "cr4.log",
    )
    run([python, str(scripts / "diffraction_cr4_eval.py"), str(cr4), "--output",
         str(out / "cr4-score.json")], scripts, out / "cr4-score.log")
    summary["cr4"] = json.loads((out / "cr4-score.json").read_text())
    summary["cr4"]["median_build_ms"] = json.loads((cr4 / "cr4-summary.json").read_text())[
        "median_build_ms"
    ]

    if not args.quick:
        for scene in ["RS5", "RS6"]:
            target = out / f"bras-{scene}"
            target.mkdir(exist_ok=True)
            run(
                ["cargo", "run", "-q", "--release", "-p", "sound-engine", "--example",
                 "bras_diffraction", "--", "--scene", scene, "--rays", "65536", "--seeds",
                 "12", "--bounces", "3", "--radius", "1.25", "--transmission", "false",
                 "--warmups", "1", "--output", str(target)],
                root, out / f"bras-{scene}.log",
            )
            # Its default measurement path is relative to the checkout root.
            run([python, str(scripts / "bras_reference.py"), str(target), "--scene", scene],
                root, out / f"bras-{scene}-reference.log")
            comparison = json.loads(next(target.glob("*-comparison.json")).read_text())
            spreads = bras_spreads(target)
            summary[f"bras_{scene}"] = {
                "mean_pair_band_rmse_db": comparison["mean_pair_band_rmse_db"],
                "worst_seed_energy_spread": max(spreads.values()),
            }

    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
