"""Octave-band energy of measured vs exact IRs for the analytical benchmark cases.

Usage: exact_band_errors.py DIR, where DIR holds the acoustic_method_benchmark
CSV as results.csv and its --ir-dir output in DIR/irs (seeds 7-9). The exact
IR is rebuilt from the exported paths with band-limited delays. Prints the
energy error per octave band, broadband, the peak-time error and the median
warm trace time, and writes them to DIR/band_errors.csv.
"""
import csv, sys
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
d = Path(sys.argv[1]); rate = 48000
bands = [125, 250, 500, 1000, 2000, 4000, 8000]
def band(x, f):
    sos = butter(4, [f / 2**0.5, min(f * 2**0.5, rate / 2 * 0.99)], btype="band", fs=rate, output="sos")
    return sosfiltfilt(sos, x)
rows = list(csv.DictReader(open(d / "results.csv")))
SAMPLES = 16384
def sinc_ir(path):
    # Band-limited fractional delays (Kaiser-windowed sinc, 64 taps), so the
    # reference keeps its high frequencies, unlike two-tap interpolation.
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    position = data[:, 0] / 343.0 * rate
    amplitude = data[:, 1] / np.maximum(data[:, 0], 1e-9)
    ir = np.zeros(SAMPLES + 64)
    base = np.floor(position).astype(int)
    window = np.kaiser(64, 8.0)
    for tap in range(-31, 33):
        index = base + tap
        weight = np.sinc(index - position) * window[tap + 31]
        keep = (index >= 0) & (index < SAMPLES)
        np.add.at(ir, index[keep], amplitude[keep] * weight[keep])
    return ir[:SAMPLES]
cases = list(dict.fromkeys(r["case"] for r in rows))
print(f"{'case':32s}" + "".join(f"{b:>7d}" for b in bands) + "   broadband  peak_ms  warm_ms")
out = []
for case in cases:
    exact = sinc_ir(d / "irs" / f"{case}-paths.csv")
    errs = []; broad = []; onset = []
    for seed in (7, 8, 9):
        m = np.fromfile(d / "irs" / f"{case}-seed{seed}-measured.f32", dtype=np.float32).astype(np.float64)
        errs.append([10 * np.log10(np.sum(band(m, f)**2) / np.sum(band(exact, f)**2)) for f in bands])
        broad.append(10 * np.log10(np.sum(m**2) / np.sum(exact**2)))
        onset.append((np.argmax(np.abs(m)) - np.argmax(np.abs(exact))) / rate * 1000)
    e = np.mean(errs, axis=0)
    warm = np.median([float(r["warm_gpu_ms"]) for r in rows if r["case"] == case])
    print(f"{case:32s}" + "".join(f"{v:+7.2f}" for v in e) + f"   {np.mean(broad):+7.2f}   {np.mean(onset):+7.3f}  {warm:7.2f}")
    out.append([case, *e, np.mean(broad), np.mean(onset), warm])
with open(d / "band_errors.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["case", *[f"{b}Hz_db" for b in bands], "broadband_db", "peak_ms", "warm_ms"]); w.writerows(out)
