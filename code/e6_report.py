"""E6 report: false-alarm rate on photographs from recent phones (2023-2026 models, Wikimedia Commons), per detector,
with the thresholds of E5 (own decision rule, 5% FPR on camera photographs, 5% FPR on GenImage reals), and the
comparison with VISION's native photographs (2012-2016 devices).
Intervals: 95% bootstrap over devices (B = 1,000, seed 0); the VISION comparison resamples both collections' devices
independently.
    anchor/bin/python e6_report.py   -> runs/e6/report.txt, runs/e6/fpr.csv
"""
import csv, os, sys
from pathlib import Path
os.environ.setdefault("DV_FEAT", "mid"); os.environ.setdefault("DV_WORK", "runs/dv2")
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import anchor_pilot as ap
from e1_score import ROOT
from e1_report import NAMES
from e5_report import RELEASED, calib


def scores(name):
    import dejavae as dv
    S = {d: [np.load(ROOT / "runs/e1" / d / f"scores_{name}.npy")] for d in RELEASED
         if (ROOT / "runs/e1" / d / f"scores_{name}.npy").exists()}
    p = ROOT / f"runs/{name}/scores_simlbr_official_seed0.npy"
    if p.exists():
        S["simlbr"] = [np.load(p)]
    rows, idx = dv.rows_of(name); D = dv.scores_for(name, rows, idx)
    if "dv-single" in D:
        S["dvI"] = [D["dv-single"][s][0] for s in (0, 1, 2)]
    return S


def main():
    R6 = list(csv.DictReader(open(ROOT / "runs/e6/manifest.csv"))); dev6 = np.array([r["device"] for r in R6])
    R5 = list(csv.DictReader(open(ROOT / "runs/e5/manifest.csv")))
    src5 = np.array([r["source"] for r in R5]); dev5 = np.array([r["device"] for r in R5])
    S6, S5 = scores("e6"), scores("e5")
    brand = np.array([d.split()[0] if not d.startswith("iPhone") else "Apple" for d in dev6])
    rng = np.random.default_rng(0)

    def draws(dev, sel, B=1000):
        ids = np.where(sel)[0]; devs = sorted(set(dev[ids])); by = {v: ids[dev[ids] == v] for v in devs}
        return [ids] + [np.concatenate([by[devs[k]] for k in rng.integers(0, len(devs), len(devs))]) for _ in range(B)]

    D6 = draws(dev6, np.ones(len(R6), bool)); D5 = draws(dev5, src5 == "nat")

    def fpr(S, th, ix):
        return float(np.mean([(x[ix] > t).mean() * 100 for x, t in zip(S, th)]))

    L = [__doc__.strip().splitlines()[0], f"{len(R6)} photographs from {len(set(dev6))} recent phone models "
         f"({', '.join(f'{b} {int((brand == b).sum())}' for b in sorted(set(brand)))})", ""]
    out = []
    for tname in ("own", "camera", "genimage"):
        L.append(f"=== threshold: {tname}")
        L.append(f"  {'detector':22s}{'recent phones':>22s}{'VISION native':>22s}{'recent - VISION':>24s}   by brand (recent)")
        for d in S6:
            rel = d in RELEASED
            if tname == "own":
                if d == "dvI":
                    continue
                th = [0.0] * len(S6[d])
            else:
                cal = calib(("sb_raw" if rel else "sb_q95") if tname == "camera" else ("genimage_orig" if rel else "genimage_q95"), d)
                th = [ap.conformal_tau(c, 0.05) for c in cal]
            a = np.array([fpr(S6[d], th, ix) for ix in D6]); b = np.array([fpr(S5[d], th, ix) for ix in D5]) if d in S5 else None
            cell = lambda v: f"{v[0]:6.1f} [{np.percentile(v[1:], 2.5):4.1f},{np.percentile(v[1:], 97.5):5.1f}]"
            diff = (a - b) if b is not None else None
            br = "  ".join(f"{x} {fpr(S6[d], th, np.where(brand == x)[0]):.1f}" for x in sorted(set(brand)))
            L.append(f"  {NAMES.get(d, d):22s}{cell(a):>22s}{(cell(b) if b is not None else '-'):>22s}"
                     f"{(f'{diff[0]:+6.1f} [{np.percentile(diff[1:], 2.5):+5.1f},{np.percentile(diff[1:], 97.5):+5.1f}]' if diff is not None else '-'):>24s}   {br}")
            out.append([tname, NAMES.get(d, d), a[0], *np.percentile(a[1:], [2.5, 97.5]),
                        *( [b[0], diff[0], *np.percentile(diff[1:], [2.5, 97.5])] if b is not None else ["", "", "", ""])])
        L.append("")
    txt = "\n".join(L); print(txt); (ROOT / "runs/e6/report.txt").write_text(txt + "\n")
    with open(ROOT / "runs/e6/fpr.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["threshold", "detector", "fpr", "lo", "hi", "vision_native", "diff", "diff_lo", "diff_hi"])
        w.writerows(out)


if __name__ == "__main__":
    main()
