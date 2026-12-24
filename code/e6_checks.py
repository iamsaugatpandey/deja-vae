"""E6 post hoc checks (Section 4.3): do cropping, JPEG compression or image size explain the false alarms on recent
phone photographs? Own decision rule (score > 0), released detectors and SimLBR (seed 0).
  native size: the photograph's size pair occurs >= 3 times for its model, is among the model's 3 most common, and is 4:3.
  JPEG quantization: mean of the luma quantization table; recent photographs reweighted so that their distribution over
  quantization bins (<3, 3-5.5, 5.5-7, >=7) matches that of VISION's native photographs.
    anchor/bin/python -I e6_checks.py   -> runs/e6/checks.txt
"""
import csv
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
SEL = Path.home() / "anchor_data/ext/commons_phones/selection.csv"


def qmean(p):
    try:
        return float(np.mean(list(Image.open(p).quantization[0])[:64]))
    except Exception:
        return np.nan


def main():
    sel = list(csv.DictReader(open(SEL))); man = list(csv.DictReader(open(ROOT / "runs/e6/manifest.csv")))
    assert len(sel) == len(man) and all(a["device"] == b["device"] for a, b in zip(sel, man))
    W = np.array([int(r["width"]) for r in sel]); H = np.array([int(r["height"]) for r in sel]); dev = np.array([r["device"] for r in sel])
    pair = np.array([f"{max(w, h)}x{min(w, h)}" for w, h in zip(W, H)]); native = np.zeros(len(sel), bool)
    for d in set(dev):
        ix = dev == d; cnt = Counter(pair[ix]); top = [p for p, _ in cnt.most_common(3)]
        for i in np.where(ix)[0]:
            L, S = map(int, pair[i].split("x"))
            native[i] = pair[i] in top and cnt[pair[i]] >= 3 and abs(L / S - 4 / 3) < 0.02
    Q6 = np.array([qmean(r["path"]) for r in man])
    Q5 = np.array([qmean(r["path"]) for r in csv.DictReader(open(ROOT / "runs/e5/manifest.csv")) if r["source"] == "nat"])
    bins = [0, 3, 5.5, 7, 99]; b6, b5 = np.digitize(Q6, bins), np.digitize(Q5, bins)
    p5 = np.array([(b5 == k).mean() for k in range(1, 5)]); p6 = np.array([(b6 == k).mean() for k in range(1, 5)])
    w = p5[b6 - 1] / p6[b6 - 1]; mp = W * H / 1e6
    S = {d: np.load(ROOT / f"runs/e1/{d}/scores_e6.npy") for d in ["bfree", "dda", "npr", "alignedforensics", "spai"]}
    S["simlbr"] = np.load(ROOT / "runs/e6/scores_simlbr_official_seed0.npy")
    L = [__doc__.strip().splitlines()[0], f"native size {native.sum()} / other {(~native).sum()}; "
         f"luma quant mean: recent median {np.nanmedian(Q6):.2f}, VISION native median {np.nanmedian(Q5):.2f} "
         f"; bin counts recent {[int((b6 == k).sum()) for k in range(1, 5)]}, VISION {[int((b5 == k).sum()) for k in range(1, 5)]}", "",
         f"{'method':18s}{'all':>7s}{'native':>8s}{'other':>8s}{'Q-rewt':>8s}{'<=13MP':>8s}{'>13MP':>8s}"]
    for d, s in S.items():
        f = lambda m: 100 * (s[m] > 0).mean()
        L.append(f"{d:18s}{f(np.ones(len(s), bool)):7.1f}{f(native):8.1f}{f(~native):8.1f}{100 * np.average(s > 0, weights=w):8.1f}{f(mp <= 13):8.1f}{f(mp > 13):8.1f}")
    txt = "\n".join(L); print(txt); (ROOT / "runs/e6/checks.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main()
