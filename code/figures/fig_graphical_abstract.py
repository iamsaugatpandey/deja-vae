"""Graphical abstract for the Image and Vision Computing submission (>= 1328 px wide, readable at 13 cm).
(a) the matched evaluation protocol; (b) largest change of each released detector from removing a size shortcut versus
from the processing that matching requires (paired TPR@5% changes from Table 4 / Section 4.2); (c) false alarms on
real phone photographs as taken (VISION) and from recent phones (Wikimedia Commons) under each detector's own decision rule (Section 4.3).
    anchor/bin/python paper/figures/fig_graphical_abstract.py -> paper/ivc/graphical_abstract.{pdf,png}
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from style import BLUE, ORANGE, INK, INK2, MUTED, GRID, plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "ivc"
DET = ["DDA", "B-Free", "SPAI", "AlignedForensics", "NPR"]
SHORTCUT = {"DDA": 1.3, "B-Free": 4.2, "SPAI": 2.1, "AlignedForensics": 0.7, "NPR": 1.5}       # max |control -> matched|
PROCESS = {"DDA": 29.3, "B-Free": 29.2, "SPAI": 29.6, "AlignedForensics": 20.4, "NPR": 9.8}    # max |processing change|
# own-rule false alarms: VISION as taken (2012-2016 phones) and recent phones (2023-2026, Section 4.3)
FA = [("AlignedForensics", 0.1, 1.4), ("DDA", 7.1, 36.2), ("SPAI", 7.1, 47.0), ("SimLBR", 14.3, 27.8),
      ("B-Free", 15.4, 41.2), ("NPR", 79.4, 80.6)]


def main():
    fig = plt.figure(figsize=(13 / 2.54 * 1.25, 5.4 / 2.54 * 1.25))
    # (a) protocol
    ax = fig.add_axes([0.0, 0.10, 0.30, 0.78]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(-0.03, 1.03)
    fig.text(0.0, 0.95, "a  Matched evaluation protocol", fontsize=8.5, fontweight="bold")
    steps = ["Audit file metadata", "Matched versions +\nprocessing-only controls", "Thresholds on real\nimages only (5% FPR)",
             "Same images, paired\nbootstrap intervals", "False alarms on real\nphone photographs"]
    h, gap = 0.15, 0.06
    for i, s in enumerate(steps):
        y = 1.0 - (i + 1) * h - i * gap
        ax.add_patch(FancyBboxPatch((0.04, y), 0.86, h, boxstyle="round,pad=0.01,rounding_size=0.03",
                                    fc="#eef4fc", ec=BLUE, lw=0.8))
        ax.text(0.47, y + h / 2, s, ha="center", va="center", fontsize=6.6, color=INK)
        if i < len(steps) - 1:
            ax.annotate("", xy=(0.47, y - gap + 0.005), xytext=(0.47, y - 0.005),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8, mutation_scale=7))
    # (b) shortcut vs processing
    ax = fig.add_axes([0.42, 0.17, 0.27, 0.66])
    fig.text(0.34, 0.95, "b  What moves released detectors", fontsize=8.5, fontweight="bold")
    for i, d in enumerate(DET):
        y = len(DET) - 1 - i
        ax.plot([SHORTCUT[d], PROCESS[d]], [y, y], color=GRID, lw=2.2, zorder=1, solid_capstyle="round")
        ax.scatter(SHORTCUT[d], y, s=26, color=MUTED, zorder=2)
        ax.scatter(PROCESS[d], y, s=26, color=BLUE, zorder=2)
    ax.set_yticks(range(len(DET))); ax.set_yticklabels(DET[::-1], fontsize=6.6)
    ax.set_xlim(0, 33); ax.set_xlabel("Largest change in TPR at 5% FPR (points)", fontsize=6.6)
    ax.tick_params(labelsize=6.3)
    ax.text(4.6, 4.42, "removing a\nsize shortcut", color=INK2, fontsize=6.0, ha="left", va="bottom")
    ax.text(31.5, 4.42, "resizing and\nre-compression", color=BLUE, fontsize=6.0, ha="right", va="bottom")
    ax.set_ylim(-0.6, 5.3)
    # (c) false alarms
    ax = fig.add_axes([0.80, 0.17, 0.19, 0.66])
    fig.text(0.715, 0.95, "c  False alarms on phone photos", fontsize=8.5, fontweight="bold")
    for i, (d, v, r) in enumerate(FA):
        ax.barh(i + 0.17, v ** 0.5, height=0.32, color=MUTED)
        ax.barh(i - 0.17, r ** 0.5, height=0.32, color=ORANGE)
        ax.text(max(v, r) ** 0.5 + 0.2, i, f"{v:g} / {r:g}%", va="center", fontsize=5.6, color=INK2)
    ax.text(0.02, 1.075, "2012-16 phones (VISION)", transform=ax.transAxes, color=INK2, fontsize=5.8, va="bottom")
    ax.text(0.02, 1.0, "2023-26 phones", transform=ax.transAxes, color=ORANGE, fontsize=5.8, va="bottom")
    ax.set_yticks(range(len(FA))); ax.set_yticklabels([d for d, _, _ in FA], fontsize=6.6)
    ticks = [0, 5, 25, 50, 100]; ax.set_xticks([t ** 0.5 for t in ticks]); ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlim(0, 12.5); ax.tick_params(labelsize=6.3)
    ax.set_xlabel("% flagged, own rule (sqrt scale)", fontsize=6.6)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "graphical_abstract.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT / "graphical_abstract.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    print("wrote", OUT / "graphical_abstract.pdf")


if __name__ == "__main__":
    main()
