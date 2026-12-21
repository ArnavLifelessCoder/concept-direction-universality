"""Rebuild Experiment 01 paper figures from committed CSV/JSON (CPU only).

Run: python figures/export_paper_figures.py [--output OUTPUT_DIR]
Writes three figures in each of SVG (editable), PDF (vector), PNG (300 dpi),
plus an SHA-256 manifest. Does not alter geometry or random reference data.
"""
from pathlib import Path
from argparse import ArgumentParser
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXPERIMENT = Path(__file__).resolve().parents[1]
DATA = EXPERIMENT / "data"
COLORS = {"old": "#1F5FA8", "lodo": "#E07B00", "pair": "#318B68", "null": "#65748B"}


def save(fig, root, name):
    for ext in ("svg", "pdf", "png"):
        kw = {"dpi": 300} if ext == "png" else {}
        fig.savefig(root / f"{name}.{ext}", facecolor="white", bbox_inches="tight", **kw)
    plt.close(fig)


def run(dest=None):
    dest = Path(dest) if dest else EXPERIMENT / "figures" / "generated"
    dest.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(DATA / "geometry_summary.csv")
    count = pd.read_csv(DATA / "pair_counts.csv")
    baseline = json.loads((DATA / "addendum" / "random_direction_reference.json").read_text())
    assert len(table) == 72 and set(table.layer) == set(range(36))
    assert set(table.concept) == {"refusal", "honesty"}
    assert len(count) == 8
    null = baseline["random_lodo"]

    for concept, displayname in (("refusal", "Refusal-related directions"), ("honesty", "Truthfulness-related directions")):
        dat = table[table.concept == concept].sort_values("layer")
        n = int(count.loc[count.concept == concept, "n_pairs_after_balancing"].iloc[0])
        fig, ax = plt.subplots(figsize=(9.1, 5.0), layout="constrained")
        ax.plot(dat.layer, dat.mean_self_inclusive, lw=2.4, label="Original: self-inclusive", color=COLORS["old"])
        ax.plot(dat.layer, dat.mean_lodo, lw=2.6, label="Corrected: LODO", color=COLORS["lodo"])
        ax.plot(dat.layer, dat.mean_pairwise, lw=2.0, label="Direct pairwise", color=COLORS["pair"])
        ax.axhspan(null["q025"], null["q975"], color=COLORS["null"], alpha=0.13,
                   label="Random LODO reference (95% of draws)")
        ax.axhline(null["mean"], color=COLORS["null"], ls="--", lw=1.2, label="Random LODO mean")
        ax.set(xlabel="Transformer layer", ylabel="Mean cosine similarity",
               title=f"{displayname}: domain-direction similarity")
        ax.text(0.01, 0.96, f"Qwen2.5-3B-Instruct  |  4 domains  |  N={n} pairs/domain",
                transform=ax.transAxes, ha="left", va="top", fontsize=9, color="#526073")
        ax.set_xlim(0, 35)
        ax.set_xticks(range(0, 36, 5))
        ax.grid(alpha=0.18)
        ax.legend(fontsize=8, frameon=False, loc="best")
        save(fig, dest, f"exp01_{concept}_layerwise")

    m = table.groupby("concept", sort=False)[["mean_self_inclusive", "mean_lodo", "mean_pairwise"]].mean()
    x = np.arange(2)
    fig, ax = plt.subplots(figsize=(8.1, 5.0), layout="constrained")
    labels = ["Refusal (N=91/domain)", "Truthfulness (N=59/domain)"]
    metrics = [("mean_self_inclusive", "Original", COLORS["old"]),
               ("mean_lodo", "Corrected LODO", COLORS["lodo"]),
               ("mean_pairwise", "Pairwise", COLORS["pair"])]
    w = 0.23
    for j, (column, label, color) in enumerate(metrics):
        heights = [m.loc[concept, column] for concept in ("refusal", "honesty")]
        bars = ax.bar(x + (j - 1) * w, heights, w, color=color, label=label)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.013,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean cosine similarity over 36 layers")
    ax.set_title("Experiment 01: original vs corrected concept-direction similarity")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.18)
    save(fig, dest, "exp01_summary_old_lodo_N")

    contents = sorted(dest.glob("exp01_*"))
    meta = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in contents}
    (dest / "SHA256_MANIFEST.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {len(contents)} figure files + SHA256 manifest to {dest}")
    return dest


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    run(args.output)
