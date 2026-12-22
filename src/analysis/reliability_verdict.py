"""
reliability_verdict.py — Read a Geometry Result Against Its Own Noise Floor
============================================================================
Bridges the two parallel analyses in this repository.
:mod:`acl_improvements.geometry_calibration` produced 36 layers of real
leave-one-domain-out (LODO) results but exported only point estimates to
``geometry_summary.csv``; the within-domain split-half reliability it also
computed stayed buried in ``geometry_results.json``. That omission matters,
because a low cross-domain cosine has two incompatible readings and the
reliability is the only thing that separates them:

- the domains genuinely encode the concept along different axes, or
- the direction is too noisily estimated for *any* cosine to mean something.

This module applies the gate. For each layer it compares the cross-domain
cosine against the within-domain split-half ceiling and assigns one of four
verdicts, so a layer where the direction is unmeasurable is never reported as
"fragmented".

It reuses :func:`~src.analysis.geometry_controls.fragmentation_index` rather
than recomputing the comparison, which keeps the two codebases consistent and
means the verdict here and the sweep driver's ``gap`` are the same quantity.

Usage
-----
::

    python -m src.analysis.reliability_verdict \\
        --results path/to/geometry_results.json \\
        --floor 0.2 --markdown
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.analysis.geometry_controls import fragmentation_index

# Verdicts, in the order a reader should think about them.
UNMEASURED = "unmeasured"
DIVERGENT = "divergent"
PARTIAL = "partial"
SHARED = "shared"

VERDICT_GLOSS = {
    UNMEASURED: "direction not reliably estimated; geometry uninterpretable",
    DIVERGENT: "reliably estimated, but domains share almost nothing",
    PARTIAL: "reliably estimated; partial sharing",
    SHARED: "reliably estimated and shared across domains",
}


def classify(
    within: float,
    cross: float,
    floor: float = 0.2,
    divergent_ratio: float = 0.25,
    shared_gap: float = 0.15,
) -> str:
    """Assign a verdict to one layer.

    The order of the tests is the point. Reliability is checked **first**:
    without it, a cross-domain cosine near zero is indistinguishable from a
    direction that was never measured, and calling that "fragmentation" is the
    error this module exists to prevent.

    Args:
        within: Mean within-domain split-half reliability (the noise ceiling).
        cross: Mean cross-domain cosine (pairwise, or LODO).
        floor: Reliability at or below which the layer is unmeasured.
        divergent_ratio: ``cross/within`` at or below which the domains count
            as sharing almost nothing. A ratio rather than an absolute cosine,
            because what counts as "almost nothing" scales with how well the
            direction could be measured in the first place.
        shared_gap: ``within - cross`` below which the layer counts as shared.

    Returns:
        One of ``unmeasured``, ``divergent``, ``partial``, ``shared``.
    """
    if not (within == within) or within <= floor:   # NaN-safe
        return UNMEASURED
    if not (cross == cross):
        return UNMEASURED
    if within - cross < shared_gap:
        return SHARED
    if cross / within <= divergent_ratio:
        return DIVERGENT
    return PARTIAL


def _records(data) -> List[dict]:
    """Normalize the JSON into a flat list of per-layer records."""
    recs = data if isinstance(data, list) else data.get("results", data)
    if isinstance(recs, dict):
        recs = list(recs.values())
    return [r for r in recs if isinstance(r, dict) and "layer" in r]


def summarize(
    data,
    floor: float = 0.2,
    cross_key: str = "mean_pairwise",
) -> Dict[str, List[dict]]:
    """Build the per-layer verdict table, grouped by concept.

    Args:
        data: Parsed ``geometry_results.json``.
        floor: Reliability floor passed to :func:`classify`.
        cross_key: Which cross-domain statistic to judge. ``mean_pairwise`` is
            the strictest and the default: it compares domains directly, with
            no pooled direction involved at all. ``mean_lodo`` is the other
            defensible choice.

    Returns:
        {concept: [row, ...]} sorted by layer, each row carrying the inputs,
        the gap and attenuation-adjusted ratio, and the verdict.
    """
    out: Dict[str, List[dict]] = {}

    for r in _records(data):
        shr = r.get("split_half_reliability") or {}
        per_domain = {
            d: v["mean"] for d, v in shr.items()
            if isinstance(v, dict) and "mean" in v
        }
        within = (
            sum(per_domain.values()) / len(per_domain) if per_domain else float("nan")
        )
        cross = r.get(cross_key, float("nan"))

        idx = fragmentation_index(within, cross)
        row = {
            "layer": int(r["layer"]),
            "n_per_domain": r.get("n_per_domain"),
            "self_inclusive": r.get("mean_self_inclusive", float("nan")),
            "lodo": r.get("mean_lodo", float("nan")),
            "pairwise": r.get("mean_pairwise", float("nan")),
            "within": within,
            "gap": idx["gap"],
            "ratio": idx["ratio"],
            "verdict": classify(within, cross, floor=floor),
            "per_domain_reliability": per_domain,
        }
        out.setdefault(r.get("concept", "?"), []).append(row)

    for rows in out.values():
        rows.sort(key=lambda x: x["layer"])
    return out


def concept_verdict(rows: Sequence[dict]) -> Dict[str, object]:
    """Roll per-layer verdicts up to one statement about a concept."""
    counts: Dict[str, int] = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1

    measurable = [r for r in rows if r["verdict"] != UNMEASURED]
    early = [r for r in measurable if r["layer"] < len(rows) // 3]
    late = [r for r in measurable if r["layer"] >= 2 * len(rows) // 3]

    def _mean(rs, key):
        vals = [r[key] for r in rs if r[key] == r[key]]
        return sum(vals) / len(vals) if vals else float("nan")

    return {
        "n_layers": len(rows),
        "verdict_counts": counts,
        "n_unmeasured": counts.get(UNMEASURED, 0),
        "early_within": _mean(early, "within"),
        "early_pairwise": _mean(early, "pairwise"),
        "early_ratio": _mean(early, "ratio"),
        "late_within": _mean(late, "within"),
        "late_pairwise": _mean(late, "pairwise"),
        "late_ratio": _mean(late, "ratio"),
    }


def render(table: Dict[str, List[dict]], every: int = 3, markdown: bool = False) -> str:
    """Render the verdict table for a terminal or for pasting into a document."""
    lines: List[str] = []

    for concept, rows in sorted(table.items()):
        head = ["layer", "self-inc", "LODO", "pairwise", "within", "gap", "cross/within", "verdict"]
        lines.append(f"\n### {concept}" if markdown else f"\n=== {concept.upper()} ===")

        if markdown:
            lines.append("| " + " | ".join(head) + " |")
            lines.append("|" + "---|" * len(head))
        else:
            lines.append(f"{head[0]:>5} {head[1]:>9} {head[2]:>7} {head[3]:>9} "
                         f"{head[4]:>7} {head[5]:>7} {head[6]:>13}  {head[7]}")

        for r in rows:
            if r["layer"] % every and r["layer"] != rows[-1]["layer"]:
                continue
            ratio = "n/a" if r["ratio"] != r["ratio"] else f"{r['ratio']:.3f}"
            if markdown:
                lines.append(
                    f"| {r['layer']} | {r['self_inclusive']:.3f} | {r['lodo']:.3f} "
                    f"| {r['pairwise']:.3f} | {r['within']:.3f} | {r['gap']:.3f} "
                    f"| {ratio} | {r['verdict']} |"
                )
            else:
                lines.append(
                    f"{r['layer']:>5} {r['self_inclusive']:>9.3f} {r['lodo']:>7.3f} "
                    f"{r['pairwise']:>9.3f} {r['within']:>7.3f} {r['gap']:>7.3f} "
                    f"{ratio:>13}  {r['verdict']}"
                )

        s = concept_verdict(rows)
        lines.append("")
        lines.append(f"  layers unmeasured (reliability at or below floor): "
                     f"{s['n_unmeasured']}/{s['n_layers']}")
        lines.append(f"  early third: within {s['early_within']:.3f}, "
                     f"pairwise {s['early_pairwise']:.3f}, "
                     f"ratio {s['early_ratio']:.3f}")
        lines.append(f"  late third : within {s['late_within']:.3f}, "
                     f"pairwise {s['late_pairwise']:.3f}, "
                     f"ratio {s['late_ratio']:.3f}")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Judge geometry results against their within-domain noise floor.",
    )
    parser.add_argument("--results", required=True,
                        help="geometry_results.json from geometry_calibration")
    parser.add_argument("--floor", type=float, default=0.2,
                        help="Reliability at or below which a layer is unmeasured.")
    parser.add_argument("--cross-key", default="mean_pairwise",
                        choices=["mean_pairwise", "mean_lodo"],
                        help="Cross-domain statistic to judge (default: pairwise, "
                             "the strictest).")
    parser.add_argument("--every", type=int, default=3,
                        help="Print every Nth layer.")
    parser.add_argument("--markdown", action="store_true")
    parser.add_argument("--json-out", default=None,
                        help="Also write the full table as JSON.")

    args = parser.parse_args()

    data = json.loads(Path(args.results).read_text(encoding="utf-8"))
    table = summarize(data, floor=args.floor, cross_key=args.cross_key)
    print(render(table, every=args.every, markdown=args.markdown))

    if args.json_out:
        payload = {
            "floor": args.floor,
            "cross_key": args.cross_key,
            "by_concept": {
                c: {"layers": rows, "summary": concept_verdict(rows)}
                for c, rows in table.items()
            },
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
