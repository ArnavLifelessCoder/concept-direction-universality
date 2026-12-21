"""Phase 1: calibrated domain-direction geometry.

Reads the original paired activation caches without changing legacy code.
Calculations use *unnormalized* mean differences until the final cosine.
This matters: the pooled direction is the mean of raw contrast vectors,
not the mean of separately normalized unit directions.
"""

from pathlib import Path
from itertools import combinations
import json

import numpy as np


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 1e-12 else float("nan")


def read_paired_differences(cache_dir, model, concept, domains, layer, balance=True, seed=42):
    """Return {domain: (n_pairs, hidden_size)} from the original pos_/neg_ caches.

    The identical sampled row indices are used for positive and negative
    activations. Raises on missing/misaligned data; never fabricates data.
    """
    from src.extraction.cache_utils import load_activations

    out = {}
    for domain in domains:
        p = load_activations(Path(cache_dir), model, concept, domain,
                             layers=[layer], prefix="pos_", device="cpu")
        n = load_activations(Path(cache_dir), model, concept, domain,
                             layers=[layer], prefix="neg_", device="cpu")
        if layer not in p or layer not in n:
            raise FileNotFoundError(
                f"Missing positive/negative cache: {model}/{concept}/{domain}/layer{layer}. "
                "Run 00_prepare_cache first, or set ACTIVATION_DIR to the saved .pt cache folder."
            )
        a = p[layer].float().numpy()
        b = n[layer].float().numpy()
        if a.ndim != 2 or a.shape != b.shape or len(a) < 4:
            raise ValueError(f"Invalid or unpaired activations: {domain} {a.shape} vs {b.shape}")
        out[domain] = np.asarray(a - b, dtype=np.float64)

    if balance:
        minimum = min(len(a) for a in out.values())
        sampled = {}
        for i, domain in enumerate(domains):
            rng = np.random.default_rng(seed + i)
            idx = np.sort(rng.choice(len(out[domain]), size=minimum, replace=False))
            sampled[domain] = out[domain][idx]
        return sampled
    return out


def direction_statistics(differences):
    """Self-inclusive, leave-one-domain-out and raw pairwise geometry."""
    domains = list(differences)
    if len(domains) < 3:
        raise ValueError("At least three domains are needed for leave-one-domain-out analysis")
    vectors = {d: np.asarray(differences[d], dtype=np.float64).mean(axis=0)
               for d in domains}
    pooled = np.mean(list(vectors.values()), axis=0)
    inclusive = {d: cosine(vectors[d], pooled) for d in domains}
    lodo = {
        d: cosine(vectors[d], np.mean([vectors[o] for o in domains if o != d], axis=0))
        for d in domains
    }
    matrix = {
        d: {other: cosine(vectors[d], vectors[other]) for other in domains}
        for d in domains
    }
    off_diag = [matrix[a][b] for a, b in combinations(domains, 2)]
    return {
        "n_per_domain": {d: int(len(differences[d])) for d in domains},
        "self_inclusive_by_domain": inclusive,
        "lodo_by_domain": lodo,
        "mean_self_inclusive": float(np.nanmean(list(inclusive.values()))),
        "mean_lodo": float(np.nanmean(list(lodo.values()))),
        "mean_pairwise": float(np.nanmean(off_diag)),
        "pairwise_matrix": matrix,
    }


def _quantiles(values):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return {"ci_low": float("nan"), "ci_high": float("nan")}
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return {"ci_low": float(lo), "ci_high": float(hi)}


def pair_bootstrap(differences, repeats=1000, seed=42):
    """Re-estimate all directions after resampling paired examples within each domain."""
    if repeats < 2:
        raise ValueError("repeats must be at least 2")
    rng = np.random.default_rng(seed)
    samples = {"mean_lodo": [], "mean_pairwise": [], "mean_self_inclusive": []}
    for _ in range(repeats):
        resampled = {d: x[rng.integers(0, len(x), len(x))]
                     for d, x in differences.items()}
        stats = direction_statistics(resampled)
        for key in samples:
            samples[key].append(stats[key])
    # Nonlinear cosine statistics can show a downward bootstrap shift.
    # Do not silently "fix" intervals to include the point estimate.
    original = direction_statistics(differences)
    out = {}
    for key, values in samples.items():
        interval = _quantiles(values)
        boot_mean = float(np.mean(values))
        point = float(original[key])
        out[key] = {
            **interval,
            "point_estimate": point,
            "bootstrap_mean": boot_mean,
            "estimated_bootstrap_bias": boot_mean - point,
            "point_inside_percentile_ci": interval["ci_low"] <= point <= interval["ci_high"],
        }
    return out


def split_half_reliability(differences, repeats=200, seed=43):
    """Within-domain cosine for two non-overlapping random half-samples."""
    if repeats < 2:
        raise ValueError("repeats must be at least 2")
    rng = np.random.default_rng(seed)
    output = {}
    for domain, x in differences.items():
        n = len(x)
        if n < 4:
            raise ValueError(f"Too few examples for split-half test in {domain}")
        values = []
        for _ in range(repeats):
            idx = rng.permutation(n)
            left, right = idx[:n // 2], idx[n // 2:]
            values.append(cosine(x[left].mean(axis=0), x[right].mean(axis=0)))
        vals = np.asarray(values, dtype=float)
        output[domain] = {
            "mean": float(np.nanmean(vals)),
            **_quantiles(vals),
        }
    return output


def sign_flip_null(differences, repeats=1000, seed=44):
    """Paired label-swap null: swap positive/negative within each matched pair.

    Valid only under exchangeability of pair labels under the null. It is
    diagnostic, not a remedy for shared controls or dependent observations.
    """
    if repeats < 2:
        raise ValueError("repeats must be at least 2")
    rng = np.random.default_rng(seed)
    actual = direction_statistics(differences)
    null = {"mean_lodo": [], "mean_pairwise": [], "mean_self_inclusive": []}
    for _ in range(repeats):
        flipped = {}
        for domain, x in differences.items():
            signs = rng.choice([-1.0, 1.0], size=(len(x), 1))
            flipped[domain] = x * signs
        result = direction_statistics(flipped)
        for key in null:
            null[key].append(result[key])
    output = {}
    for key, values in null.items():
        x = np.asarray(values, dtype=float)
        x = x[np.isfinite(x)]
        observed = actual[key]
        output[key] = {
            "null_mean": float(np.mean(x)),
            **_quantiles(x),
            "upper_tail_p": float((1 + np.count_nonzero(x >= observed)) / (1 + len(x))),
        }
    return output


def run_layer(cache_dir, model, concept, domains, layer, *,
              balance=True, n_boot=1000, n_perm=1000, n_splits=200, seed=42):
    diffs = read_paired_differences(cache_dir, model, concept, domains, layer,
                                    balance=balance, seed=seed)
    stats = direction_statistics(diffs)
    stats["bootstrap"] = pair_bootstrap(diffs, repeats=n_boot, seed=seed)
    stats["split_half_reliability"] = split_half_reliability(
        diffs, repeats=n_splits, seed=seed + 1)
    stats["label_swap_null"] = sign_flip_null(diffs, repeats=n_perm, seed=seed + 2)
    stats.update({"model": model, "concept": concept, "layer": int(layer),
                  "balanced": bool(balance), "seed": seed})
    return stats


def save_results(results, output_dir):
    """Write complete JSON, paper-friendly CSV and a pairwise matrix CSV."""
    import csv
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "geometry_results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
    fields = ["model", "concept", "layer", "balanced", "mean_self_inclusive",
              "mean_lodo", "lodo_ci_low", "lodo_ci_high", "mean_pairwise",
              "pairwise_ci_low", "pairwise_ci_high", "lodo_null_p"]
    with (output_dir / "geometry_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "model": r["model"], "concept": r["concept"], "layer": r["layer"],
                "balanced": r["balanced"],
                "mean_self_inclusive": r["mean_self_inclusive"],
                "mean_lodo": r["mean_lodo"],
                "lodo_ci_low": r["bootstrap"]["mean_lodo"]["ci_low"],
                "lodo_ci_high": r["bootstrap"]["mean_lodo"]["ci_high"],
                "mean_pairwise": r["mean_pairwise"],
                "pairwise_ci_low": r["bootstrap"]["mean_pairwise"]["ci_low"],
                "pairwise_ci_high": r["bootstrap"]["mean_pairwise"]["ci_high"],
                "lodo_null_p": r["label_swap_null"]["mean_lodo"]["upper_tail_p"],
            })
    for r in results:
        domains = list(r["pairwise_matrix"])
        p = output_dir / f"matrix_{r['model']}_{r['concept']}_L{r['layer']:02d}.csv"
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["source\\target", *domains])
            for domain in domains:
                w.writerow([domain, *[r["pairwise_matrix"][domain][other]
                                      for other in domains]])
    return output_dir
