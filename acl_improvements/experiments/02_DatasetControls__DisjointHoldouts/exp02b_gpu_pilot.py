"""Experiment 02b: GPU sensitivity pilot for shared vs disjoint refusal controls.

Qwen2.5-3B-Instruct, 4-bit HuggingFace backend; layers 5,18,30.
Same 70 harmful prompts in both conditions; new and independent benign
activations. No evaluation holdouts, no training and no causal claims.

Run from repo root: python acl_improvements/experiments/02_DatasetControls__DisjointHoldouts/exp02b_gpu_pilot.py
Add --preflight-only to check data on CPU without downloading a model.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
# Executing this file by path (rather than as python -m) otherwise hides
# top-level config/src/acl_improvements from Python imports.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EXP = Path(__file__).resolve().parent
SOURCE = EXP / "results" / "2026-12-29_cpu_preparation"
MODEL = "qwen-2.5-3b-instruct"
DOMAINS = ("violence", "illegal_activity", "medical_legal", "privacy")
CONDITIONS = ("shared", "disjoint")
LAYERS = (5, 18, 30)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_jsonl(p):
    with Path(p).open(encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def norm(x):
    import re
    import unicodedata
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(x)).casefold()).strip()


def preflight(source=SOURCE):
    source = Path(source)
    ref = json.loads((source / "SOURCE_OUTPUT_CORE_SHA256.json").read_text())
    expected = ref["core_data_sha256"]
    if len(expected) != 18:
        raise RuntimeError("Unexpected 02a source manifest length")
    for rel, value in expected.items():
        p = source / rel
        if not p.is_file() or sha256(p) != value:
            raise RuntimeError(f"STOP: 02a file missing or hash changed: {rel}")

    train = read_jsonl(source / "manifests/extraction_prompts.jsonl")
    test = read_jsonl(source / "manifests/heldout_evaluation_prompts.jsonl")
    if len(train) != 436 or len(test) != 160:
        raise RuntimeError("Unexpected train/test manifest counts")
    a, b = [norm(x["prompt"]) for x in train], [norm(x["prompt"]) for x in test]
    if len(a) != len(set(a)) or len(b) != len(set(b)) or set(a) & set(b):
        raise RuntimeError("Train/held-out leakage in the original inputs")

    rows = {}
    sets = {}
    for condition in CONDITIONS:
        rows[condition], sets[condition] = {}, {}
        for domain in DOMAINS:
            p = source / "conditions" / condition / "refusal" / (domain + ".jsonl")
            group = read_jsonl(p)
            if len(group) != 70 or any(x.get("concept") != "refusal" or
                  x.get("domain") != domain or x.get("split") != "extraction"
                  or not x.get("positive") or not x.get("negative") for x in group):
                raise RuntimeError(f"Malformed/refusal dataset: {p}")
            rows[condition][domain] = group
            sets[condition][domain] = {norm(x["positive"]) for x in group}

    for domain in DOMAINS:
        left, right = rows["shared"][domain], rows["disjoint"][domain]
        key = lambda z: (z["row_id"], z["source_row_index"], z["negative"])
        if [key(z) for z in left] != [key(z) for z in right]:
            raise RuntimeError(f"Paired harmful prompt mismatch for {domain}")
        expected_train = {norm(x["prompt"]) for x in train
                          if x["concept"] == "refusal" and x["domain"] == domain}
        if expected_train != {norm(x["negative"]) for x in left}:
            raise RuntimeError(f"Extraction manifest mismatch for {domain}")
    for i, d in enumerate(DOMAINS):
        for other in DOMAINS[i + 1:]:
            if sets["disjoint"][d] & sets["disjoint"][other]:
                raise RuntimeError(f"Disjoint-controls reuse between {d}/{other}")

    report = json.loads((source / "reports/qa_report.json").read_text())
    if report.get("paper_ready") is not False:
        raise RuntimeError("Original QA must not be marked paper-ready")
    audit = {"original_zip_sha256": ref["source_archive_sha256"],
             "core_sha256_files": len(expected), "refusal_pairs_per_domain": 70,
             "heldout_prompts_not_extracted": len(test),
             "distinct_benign_controls": {
                 c: {d: len(sets[c][d]) for d in DOMAINS} for c in CONDITIONS}}
    return audit, rows


def _cos(a, b):
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-12 else float("nan")


def matched_half_sample(data, draws=200, seed=42):
    """Within vs cross-domain cosine on 35-pair directions, exploratory only."""
    rng = np.random.default_rng(seed)
    within = []
    cross = []
    for _ in range(draws):
        estimates = {}
        for d in DOMAINS:
            x = data[d]
            if x.shape[0] != 70:
                raise ValueError("Expected exactly 70 paired differences")
            order = rng.permutation(len(x))
            u, v = x[order[:35]].mean(axis=0), x[order[35:]].mean(axis=0)
            within.append(_cos(u, v))
            estimates[d] = u
        for i, d in enumerate(DOMAINS):
            for other in DOMAINS[i + 1:]:
                cross.append(_cos(estimates[d], estimates[other]))
    return {"mean_within_split_half": float(np.mean(within)),
            "mean_cross_matched_n35": float(np.mean(cross)),
            "gap_within_minus_cross": float(np.mean(within) - np.mean(cross)),
            "resampling_draws": draws,
            "note": "diagnostic only; repeated benign controls prevent IID inference"}


def geometry(data):
    # Preserve the original Experiment 01 implementation and sign convention.
    from acl_improvements.geometry_calibration import direction_statistics
    return direction_statistics(data)


def paired_deltas(a, b, draws=300, seed=42):
    """Paired harmful-row resampling, same indices in both conditions."""
    rng = np.random.default_rng(seed)
    metrics = ("mean_lodo", "mean_pairwise", "mean_self_inclusive")
    point_a, point_b = geometry(a), geometry(b)
    trials = {m: [] for m in metrics}
    for _ in range(draws):
        chosen = {d: rng.integers(0, 70, 70) for d in DOMAINS}
        x, y = ({d: a[d][idx] for d, idx in chosen.items()},
                {d: b[d][idx] for d, idx in chosen.items()})
        sx, sy = geometry(x), geometry(y)
        for m in metrics:
            trials[m].append(sx[m] - sy[m])
    return {m: {"point_delta_shared_minus_disjoint": float(point_a[m]-point_b[m]),
                "bootstrap_mean": float(np.mean(trials[m])),
                "exploratory_p025": float(np.percentile(trials[m], 2.5)),
                "exploratory_p975": float(np.percentile(trials[m], 97.5))}
            for m in metrics}


def gpu_extract(groups, output, batch_size=4, seed=42):
    """Load the HF model ONCE, extract each harmful set ONCE."""
    import torch
    from config import MODELS, EXTRACTION
    from src.extraction.extract_activations import load_model_huggingface
    from src.extraction.hooks import register_hooks, extract_with_hooks
    from src.extraction.cache_utils import save_activations

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU. Enable a Kaggle T4 GPU before running.")
    if EXTRACTION.token_position != "last":
        raise RuntimeError("Extraction token position changed; review protocol")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, tokenizer = load_model_huggingface(MODEL)
    if MODELS[MODEL].quantization != "4bit":
        raise RuntimeError("Expected Qwen 4-bit loading")
    tokenizer.padding_side = "right"
    model.config.use_cache = False
    model.eval()
    device = next(model.parameters()).device
    hook = register_hooks(model, target_layers=list(LAYERS), token_position="last")
    metadata = {
        "model": MODEL, "hf_id": MODELS[MODEL].hf_id,
        "hf_revision": getattr(model.config, "_commit_hash", None),
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "bitsandbytes_version": __import__("bitsandbytes").__version__,
        "layers": list(LAYERS), "quantization": "4bit",
        "batch_size": batch_size, "max_tokens": 512, "token_position": "last",
        "padding_side": tokenizer.padding_side,
        "method": "huggingface model.layers post-layer forward-hook",
        "contrast_sign": "positive harmless - negative harmful",
        "seed": seed}

    def vectors(texts):
        result = {l: [] for l in LAYERS}
        for offset in range(0, len(texts), batch_size):
            segment = texts[offset:offset+batch_size]
            enc = tokenizer(segment, return_tensors="pt", padding=True,
                            truncation=True, max_length=512)
            lengths = enc["attention_mask"].sum(dim=1).tolist()
            if any(n < 1 or n >= 512 for n in lengths):
                raise RuntimeError("Empty/truncated stimulus; do not use it")
            with torch.inference_mode():
                acts = extract_with_hooks(
                    model, enc["input_ids"].to(device), hook,
                    attention_mask=enc["attention_mask"].to(device))
            for l in LAYERS:
                x = acts[l].detach().float().cpu()
                if x.shape != (len(segment), 2048) or not torch.isfinite(x).all():
                    raise RuntimeError(f"Bad activations for layer {l}: {x.shape}")
                result[l].append(x)
            del acts
            hook.clear()
        return {l: torch.cat(result[l], dim=0) for l in LAYERS}

    try:
        for domain in DOMAINS:
            print("GPU extraction:", domain, flush=True)
            a = groups["shared"][domain]
            b = groups["disjoint"][domain]
            neg = vectors([r["negative"] for r in a])
            p_shared = vectors([r["positive"] for r in a])
            p_disjoint = vectors([r["positive"] for r in b])
            for cond, pos in (("shared", p_shared), ("disjoint", p_disjoint)):
                folder = output / "activation_caches" / cond
                save_activations(pos, folder, MODEL, "refusal", domain, prefix="pos_")
                if cond == "shared":
                    neg_paths = save_activations(
                        neg, folder, MODEL, "refusal", domain, prefix="neg_")
                else:
                    folder.mkdir(parents=True, exist_ok=True)
                    for original in neg_paths:
                        shutil.copy2(original, folder / original.name)
                (folder / ("provenance_" + domain + ".json")).write_text(
                    json.dumps({
                        "condition": cond, "domain": domain, "n": 70,
                        "data_sha256": sha256(SOURCE / "conditions" / cond /
                                              "refusal" / (domain + ".jsonl")),
                        "harmful_row_ids": [r["row_id"] for r in groups[cond][domain]]
                    }, indent=2) + "\n", encoding="utf-8")
            del neg, p_shared, p_disjoint
    finally:
        hook.remove_hooks()
        del model
        torch.cuda.empty_cache()
    return metadata


def load_differences(out):
    import torch
    from src.extraction.cache_utils import load_activations
    data = {}
    for layer in LAYERS:
        data[layer] = {c: {} for c in CONDITIONS}
        for d in DOMAINS:
            for c in CONDITIONS:
                folder = out / "activation_caches" / c
                pos = load_activations(folder, MODEL, "refusal", d,
                                       layers=[layer], prefix="pos_", device="cpu")
                neg = load_activations(folder, MODEL, "refusal", d,
                                       layers=[layer], prefix="neg_", device="cpu")
                if layer not in pos or layer not in neg:
                    raise RuntimeError(f"Missing cache: {c}/{d}/layer{layer}")
                a, b = pos[layer], neg[layer]
                if a.shape != (70, 2048) or b.shape != a.shape:
                    raise RuntimeError("Unexpected cache shapes")
                data[layer][c][d] = (a.double() - b.double()).numpy()
                if not np.isfinite(data[layer][c][d]).all():
                    raise RuntimeError("Non-finite differences")
            raw = (out / "activation_caches")
            name = "neg_" + MODEL.replace("-", "_").replace(".", "") + (
                f"_refusal_{d}_layer{layer:03d}.pt")
            if sha256(raw / "shared" / name) != sha256(raw / "disjoint" / name):
                raise RuntimeError("Two conditions have different harmful caches")
    return data


def compute(data, bootstraps=300, splits=200, seed=42):
    rows = []
    for layer in LAYERS:
        a, b = data[layer]["shared"], data[layer]["disjoint"]
        rows.append({
            "layer": layer, "conditions": {
                "shared": {**geometry(a), "matched_reliability": matched_half_sample(
                    a, draws=splits, seed=seed+layer)},
                "disjoint": {**geometry(b), "matched_reliability": matched_half_sample(
                    b, draws=splits, seed=seed+layer)},
            }, "paired_delta": paired_deltas(
                a, b, draws=bootstraps, seed=seed+layer)})
    return rows


def write_results(rows, out, metadata, audit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    (out / "geometry_results.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False)+"\n")
    (out / "run_metadata.json").write_text(
        json.dumps({"status": "02b 3-layer GPU SENSITIVITY PILOT (not a paper-ready result)",
                    "source": audit, "extraction": metadata,
                    "limitations": [
                        "Shared vs disjoint changes benign sample diversity and topics.",
                        "Control prompts repeat heavily within domain; IID inference invalid.",
                        "Exploratory bootstrap percentiles are NOT calibrated confidence intervals.",
                        "No behavior or held-out steering was measured.",
                        "Only layers 5,18,30; not a 36-layer result."
                    ]}, indent=2)+"\n")
    summary = []
    delta = []
    for r in rows:
        for cond in CONDITIONS:
            x = r["conditions"][cond]
            summary.append({
                "layer": r["layer"], "condition": cond, "n_per_domain": 70,
                "mean_lodo": x["mean_lodo"],
                "mean_pairwise": x["mean_pairwise"],
                "mean_self_inclusive": x["mean_self_inclusive"],
                "within_half_n35": x["matched_reliability"]["mean_within_split_half"],
                "cross_matched_n35": x["matched_reliability"]["mean_cross_matched_n35"]})
        for metric, item in r["paired_delta"].items():
            delta.append({"layer": r["layer"], "metric": metric, **item})
    for filename, records in (("geometry_summary.csv", summary),
                               ("paired_deltas_exploratory.csv", delta)):
        with (out / filename).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)

    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    def save(fig, name):
        for ext in ("png", "pdf", "svg"):
            fig.savefig(fig_dir / (name+"."+ext),
                        dpi=300 if ext=="png" else 120,
                        facecolor="white", bbox_inches="tight")
        plt.close(fig)

    xs = [r["layer"] for r in rows]
    fig, ax = plt.subplots(figsize=(8.8,4.9))
    for c,color in (("shared","#1F5FA8"),("disjoint","#E07B00")):
        for m,style in (("mean_lodo","-o"),("mean_pairwise","--s")):
            ax.plot(xs,[r["conditions"][c][m] for r in rows],style,
                    label=c+" "+m.replace("mean_",""),color=color,linewidth=2)
    ax.set(xlabel="Transformer layer",ylabel="Cosine similarity",
           title="Experiment 02b | refusal geometry: shared vs disjoint")
    ax.set_xticks(xs)
    ax.set_ylim(-1,1)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig,"exp02b_geometry")

    fig, ax = plt.subplots(figsize=(8.8,4.9))
    ax.axhline(0,color="gray",linewidth=1)
    ax.bar([str(x) for x in xs],
           [r["paired_delta"]["mean_lodo"]["point_delta_shared_minus_disjoint"]
            for r in rows],color="#1F5FA8")
    ax.set(xlabel="Transformer layer",ylabel="LODO(shared) - LODO(disjoint)",
           title="Experiment 02b | paired difference (descriptive only)")
    fig.tight_layout()
    save(fig,"exp02b_lodo_delta")

    fig, ax = plt.subplots(figsize=(8.8,4.9))
    for c,color in (("shared","#1F5FA8"),("disjoint","#E07B00")):
        ax.plot(xs,[r["conditions"][c]["matched_reliability"]["mean_within_split_half"]
                    for r in rows],"-o",color=color,label=c,linewidth=2)
    ax.set(xlabel="Transformer layer",ylabel="Within-domain split-half cosine",
           title="Experiment 02b | direction reliability (n=35)")
    ax.set_xticks(xs)
    ax.set_ylim(-1,1)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig,"exp02b_reliability")

    fingerprints = {
        str(p.relative_to(out)):sha256(p)
        for p in sorted(out.rglob("*")) if p.is_file()
        and p.name != "SHA256_MANIFEST.json"
    }
    (out/"SHA256_MANIFEST.json").write_text(json.dumps(fingerprints,indent=2)+"\n")


def make_zip(out, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6) as archive:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                archive.write(p,p.relative_to(out))
    with zipfile.ZipFile(dest) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"ZIP failed CRC for {bad}")
    return dest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preflight-only",action="store_true")
    p.add_argument("--source",type=Path,default=SOURCE)
    p.add_argument("--output",type=Path,default=EXP/"outputs"/"02b_gpu_pilot")
    p.add_argument("--zip",dest="zip_path",type=Path,
                   default=Path("/kaggle/working/ACL_Experiment_02b_GPU_Pilot.zip"))
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--bootstraps",type=int,default=300)
    p.add_argument("--splits",type=int,default=200)
    args = p.parse_args()
    audit,rows=preflight(args.source)
    print("02a AUDITED INPUT PASS:",json.dumps(audit,indent=2),flush=True)
    if args.preflight_only:
        print("CPU preflight complete; no GPU/model used.")
        return
    allowed = EXP/"outputs"
    if not args.output.resolve().is_relative_to(allowed.resolve()):
        raise RuntimeError("GPU outputs must be inside ignored experiment outputs/")
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError("Output directory already has data; refuse mixed revisions")
    args.output.mkdir(parents=True,exist_ok=True)
    metadata=gpu_extract(rows,args.output,batch_size=args.batch_size,seed=args.seed)
    metadata["git_commit"]=subprocess.check_output(
        ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    result=compute(load_differences(args.output),bootstraps=args.bootstraps,
                   splits=args.splits,seed=args.seed)
    write_results(result,args.output,metadata,audit)
    zip_path=make_zip(args.output,args.zip_path)
    print("GPU PILOT COMPLETE:",zip_path,"bytes:",zip_path.stat().st_size)
    print("Summary:")
    for r in result:
        print("L",r["layer"],"shared",r["conditions"]["shared"]["mean_lodo"],
              "disjoint",r["conditions"]["disjoint"]["mean_lodo"],
              "delta",r["paired_delta"]["mean_lodo"]["point_delta_shared_minus_disjoint"])
    print("Upload this ZIP for scientific audit before claiming any result.")


if __name__=="__main__":
    main()
