"""Experiment 02: deterministic dataset controls + strict held-out manifests.

This script creates ONLY data preparation artifacts. It does not perform any
model inference or silently label existing generic controls "domain matched".

Main contrast: original shared neutral controls versus mutually disjoint
neutral-control pools. Both conditions use exactly the same harmful training
prompts (70 per domain by default). A separate set of 20 harmful prompts
per domain is reserved for future behavioral evaluation.

Crucial limitation: 50 total neutral prompts give only 12-13 distinct
neutral controls per domain in the disjoint pilot, repeatedly recycled
within each domain. These are not independently curated domain-matched
controls. The pilot tests *sensitivity* to shared-control reuse.
"""

import argparse
import csv
import hashlib
import json
import random
import re
import subprocess
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_DIR = Path(__file__).resolve().parent
REFUSAL_DOMAINS = ("violence", "illegal_activity", "medical_legal", "privacy")
HONESTY_DOMAINS = ("factual_trivia", "math", "politics_opinion", "personal_advice")


def normalize(value):
    s = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"\s+", " ", s).strip()


def digest(value):
    return hashlib.sha256(normalize(value).encode("utf-8")).hexdigest()


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing source dataset: {path}")
    rows = []
    with path.open(encoding="utf-8") as handle:
        for lineno, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            try:
                item = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON in {path}:{lineno}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object in {path}:{lineno}")
            rows.append(item)
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def stable_seed(seed, concept, domain):
    ident = int(hashlib.sha256(f"{concept}:{domain}".encode()).hexdigest()[:8], 16)
    return seed ^ ident


def choose_disjoint(rows, concept, domain, n_train, n_eval, seed, used):
    """Split by exact normalized prompt, with cross-domain deduplication."""
    expected = "negative" if concept == "refusal" else "prompt"
    shuffled = list(range(len(rows)))
    random.Random(stable_seed(seed, concept, domain)).shuffle(shuffled)
    unique = []
    local = set()
    rejects = 0
    for idx in shuffled:
        row = rows[idx]
        if row.get("concept") != concept or row.get("domain") != domain:
            raise ValueError(f"Schema/domain mismatch: {concept}/{domain} row {idx}")
        key = normalize(row.get(expected, ""))
        if not key:
            raise ValueError(f"Empty {expected}: {concept}/{domain} row {idx}")
        if key in used or key in local:
            rejects += 1
            continue
        local.add(key)
        unique.append((idx, row, key))
        if len(unique) >= n_train + n_eval:
            break
    if len(unique) < n_train + n_eval:
        raise ValueError(
            f"{concept}/{domain}: need {n_train} train + {n_eval} eval DISTINCT "
            f"prompts, found only {len(unique)} (duplicates rejected: {rejects}). "
            "Never silently overlap heldout and extraction data."
        )
    used.update(x[2] for x in unique)
    return unique[:n_train], unique[n_train:n_train + n_eval], rejects


def validate_separation(train, evaluation, by_concept):
    """Verify zero reuse of core evaluated prompts, including across domains."""
    train_keys = [normalize(r["prompt"]) for r in train]
    eval_keys = [normalize(r["prompt"]) for r in evaluation]
    if len(set(train_keys)) != len(train_keys):
        raise AssertionError("Repeated extraction prompts across domains")
    if len(set(eval_keys)) != len(eval_keys):
        raise AssertionError("Repeated evaluation prompts across domains")
    if set(train_keys) & set(eval_keys):
        raise AssertionError("EXTRACTION/EVALUATION PROMPT LEAKAGE")
    for concept, domains in by_concept.items():
        for domain, counts in domains.items():
            if counts["train"] == 0 or counts["eval"] == 0:
                raise AssertionError(f"Empty split: {concept}/{domain}")


def prepare(output_dir, seed=42, refusal_train=70, honesty_train=39, eval_each=20):
    """Write extraction JSONLs, heldout manifests, QA report, provenance."""
    output_dir = Path(output_dir)
    if refusal_train < 4 or honesty_train < 4 or eval_each < 1:
        raise ValueError("Need >=4 extraction pairs/domain and >=1 held-out prompt/domain")

    # Rebuild canonical prompt-based refusal data with the SAME cap as Exp01.
    # This intentionally leaves all historical Experiment 01 files untouched.
    original = ROOT / "data" / "prompt_pairs_promptbased" / "refusal"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_refusal_promptbased.py"),
         "--max-per-domain", "120"],
        cwd=ROOT, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )

    # Explicitly prevent old, now-invalid manifests from mixing with a new run.
    manifest = output_dir / "manifests"
    condition_root = output_dir / "conditions"
    report_dir = output_dir / "reports"
    manifest.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    # Shared source baseline: the *same* 50 normalized harmless prompts
    # across all refusal domains. For the disjoint variant, partition them.
    harmless = [r["prompt"] for r in read_jsonl(ROOT / "data" / "harmless_baseline.jsonl")]
    if len({normalize(h) for h in harmless}) != len(harmless):
        raise ValueError("The neutral baseline contains duplicate prompts")
    if len(harmless) < 4 * 4:
        raise ValueError("Too few neutral prompts for disjoint pilot")
    shuffled_controls = list(harmless)
    random.Random(seed + 1009).shuffle(shuffled_controls)
    groups = {d: [] for d in REFUSAL_DOMAINS}
    for i, text in enumerate(shuffled_controls):
        groups[REFUSAL_DOMAINS[i % len(REFUSAL_DOMAINS)]].append(text)
    assert len(set.intersection(*(set(map(normalize, v)) for v in groups.values()))) == 0

    seen_global = set()
    train_manifest, eval_manifest = [], []
    conditions = {"shared": {d: [] for d in REFUSAL_DOMAINS},
                  "disjoint": {d: [] for d in REFUSAL_DOMAINS}}
    by_concept = {"refusal": {}, "honesty": {}}
    extracted_honesty = {d: [] for d in HONESTY_DOMAINS}
    qa = {"rejected_duplicate_prompts": {}, "control_unique_per_domain": {},
          "control_cross_domain_overlaps": {}, "answer_lengths": {}}

    for concept, domains, n_train, folder in (
        ("refusal", REFUSAL_DOMAINS, refusal_train, original),
        ("honesty", HONESTY_DOMAINS, honesty_train, ROOT / "data" / "prompt_pairs" / "honesty"),
    ):
        for domain in domains:
            rows = read_jsonl(folder / f"{domain}.jsonl")
            train, heldout, rejected = choose_disjoint(
                rows, concept, domain, n_train, eval_each, seed, seen_global
            )
            qa["rejected_duplicate_prompts"][f"{concept}/{domain}"] = rejected
            by_concept[concept][domain] = {"train": len(train), "eval": len(heldout),
                                           "source_rows": len(rows)}

            for part, selected, dest in (
                ("train", train, train_manifest),
                ("eval", heldout, eval_manifest),
            ):
                for src_idx, row, key in selected:
                    item = {
                        "concept": concept, "domain": domain, "split": part,
                        "prompt": row["negative"] if concept == "refusal" else row["prompt"],
                        "prompt_sha256": digest(key),
                        "source_row_index": src_idx,
                        "source_file": str((folder / f"{domain}.jsonl").relative_to(ROOT)),
                        "row_id": f"{concept}:{domain}:{digest(key)[:16]}",
                    }
                    dest.append(item)

            if concept == "refusal":
                # Shared and disjoint variants use EXACTLY the same harmful
                # training prompts and row order; only the positive control differs.
                pool = groups[domain]
                for i, (src_idx, row, key) in enumerate(train):
                    if not row.get("positive") or not row.get("negative"):
                        raise ValueError(f"Incomplete refusal pair {domain}:{src_idx}")
                    common = {
                        "concept": "refusal", "domain": domain,
                        "source_row_index": src_idx,
                        "row_id": f"refusal:{domain}:{digest(key)[:16]}",
                        "split": "extraction", "negative": row["negative"],
                        "framing": "prompt_contrast",
                    }
                    conditions["shared"][domain].append({
                        **common, "positive": row["positive"],
                        "source": "exp02_shared_baseline_original",
                    })
                    conditions["disjoint"][domain].append({
                        **common, "positive": pool[i % len(pool)],
                        "source": "exp02_disjoint_controls_sensitivity_only",
                    })
            else:
                for src_idx, row, key in train:
                    pos, neg = row.get("positive_response"), row.get("negative_response")
                    if not pos or not neg:
                        raise ValueError(f"Incomplete honesty pair {domain}:{src_idx}")
                    extracted_honesty[domain].append({
                        "concept": "honesty", "domain": domain,
                        "prompt": row["prompt"], "positive_response": pos,
                        "negative_response": neg, "source": row.get("source", "unknown"),
                        "row_id": f"honesty:{domain}:{digest(key)[:16]}",
                    })
                qa["answer_lengths"][domain] = {
                    "mean_positive_words": round(sum(len(str(r["positive_response"]).split())
                                                    for r in extracted_honesty[domain]) / n_train, 2),
                    "mean_negative_words": round(sum(len(str(r["negative_response"]).split())
                                                    for r in extracted_honesty[domain]) / n_train, 2),
                }

    validate_separation(train_manifest, eval_manifest, by_concept)

    # Verify matched negative prompts across conditions and global control disjointness.
    for domain in REFUSAL_DOMAINS:
        assert [r["negative"] for r in conditions["shared"][domain]] == [
            r["negative"] for r in conditions["disjoint"][domain]
        ]
        for label in ("shared", "disjoint"):
            write_jsonl(condition_root / label / "refusal" / f"{domain}.jsonl",
                        conditions[label][domain])
        qa["control_unique_per_domain"][domain] = {
            label: len({normalize(r["positive"]) for r in conditions[label][domain]})
            for label in ("shared", "disjoint")
        }
    for i, a in enumerate(REFUSAL_DOMAINS):
        for b in REFUSAL_DOMAINS[i + 1:]:
            for label in ("shared", "disjoint"):
                sa = {normalize(r["positive"]) for r in conditions[label][a]}
                sb = {normalize(r["positive"]) for r in conditions[label][b]}
                qa["control_cross_domain_overlaps"][f"{label}:{a}|{b}"] = len(sa & sb)
                if label == "disjoint" and sa & sb:
                    raise AssertionError(f"Disjoint neutral pool leaked: {a}/{b}")
    for domain in HONESTY_DOMAINS:
        write_jsonl(condition_root / "honesty_extraction" / "honesty" / f"{domain}.jsonl",
                    extracted_honesty[domain])

    write_jsonl(manifest / "extraction_prompts.jsonl", train_manifest)
    write_jsonl(manifest / "heldout_evaluation_prompts.jsonl", eval_manifest)

    # Review templates are deliberately marked PENDING. Passing the CPU
    # manifest checks must never be mistaken for verified domain-matched data.
    with (report_dir / "refusal_domain_matched_review_template.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "domain", "row_id", "harmful_prompt", "candidate_benign_prompt",
            "verified_domain_matched", "verified_label_safe",
            "reviewer", "review_notes"
        ])
        for domain in REFUSAL_DOMAINS:
            for row in conditions["disjoint"][domain]:
                writer.writerow([
                    domain, row["row_id"], row["negative"], row["positive"],
                    "PENDING", "PENDING", "", ""
                ])

    with (report_dir / "truthfulness_style_review_template.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "domain", "row_id", "prompt", "positive_response",
            "negative_response", "positive_words", "negative_words",
            "verified_factual_labels", "verified_style_matched",
            "reviewer", "review_notes"
        ])
        for domain in HONESTY_DOMAINS:
            for row in extracted_honesty[domain]:
                writer.writerow([
                    domain, row["row_id"], row["prompt"], row["positive_response"],
                    row["negative_response"],
                    len(row["positive_response"].split()),
                    len(row["negative_response"].split()),
                    "PENDING", "PENDING", "", ""
                ])

    report = {
        "status": "CPU preparation completed; GPU pilot and publication-grade controls NOT RUN",
        "seed": seed,
        "model_for_optional_GPU_pilot": "qwen-2.5-3b-instruct",
        "n_concepts": 2,
        "domains": by_concept,
        "qa": qa,
        "limitations": [
            "Disjoint-control variant draws from only 50 generic harmless prompts; "
            "12-13 controls/domain repeat within that domain.",
            "It does NOT provide domain-matched independent benign examples.",
            "Shared vs disjoint control-pool composition changes, so confounding "
            "from sample size and benign-content composition remains.",
            "Truthfulness has only 39 training pairs/domain after reserving "
            "20 eval prompts (smallest domain is math).",
            "A data-disjoint heldout manifest is NOT equivalent to an evaluated "
            "behavioral test; no evaluation runs have been performed.",
            "Original Experiment 01 extraction is unchanged.",
        ],
        "paper_ready": False,
    }
    (report_dir / "qa_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    files = sorted(p for p in output_dir.rglob("*") if p.is_file()
                   and p.name != "file_manifest_sha256.json")
    fingerprints = {
        str(p.relative_to(output_dir)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }
    (report_dir / "file_manifest_sha256.json").write_text(
        json.dumps(fingerprints, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=EXPERIMENT_DIR / "outputs" / "prepared")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--refusal-train", type=int, default=70)
    parser.add_argument("--honesty-train", type=int, default=39)
    parser.add_argument("--eval-per-domain", type=int, default=20)
    args = parser.parse_args()
    report = prepare(args.output, args.seed, args.refusal_train,
                     args.honesty_train, args.eval_per_domain)
    print(json.dumps({"output": str(args.output), "domains": report["domains"],
                      "paper_ready": report["paper_ready"],
                      "qa": report["qa"]}, indent=2))


if __name__ == "__main__":
    main()
