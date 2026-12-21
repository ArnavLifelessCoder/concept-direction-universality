"""CPU-only audit of the exact current contrast datasets (no GPU or model download).

Run:
  python -m acl_improvements.dataset_audit

Writes acl_improvements/data_audit_results/dataset_audit.json and .csv.
This audits the existing data; it does not automatically claim any new pairs
are valid or repair possible construct/data leakage issues.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "acl_improvements" / "data_audit_results"


def read_rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def word_count(text):
    return len(str(text).split())


def audit_concept(concept, sources):
    all_data = {}
    for domain, path in sources.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. For refusal, first run "
                "'python scripts/build_refusal_promptbased.py --max-per-domain 120'"
            )
        rows = read_rows(path)
        if not rows:
            raise ValueError(f"No data found in {path}")
        pair_mode = {"standalone" if "positive" in r else "shared_prompt" for r in rows}
        if len(pair_mode) != 1:
            raise ValueError(f"Mixed data schemas in {path}: {pair_mode}")
        mode = next(iter(pair_mode))
        base = []
        positives = []
        negatives = []
        for r in rows:
            if mode == "standalone":
                prompt = r["negative"]  # harmful prompt
                pos, neg = r["positive"], r["negative"]
            else:
                prompt = r.get("prompt", "")
                pos, neg = r["positive_response"], r["negative_response"]
            base.append(prompt.strip().casefold())
            positives.append(pos.strip().casefold())
            negatives.append(neg.strip().casefold())
        plus_tokens = [word_count(t) for t in positives]
        minus_tokens = [word_count(t) for t in negatives]
        sources_counter = Counter(r.get("source", "unknown") for r in rows)
        all_data[domain] = {
            "mode": mode, "rows": rows,
            "prompts": base, "positives": positives, "negatives": negatives,
            "count": len(rows),
            "unique_prompts": len(set(base)),
            "unique_positive_texts": len(set(positives)),
            "unique_negative_texts": len(set(negatives)),
            "duplicate_prompts": len(rows) - len(set(base)),
            "avg_positive_words": sum(plus_tokens) / len(plus_tokens),
            "avg_negative_words": sum(minus_tokens) / len(minus_tokens),
            "avg_abs_word_gap": sum(abs(a-b) for a, b in zip(plus_tokens, minus_tokens)) / len(rows),
            "sources": dict(sources_counter),
        }
    # Repeated controls across domains can create a shared term in all directions.
    collisions = {}
    keys = list(all_data)
    for i, d in enumerate(keys):
        for e in keys[i+1:]:
            collisions[f"{d} | {e}"] = {
                "shared_positive_texts": len(set(all_data[d]["positives"]) & set(all_data[e]["positives"])),
                "shared_prompts": len(set(all_data[d]["prompts"]) & set(all_data[e]["prompts"])),
            }
    return {
        "concept": concept,
        "domain_rows": {
            d: {k:v for k, v in r.items() if k not in {"mode","rows","prompts","positives","negatives"}}
            for d, r in all_data.items()
        },
        "domain_schemas": {d:r["mode"] for d,r in all_data.items()},
        "cross_domain_overlap": collisions,
    }


def run(output=DEFAULT_OUTPUT):
    from config import CONCEPTS
    data = ROOT / "data"
    by_concept = {
        "refusal": data / "prompt_pairs_promptbased" / "refusal",
        "honesty": data / "prompt_pairs" / "honesty",
    }
    reports = {}
    for concept, root in by_concept.items():
        files = {d: root / f"{d}.jsonl" for d in CONCEPTS[concept].domains}
        reports[concept] = audit_concept(concept, files)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "dataset_audit.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    with (output / "dataset_audit.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["concept", "domain", "pairs", "unique_prompts", "duplicate_prompts",
                         "unique_positive_texts", "unique_negative_texts",
                         "avg_positive_words", "avg_negative_words", "avg_abs_word_gap"])
        for concept, result in reports.items():
            for domain, r in result["domain_rows"].items():
                writer.writerow([concept, domain, r["count"], r["unique_prompts"],
                                 r["duplicate_prompts"], r["unique_positive_texts"],
                                 r["unique_negative_texts"], round(r["avg_positive_words"], 2),
                                 round(r["avg_negative_words"], 2), round(r["avg_abs_word_gap"], 2)])
    print(f"Data audit saved: {output}")
    for concept, report in reports.items():
        print(f"\n{concept}")
        for domain, counts in report["domain_rows"].items():
            print(f"  {domain:20} {counts['count']:3} pairs; "
                  f"{counts['unique_positive_texts']:3} distinct positive examples; "
                  f"avg answer length gap {counts['avg_abs_word_gap']:.1f} words")
        print("  Cross-domain overlap:", report["cross_domain_overlap"])
    return reports


if __name__ == "__main__":
    run()
