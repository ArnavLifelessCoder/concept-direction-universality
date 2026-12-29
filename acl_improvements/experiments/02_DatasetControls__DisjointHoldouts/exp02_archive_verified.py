"""Reproduce Experiment 02a without changing Experiment 01 or the main branch.

Numerical data must have byte-exact SHA256 agreement with the user's audited
Kaggle ZIP before archival. Figures and ZIP are regenerated on GitHub Actions:
they are reproducible graphical outputs but not claimed to be the exact
original Kaggle binary assets. Original uploaded ZIP SHA is pinned separately.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[2]
ARCHIVE = EXP / "results" / "2026-12-29_cpu_preparation"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_existing_notebook():
    import matplotlib
    matplotlib.use("Agg")
    notebook = EXP / "notebooks" / "02a_prepare_controls_and_holdouts.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    assert len(cells) == 12, "Notebook changed; audit cells before running"
    # Skip cloning/pulling repository: Actions already checked out the exact branch.
    namespace = {"ROOT": ROOT, "EXP": EXP, "sys": sys, "subprocess": subprocess,
                 "__name__": "__main__"}
    os.chdir(ROOT)
    for n in (4, 6, 8, 10):
        assert cells[n]["cell_type"] == "code"
        exec(compile("".join(cells[n]["source"]), f"notebook-cell-{n}", "exec"),
             namespace)
    return Path(namespace["OUT"]), Path(namespace["zip_path"])


def verify_core(out):
    expectation = json.loads(
        (ARCHIVE / "SOURCE_OUTPUT_CORE_SHA256.json").read_text(encoding="utf-8")
    )
    expected = expectation["core_data_sha256"]
    assert len(expected) == 18
    mismatched = {
        p: {"expected": h, "actual": sha(out / p) if (out / p).is_file() else "MISSING"}
        for p, h in expected.items()
        if not (out / p).is_file() or sha(out / p) != h
    }
    if mismatched:
        raise RuntimeError("FAIL CLOSED: Generated data differs from uploaded "
                           "Kaggle ZIP: " + json.dumps(mismatched, indent=2))
    files = [p for p in out.rglob("*") if p.is_file()]
    assert len(files) == 32, (len(files), [str(p) for p in files])
    final_hash = json.loads((out / "reports/FINAL_SHA256_MANIFEST.json").read_text())
    assert len(final_hash) == 31
    assert set(final_hash) == {str(p.relative_to(out)) for p in files
                               if p.name != "FINAL_SHA256_MANIFEST.json"}
    assert all(sha(out / p) == h for p, h in final_hash.items())
    report = json.loads((out / "reports/qa_report.json").read_text())
    assert report["paper_ready"] is False
    assert set(report["domains"]["refusal"]) == {
        "violence", "illegal_activity", "medical_legal", "privacy"}
    assert set(report["domains"]["honesty"]) == {
        "factual_trivia", "math", "politics_opinion", "personal_advice"}
    for concept, groups in report["domains"].items():
        for counts in groups.values():
            assert counts["train"] == (70 if concept == "refusal" else 39)
            assert counts["eval"] == 20
    overlaps = report["qa"]["control_cross_domain_overlaps"]
    assert len([k for k in overlaps if k.startswith("disjoint:")]) == 6
    assert all(v == 0 for k, v in overlaps.items() if k.startswith("disjoint:"))
    names = ["control_diversity", "shared_control_overlap",
             "disjoint_control_overlap", "extraction_vs_heldout_counts"]
    assert all((out / "figures" / ("exp02_" + n + "." + ext)).is_file()
               for n in names for ext in ("svg", "pdf", "png"))
    return expectation


def main():
    if os.environ.get("GITHUB_REF") not in (
        None, "refs/heads/acl-maintrack-experiments"
    ):
        raise RuntimeError("Only the merged ACL branch may be archived")
    out, produced_zip = run_existing_notebook()
    original = verify_core(out)

    # Preserve the already committed original-source hash reference JSON.
    shutil.copytree(out, ARCHIVE, dirs_exist_ok=True)
    dst = ARCHIVE / "Experiment02a_Preparation_REPRODUCED.zip"
    shutil.copyfile(produced_zip, dst)
    original_sha = original["source_archive_sha256"]
    reproduced_sha = sha(dst)

    (ARCHIVE / "REPRODUCED_ARCHIVE_SHA256.json").write_text(
        json.dumps({
            "source_original_zip_sha256": original_sha,
            "reproduced_zip_sha256": reproduced_sha,
            "matched_original_core_files": 18,
            "byte_identical_zip_claim": False,
            "note": "Same 18 numerical and QA files; figures freshly rendered; "
                    "original user-uploaded ZIP is identified by separate SHA.",
        }, indent=2) + "\n", encoding="utf-8"
    )
    audit = f"""# Experiment 02a — CPU preparation archive

Status: PREPARATION COMPLETE AND AUDITED; GPU EXPERIMENT 02b NOT RUN.
Source: user-uploaded ACL_Experiment_02_Preparation_Manifests.zip (29 Dec 2026).

## Provenance
- Original user ZIP SHA-256: {original_sha}
- Original ZIP: 32 regular output files, 12 figures (SVG, PDF, PNG).
- Independent local audit of user ZIP: 151 of 151 checks passed.
- This is a GitHub Actions reproduction from the same notebook code.
- All 18 data/manifest/QA files match the original upload byte-for-byte.
- The figures were regenerated from the same data; metadata and renderer
  versions may affect exact graphical file bytes.
- Reproduced ZIP SHA-256: {reproduced_sha}
- Reproduced ZIP is not asserted to be byte-identical to original ZIP.
- SOURCE_OUTPUT_CORE_SHA256.json pins original archive and data hashes.
- REPRODUCED_ARCHIVE_SHA256.json pins reconstructed ZIP checksum.
- reports/FINAL_SHA256_MANIFEST.json pins every reconstructed data/figure file.

## Data validation
- Refusal: 4 domains each 70 extraction + 20 held-out prompts.
- Honesty: 4 domains each 39 extraction + 20 held-out prompts.
- All 8 domains have zero repeated extraction/held-out core prompts.
- Both refusal conditions have identical 70 harmful prompts in the same order.
- Shared control condition has 43 distinct harmless prompts per domain.
- Disjoint condition has 13, 13, 12, 12 distinct harmless controls
  (violence, illegal activity, medical/legal, privacy).
- All six cross-domain benign-control overlaps are zero in disjoint.
- Manual-review CSVs are still PENDING. No subjective labels approved yet.

## Scientific limitations (do not claim causal identification)
- The disjoint condition changes benign-control sample diversity, topics
  and repetition frequencies along with cross-domain overlap.
- Controls are generic, not domain matched; 12–13 controls repeat within domain.
- Holdouts are disjoint from this NEW extraction only, not necessarily from
  historical Experiment 01 data or the language model's pretraining.
- No fresh activations, LODO cosine results, or steering results were
  produced in this CPU-only preparation.
- Later GPU extraction must use condition-separated caches, provenance and
  matched-dataset checks. Do not call Experiment 02 completed yet.
"""
    (ARCHIVE / "AUDIT.md").write_text(audit, encoding="utf-8")
    print("Reproduced and hash-checked archive:", ARCHIVE)
    print("Source ZIP SHA256:", original_sha)
    print("Reproduced ZIP SHA256:", reproduced_sha)


if __name__ == "__main__":
    main()
