# Experiment 02a — CPU preparation archive

Status: PREPARATION COMPLETE AND AUDITED; GPU EXPERIMENT 02b NOT RUN.
Source: user-uploaded ACL_Experiment_02_Preparation_Manifests.zip (29 Dec 2026).

## Provenance
- Original user ZIP SHA-256: 1dd29475af8ffd3b0e3328eb52e46f8fa837a3a251bba0f38928e1bf1e445b6d
- Original ZIP: 32 regular output files, 12 figures (SVG, PDF, PNG).
- Independent local audit of user ZIP: 151 of 151 checks passed.
- This is a GitHub Actions reproduction from the same notebook code.
- All 18 data/manifest/QA files match the original upload byte-for-byte.
- The figures were regenerated from the same data; metadata and renderer
  versions may affect exact graphical file bytes.
- Reproduced ZIP SHA-256: e4002becf1f47c49a7ca762df8d4fb408ac44f02834cb9b6393f0adc31e8fc5e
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
