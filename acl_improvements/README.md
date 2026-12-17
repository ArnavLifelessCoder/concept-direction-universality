# ACL Main-Track Improvements (separate from WiML experiments)

This folder contains **new ACL validation experiments only**. The original
\`src/\`, \`notebooks/\`, \`paper/\` and published reports are left untouched.
Work on branch \`acl-maintrack-experiments\`; do not merge into \`main\` until reviewed.

## Co-author handoff: what to run

**Environment:** Kaggle notebook with a GPU (T4/P100) for extraction, or a
machine with Python + PyTorch. Geometry analysis itself is CPU-only.

1. Open \`notebooks/00_prepare_cache.ipynb\` in Kaggle with Internet and a GPU.
   Run cells in order. If the cached \`pos_*.pt\` and \`neg_*.pt\` tensors for
   Qwen2.5-3B-Instruct are already available, **skip this step**.
2. In the **same Kaggle session**, open \`notebooks/01_geometry_calibration.ipynb\`.
   Run all cells. It auto-uses the existing cache from \`results/activations/\`.
   Alternatively, configure \`ACTIVATION_DIR_OVERRIDE\` to point at an attached
   Kaggle Dataset folder containing those \`.pt\` files.
3. Download \`acl_improvements/outputs/geometry/\` (CSV, JSON, PNG). Send the
   complete folder, notebook output, Git commit SHA, and any error trace.
4. **Do not report results from synthetic data as scientific results.** The
   first notebook operates on real cached activations and fails if missing.

Only parameters to adjust in notebook 01:
- \`MODEL_KEYS\`: by default Qwen2.5-3B-Instruct.
- \`LAYERS\`: default [5, 18, 30] for quick validation. Set to
  \`list(range(36))\` for complete Qwen layer curves.
- \`N_BOOT\`, \`N_PERM\`, \`N_SPLITS\`: use 1000, 1000, 200 for paper results.
- \`BALANCE_DOMAINS\`: default True, subsamples each domain to the minimum
  number of pairs using the same fixed seed on every layer.

**Critical:** Original activation files were gitignored and are NOT included in
the repository. Existing \`new_results_final/*.json\` reports cannot replace
the raw paired activations needed for split-half and label-swap tests.

## Why Experiment 01 exists

Original paper: compare \`cos(domain_direction, pooled_global_direction)\` where
the global vector includes that very same domain. This inflates similarity:
four mutually orthogonal equal-length directions each have cosine 0.5 with
their own mean. Experiment 01 additionally computes:

- **LODO cosine**: compare each domain with a global direction formed from
  the other three domains (using raw mean differences, normalized only at cosine).
- **Pairwise cosines**: all six domain-to-domain comparisons.
- **Split-half within-domain reliability**: independently estimated directions
  from disjoint halves; shows whether noisy extraction is a plausible explanation.
- **Within-pair label-swap null**: swap positive/negative labels randomly
  within pairs and recompute statistics.
- **Paired-example bootstrap CIs**: resample whole positive/negative pairs,
  recomputing all directions, 95% percentile intervals.

The label-swap null assumes exchangeability within each pair; its interpretation
is limited by repeated/shared controls, particularly the original refusal data.
The dataset-control experiment later in this series will address that confound.

**Do not reuse the old global direction vectors for LODO.** This experiment
deliberately recomputes directions from raw activations.

## Roadmap (one experiment at a time)

| ID | Experiment | Status | Who runs it |
|---|---|---|---|
| 01 | Corrected geometry, baselines, confidence intervals | notebook + tests added; GPU run pending | co-author (CPU after cache) |
| 02 | Strictly disjoint evaluation manifests + dataset controls | planned | team |
| 03 | Truthfulness cross-domain causal steering | planned | co-author (GPU) |
| 04 | Larger refusal steering sweep with paired uncertainty | planned | co-author (GPU) |
| 05 | Cross-family model validation | planned | co-author (GPU) |

We will only add the next numbered notebook after checking the previous one's
outputs. Existing numerical results are **not** silently changed by this folder.

## Output convention

\`\`\`text
acl_improvements/
  README.md
  geometry_calibration.py
  notebooks/
    00_prepare_cache.ipynb
    01_geometry_calibration.ipynb
  tests/test_geometry.py
  outputs/geometry/             # generated, gitignored
\`\`\`

## CPU test command

From the repository root:

\`\`\`bash
python -m pytest acl_improvements/tests -q
\`\`\`

All research runs should record: code commit SHA, Python/torch/transformers
versions, model revision, dataset manifest/hash, random seed, layer indices,
number of training pairs, and number of independent test prompts. Do not mix
training and evaluation examples, or silently reuse incomplete caches.
