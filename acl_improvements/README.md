# ACL Main-Track Improvements (separate from WiML experiments)

## Experiments — start here (co-author navigation)

| Folder | Very short description | Status |
|---|---|---|
| **[01_LODO_Geometry__CrossDomain](experiments/01_LODO_Geometry__CrossDomain/)** | **Old vs LODO vs random — 36 layers** | **Complete** |
| **[02_DatasetControls__DisjointHoldouts](experiments/02_DatasetControls__DisjointHoldouts/)** | **Shared controls vs disjoint + strict holdouts** | **02a archived; 02b three-layer GPU pilot audited; final controls pending** |

Open the numbered folders above for **Experiment 01's 36-layer analysis and Experiment 02a's audited CPU preparation**. Experiment 02a has its complete dataset/holdout manifests, QA reports and SVG/PDF/PNG figure archive under its dated results directory. This is NOT a completed GPU/LODO comparison. This is the canonical entry point; older `completed_results/` and `notebooks/` paths remain available to avoid breaking previous links.

This folder contains **new ACL validation experiments only**. The original
`src/`, `notebooks/`, `paper/` and published reports are left untouched.
Work on branch `acl-maintrack-experiments`; do not merge into `main` until reviewed.

## Optional reproduction steps for Experiment 01 (already complete)

**The complete 36-layer run and random-baseline addendum are already committed under [Experiment 01](experiments/01_LODO_Geometry__CrossDomain/). Do not rerun them to obtain the existing paper figures or results.** The following instructions are for independent reproduction only.

**Environment:** Kaggle notebook with a GPU (T4/P100) for extraction, or a
machine with Python + PyTorch. Geometry analysis itself is CPU-only.

1. Open `notebooks/01_geometry_calibration.ipynb` in Kaggle. Enable
   **Internet and GPU**, then click **Run All**. The notebook clones this
   branch, checks for real cached activations, and extracts missing caches
   using the original pipeline. A pre-extraction-only notebook is also
   available as `00_prepare_cache.ipynb` for advanced users.
2. If you already have cached `pos_*.pt` and `neg_*.pt` tensors attached
   as a Kaggle Dataset, point `ACTIVATION_DIR_OVERRIDE` at that folder;
   then the analysis itself runs on CPU. Kaggle sessions do NOT automatically
   share files between separate notebooks.
3. Download `acl_improvements/outputs/geometry/` (CSV, JSON, PNG). Send the
   complete folder, notebook output, Git commit SHA, and any error trace.
4. **Never report synthetic data as results.** The main notebook requires
   real activations and fails loudly if data are missing or incomplete.

Only parameters to adjust in notebook 01:
- `MODEL_KEYS`: by default Qwen2.5-3B-Instruct.
- `LAYERS`: default [5, 18, 30] for quick validation. Set to
  `list(range(36))` for complete Qwen layer curves.
- `N_BOOT`, `N_PERM`, `N_SPLITS`: use 1000, 1000, 200 for paper results.
- `BALANCE_DOMAINS`: default True, subsamples each domain to the minimum
  number of pairs using the same fixed seed on every layer.

**Critical:** Original activation files were gitignored and are NOT included in
the repository. Existing `new_results_final/*.json` reports cannot replace
the raw paired activations needed for split-half and label-swap tests.

## Kaggle error: Could not resolve host github.com

This means Kaggle cannot reach GitHub (typically **Internet is OFF**).
In the Kaggle notebook, open **Settings -> Internet -> On**, restart the
session, and rerun from the beginning. The repository URL is correct.

If Internet access cannot be enabled, download the
[`acl-maintrack-experiments` branch](https://github.com/ArnavLifelessCoder/concept-direction-universality/tree/acl-maintrack-experiments)
on your computer, upload the **unzipped** repo folder as a Kaggle Dataset,
and attach it via **Add Input**. Notebook 01 can detect an attached repo
containing both `config.py` and `acl_improvements/geometry_calibration.py`.

**Note:** offline repository access does not provide missing Hugging Face model
weights. For offline extraction you must attach the model weights and provide
the required Python packages separately; otherwise run with Internet enabled.
You must reimport the notebook from GitHub to pick up changes made after
you copied it into Kaggle (Kaggle copies do not update automatically).

## Qwen multi-GPU extraction error: indices on cuda:1

If the notebook fails in `src/extraction/hooks.py` with
`RuntimeError: indices should be either on cpu or on the same device as the indexed tensor`,
it is a device-placement issue when Hugging Face `device_map="auto"` shards
Qwen across GPUs. The **ACL branch now fixes this in the original hook** by
moving the attention mask to each layer's activation device before indexing.

In an already-cloned Kaggle session:

```python
import subprocess
subprocess.run(
    ["git", "-C", "/kaggle/working/concept-direction-universality",
     "pull", "--ff-only", "origin", "acl-maintrack-experiments"],
    check=True,
)
```

Then **restart the Python kernel** (not a full session teardown) and rerun the
notebook. Restarting is necessary because Python may still have the old
`src.extraction.hooks` module loaded.

The regression checks are in
`acl_improvements/tests/test_multigpu_hooks.py`; they verify right- and
left-padding, masked means, and CPU/GPU / dual-GPU mask-index alignment.

## Why Experiment 01 exists

Original paper: compare `cos(domain_direction, pooled_global_direction)` where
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
| 01 | Corrected geometry, baselines, confidence intervals | **CLOSED: 36/36 layers audited, outputs archived** | co-author (completed) |
| 02 | Strictly disjoint evaluation manifests + dataset controls | **scaffold ready; CPU preparation run pending** | team |
| 03 | Truthfulness cross-domain causal steering | planned | co-author (GPU) |
| 04 | Larger refusal steering sweep with paired uncertainty | planned | co-author (GPU) |
| 05 | Cross-family model validation | planned | co-author (GPU) |

We will only add the next numbered notebook after checking the previous one's
outputs. Existing numerical results are **not** silently changed by this folder.

## Experiment 01 — CLOSED: complete 36-layer geometry run (21 Dec 2026)

The full-layer run has been numerically audited (72 rows; both concepts;
layers 0–35; no missing values; complete JSON/CSV/matrix consistency). **Experiment 01 is CLOSED within its descriptive scope.** No proven computational error warrants rerunning it. See the
[36-layer review and all-layer metrics archive](completed_results/experiment01_geometry_36_layers/).

**Result:** mean LODO 0.838 for refusal vs 0.226 for truthfulness, with
refusal higher at all 36 measured layers. **Interpretation caveat:** shared
harmless controls, concept contrast construction, unreliable truthfulness
directions, and shifted bootstrap percentile intervals still prevent strong
universality or causal claims. The controlled-data follow-up is not yet done.

The GitHub archive contains the **byte-identical original full-precision 72-row CSV**, a rounded 72-row summary, and the methodological audit. The user's original ZIP (SHA-256:
`98631bdea5ecf14b823f472a8a71d16adddeaeb7ba07f7f7389bdf7de8571acc`)
contains the exact JSON, all 72 domain-pair matrices and original PNG plots;
**these original binary/full-precision source files have not been committed**.

## Experiment 01 — fully archived, including user-run addendum and paper figures

The user-uploaded final Kaggle addendum was independently checked (72 rows,
10,000-draw seeded Monte Carlo reproduction, old-vs-LODO and N matches).
See [verified Kaggle addendum + three vector paper figures](completed_results/experiment01_geometry_36_layers/addendum_verified/README.md).
Original user-run PNGs are preserved in the uploaded ZIP; paper figures were
also generated in SVG, PDF and 300-dpi PNG for reuse.

**Status: CLOSED. No pending Experiment 01 analysis, figure, or rerun.**
For future research experiments, always generate and archive figures alongside
numeric results, preferably SVG/PDF plus high-resolution PNG.

## Experiment 01 — co-author addendum COMPLETE (random LODO baseline and comparison N)

The [CPU-only 01b notebook](notebooks/01b_random_baseline_and_old_vs_lodo.ipynb)
reproduces the independent isotropic random-direction sanity check and
old/self-inclusive vs corrected LODO comparisons, with balanced N per domain.
It only reads the existing verified 36-layer CSV and pair-count manifest.

**This addendum has already been run independently on the uploaded full-layer
archive**, and [its table, null-reference parameters, and methodological
limitations](completed_results/experiment01_geometry_36_layers/ADDENDUM_RANDOM_BASELINE.md)
have been archived. Random LODO reference mean ≈0 and 95% single-draw
reference range ≈[-0.0315, 0.0302]; original self-inclusive random reference
≈0.5, illustrating self-inclusion bias. The original experiment's model
activations, bootstrap intervals, and sign-flip null are unchanged.

**Experiment 01 stays CLOSED.** The 01b notebook may be rerun by co-authors
for verification, but no GPU run or further requested action is needed.

## Completed preliminary run: Experiment 01

The first real Qwen 3B Instruct run (layers 5, 18, 30) has been numerically
archived under
[`preliminary_results/experiment01_qwen3b_3layers/`](preliminary_results/experiment01_qwen3b_3layers/).
This contains the exact recorded six-row summary, a lossless compressed copy
of the complete numerical JSON, and a methodological review.

It is **not** the paper-final 36-layer run. Raw activation tensors and original
PNG figures were not included in the GitHub archive; they remain with the
original Kaggle ZIP and can be regenerated from the notebooks.

## Dataset audit (already completed; informs Experiment 02)

After the preliminary run, a CPU-only audit checked the current contrast
datasets for repeated/shared harmless controls, answer-length differences,
and source/count imbalance:

```bash
python scripts/build_refusal_promptbased.py --max-per-domain 120
python -m acl_improvements.dataset_audit
```

The command writes `acl_improvements/data_audit_results/dataset_audit.json`
and `dataset_audit.csv` and prints a short per-domain report. **No GPU or
model download is required.** This audit was already run: all four refusal
domains reused exactly 50 harmless prompts, and truthfulness had unequal
domain sizes. The dataset-controls question is a distinct follow-up; it does
not reopen Experiment 01.

The geometry script also now records the bootstrap mean and estimated bias,
and explicitly flags percentile intervals that exclude the point estimate.
This is transparency/diagnostics, not a claim that a shifted percentile CI is
incorrect or that it has been statistically repaired.

## Output convention

```text
acl_improvements/
  README.md
  geometry_calibration.py
  notebooks/
    00_prepare_cache.ipynb
    01_geometry_calibration.ipynb
  tests/test_geometry.py
  outputs/geometry/             # generated, gitignored
```

## CPU test command

From the repository root:

```bash
python -m pytest acl_improvements/tests -q
```

All research runs should record: code commit SHA, Python/torch/transformers
versions, model revision, dataset manifest/hash, random seed, layer indices,
number of training pairs, and number of independent test prompts. Do not mix
training and evaluation examples, or silently reuse incomplete caches.
