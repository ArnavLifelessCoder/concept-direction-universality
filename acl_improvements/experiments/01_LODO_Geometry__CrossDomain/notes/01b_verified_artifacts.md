# Experiment 01 — user-submitted Kaggle addendum, verified and archived

**Status: CLOSED and complete within the planned descriptive geometry scope.** No more Experiment 01 reruns or changes to the original bootstrap are required.

## Provenance and checks

- Source file received from the user: `ACL_Experiment_01_Random_Baseline_Addendum(1).zip`.
- Uploaded ZIP SHA-256: `188c270dac8b4d16d61c8c573c7302984ccf01f16df452192c1eefaea7a5612e`.
- ZIP members (6): `old_vs_lodo_with_N.csv`, `layerwise_vs_random_lodo.csv`, `random_direction_reference.json`, `METHODS_AND_LIMITATIONS.txt`, `exp01_addendum_refusal.png`, `exp01_addendum_honesty.png`.
- Checked 72 distinct layer-wise rows, 36 layers per concept, no missing or nonfinite values, and agreement with the full-precision previous Experiment 01 summary.
- Old/new mean scores match aggregated per-layer scores. N=91 per refusal domain (364 pair rows across 4 domains); N=59 per truthfulness domain (236 pair rows). N counts **contrast rows**, not independent harmless controls.
- Independently reran the notebook's **10,000-draw seeded Monte Carlo random reference** and reproduced all recorded moments and quantiles to numerical precision (largest discrepancy around 6e-12).
- `old_vs_lodo_with_N.csv`, `random_direction_reference.json`, and `METHODS_AND_LIMITATIONS.txt` here match the uploaded source **byte-for-byte**. `layerwise_vs_random_lodo.csv` is a **numerically equivalent regenerated CSV from the verified full-layer source**; its exact original bytes are retained in the uploaded ZIP (SHA-256 `63866e891f413f324a71cc570f163da88f3b783445b492aae4e9fe545c241412`).

## Co-author's requested outputs

| Concept | N per domain | Original self-inclusive | Corrected LODO | Direct pairwise |
|---|---:|---:|---:|---:|
| Refusal | 91 | 0.90834 | 0.83793 | 0.76824 |
| Truthfulness | 59 | 0.59021 | 0.22563 | 0.14241 |

**Monte Carlo reference:** 10,000 draws, four independent isotropic unit vectors of dimension 2048 each, seeded with 20261221; same LODO formula as the observed vectors.

- Random LODO mean: **−0.0002076**; reference 2.5%–97.5% interval: **[−0.0314923, 0.0301993]**.
- Random self-inclusive mean: **0.4998646**; demonstrates inclusion-induced alignment even for independent random directions.
- All 72 observed LODO layer scores exceed the **single-draw isotropic random reference's 97.5th percentile** (lowest observed truthfulness LODO=0.0570), but this is a *geometric sanity check*, not a dataset-matched chance baseline.
- The supplied "random upper-tail frequencies" are **descriptive Monte Carlo frequencies, not calibrated experiment p-values**; the 72 layer outcomes are correlated and the four observed concept vectors share structured stimuli.

## Saved paper figures

Three **editable vector SVG figures are committed directly in this directory**:

1. [Refusal — old, LODO, pairwise, Monte Carlo](fig_exp01_refusal_lodo_random.svg)
2. [Truthfulness — old, LODO, pairwise, Monte Carlo](fig_exp01_honesty_lodo_random.svg)
3. [Summary old vs LODO vs pairwise, with N](fig_exp01_summary_comparison.svg)

These GitHub SVGs are drawn from the verified original 36-layer numerical CSV plus the uploaded random-reference quantiles. The user's two **original Kaggle PNGs** remain preserved in the uploaded ZIP (SHA-256 `415dc4ebb497492533563c79e2fe88512a22d4bf3e82f972d94820824709bb4c` for refusal; `1614c085b56a5fea31eddc599a142caca32bf1eee8ba11501c62ab4b77c58305` for honesty), rather than being replaced without warning.

A separate downloadable paper-figures bundle in the ChatGPT task contains **both original Kaggle PNGs and the three refreshed figures in PNG (300 dpi), SVG, and PDF**, plus the user-submitted numerical tables and methods note. The exact local downloadable bundle is not a GitHub-hosted binary file.

## Scope and limitations

- Model: Qwen2.5-3B-Instruct, residual dimensions 2048; 36 layers, four domains/concept.
- Original refusal contrast measures **harmful vs harmless prompts**, sharing 50 harmless controls across domains. The resulting direction is not by itself a verified behavioral refusal vector.
- Truthfulness directions show weaker within-domain reliability than refusal directions. Domain variation may involve answer-format or contrast-pool confounds.
- The old percentile bootstrap results and label-swap null were **not changed**. A percentile interval need not contain the original point estimate; systematic departures should be interpreted cautiously, not "fixed" by clipping or centering.
- A high similarity to a random reference indicates above-isotropic-random geometric alignment but **does not establish causal steering, cross-model universality, or robustness to dataset controls**. Those are separate planned experiments.

**Research decision: Experiment 01 is complete.** Future experiments may test mechanisms/controlled data, but no pending Experiment 01 step remains.
