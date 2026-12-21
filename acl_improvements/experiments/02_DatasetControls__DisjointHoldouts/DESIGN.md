# Experiment 02 — Protocol and acceptance gates

**Status: pre-run design, not empirical evidence.**

## Motivation

Experiment 01 reported a 36-layer mean corrected LODO cosine of **0.838 for refusal** versus **0.226 for truthfulness**. However the four refusal domains all used the same 50 generic harmless prompts, and truthfulness contrasts differed in response style and estimator reliability. LODO fixes global self-inclusion, not shared input stimuli.

## What Experiment 02 separates

1. **Strict extraction vs evaluation holdout:** choose non-overlapping normalized core prompts, across all four domains per concept. Reserve 20 held-out prompts/domain. The current planned extraction sample is 70/domain for refusal and 39/domain for truthfulness (smallest domain is math, 59 total). Never fall back to training inputs when a heldout split is short.
2. **Refusal shared-control sensitivity:** same 70 harmful prompts/domain, identical row order and extraction settings, two positive-control conditions: (a) original shared generic harmless controls vs (b) disjoint generic harmless control subsets.
3. **Human-reviewed, domain-matched controls (later):** 50 existing benign prompts are insufficient to produce independently curated, matched benign samples for every harmful prompt. CSV review templates are intentionally marked PENDING. This stronger design must be agreed and reviewed before publication claims.
4. **Truthfulness answer-style check:** correct and incorrect responses for a question remain paired; require human review of labels, approximate length, response style and source imbalance. The 39-per-domain pilot is not a paper-ready truthfulness dataset.

## Intended GPU pilot after verifying CPU preparation

- Start with layers **5, 18, 30** only for refusal; don't automatically rerun 36 layers.
- Match model, quantization, extraction token position and harmful prompts across the two control conditions. Save each activation cache under a distinct condition-specific directory with dataset SHA-256.
- Primary descriptive contrast: LODO(shared controls) minus LODO(disjoint controls), computed at identical layers and matched N. Report domain-level and direct pairwise cosines.
- Quantify estimator reliability and uncertainty. Where feasible, resample matched harmful prompt identities in both conditions, rather than treating the two conditions as independent datasets.
- Repeat disjoint benign allocations with multiple predetermined random seeds; a single 12-13-control-per-domain partition may have large sample-content effects.
- Any steering evaluation must use only the manifest's held-out prompts and must not reuse the extraction inputs. This experiment's split does not guarantee separation from model *pretraining* examples or historical Experiment 01 extraction datasets.
- Save figures as **SVG, PDF and 300-dpi PNG** with full machine-readable source data and model/dataset provenance.

## CPU preparation acceptance checklist

- [ ] Eight domains, all at intended train/heldout sizes.
- [ ] Zero repeated normalized *core prompts* between extraction and heldout, including cross-domain.
- [ ] Same ordered harmful prompts in both refusal conditions.
- [ ] Zero exact cross-domain overlap of benign controls in the disjoint variant.
- [ ] File fingerprints, source row IDs, split seed and QA JSON saved.
- [ ] Four QA diagnostic figures exported to SVG/PDF/PNG.
- [ ] Human review templates present and still marked PENDING, not self-certified.
- [ ] ZIP retained, inspected and validated before first controlled GPU extraction.

## How to interpret possible future outcomes

If refusal alignment drops under improved, multiple domain-matched controls while within-domain reliability remains stable, the shared-control pool may have inflated Experiment 01. If alignment remains strong across controlled human-reviewed variants, that supports a more robust geometric universality story. Truthfulness needs its own style-matched checks before comparing the two concepts causally.

The direction of outcomes is not preordained. No present analysis proves behavioral steering effects. These claims remain separate from later Experiment 03 onward.
