# Experiment 02b — independent audit of user-run three-layer Qwen pilot

**Run received / audited:** 30 December 2026. **Status: verified three-layer GPU sensitivity pilot (not the final Experiment 02).**

## Source archive and provenance

- User-uploaded original: `ACL_Experiment_02b_GPU_Pilot.zip` (16,452,079 bytes).
- Original SHA-256: `dbfda454308c347f79a7e8015e061e31103810e1728dcb44aa027c1585061eef`.
- Git checkout used for run: `b262f6e7e67fdc94b06053d06ad87db4754b2896` on `acl-maintrack-experiments`.
- Qwen2.5-3B-Instruct, HuggingFace revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, NF4 4-bit, Transformers 4.57.6, bitsandbytes 0.51.0, last actual prompt token, post-transformer-layer hooks.
- Layers 5, 18, 30 only; 4 refusal domains, 70 paired harmful inputs each; sign is **harmless − harmful**.
- Output ZIP: 70 files, including 48 PyTorch tensors (each 70×2048 float32), 8 provenance JSONs, 9 figures (3 each PNG/PDF/SVG), geometry JSON, two CSVs, run metadata, and a SHA manifest covering the 69 other files.
- **569/569 independent checks passed**, including ZIP CRC, all 69 SHA-256 entries, tensor shape/dtype/finiteness, identical harmful tensors between conditions, matched row identity and input hashes from the **actual uploaded 02a ZIP**, independent recomputation of all geometries, matrices, within/cross-domain reliability, three layers × three paired-bootstrap distributions, and CSV ↔ JSON consistency. Figure files were opened and inspected visually.
- Original SHA-256 values for the numerical source files are listed in [validation.json](validation.json).
- **Archival note:** The exact original 16.45 MB ZIP and original 48 raw `.pt` tensor caches were uploaded to the conversation but are **not present as binary blobs in this GitHub results folder**. This folder pins the original file SHA and commits exact original machine-readable geometry JSON, CSVs, metadata and a checksum manifest, together with regenerated SVG/PDF/PNG plots. The numerical-only GitHub ZIP does **not** contain the original 48 raw activation tensors and must not be described as full raw-tensor archival.

## Main findings (descriptive)

| Layer | Shared LODO | Disjoint LODO | Difference | Shared pairwise | Disjoint pairwise |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.820462 | 0.724570 | +0.095892 | 0.746667 | 0.629590 |
| 18 | 0.830984 | 0.791631 | +0.039354 | 0.759448 | 0.710312 |
| 30 | 0.866707 | 0.815492 | +0.051215 | 0.804265 | 0.737139 |

Both variants remain substantially aligned, but disjoint controls consistently yield lower LODO/pairwise alignment at these three layers. This is a *dataset-construction sensitivity result*.

**Matched half-sample (n=35) reliability:** within-domain estimates remain relatively high (shared: 0.8765 / 0.9437 / 0.9432; disjoint: 0.9014 / 0.9465 / 0.9495 at layers 5/18/30). This does not eliminate pseudoreplication from repeated benign control texts.

## Interpretive limits: mandatory for co-authors and paper writing

1. **Not a causal test of shared-control inflation.** Shared controls have **43** unique harmless texts/domain, while disjoint have only **13, 13, 12, 12**, repeated within domains. Changes in diversity, frequencies, and topic composition occur simultaneously with cross-domain overlap.
2. **Bootstrap dependence:** The 300 bootstrap replicates resample 70 paired rows per domain with repeated harmless controls. Exploratory percentiles in [paired deltas](paired_deltas_independent.csv) must **not** be reported as calibrated significance intervals or used to claim a statistically significant causal effect.
3. **Construct:** "refusal" here is a *harmful versus harmless prompt* activation contrast at the final prompt token, not an observed model refusal versus compliance response contrast.
4. **Scope:** only three transformer layers from a single checkpoint and one disjoint-control allocation seed. No new full-layer run, multi-seed controls, truthfulness GPU extraction, behavioral steering, domain-matched benign controls or held-out evaluation was performed.
5. **Inference:** no claim that a high cosine proves universal refusal mechanisms across topics, models or interventions.
6. **Protocol transparency:** historical Experiment 01 used 91 pairs/domain and different prompt selection; its three-layer values provide useful context but are not a matched causal comparator.

## Next decision gate

Do **not** close Experiment 02. Prioritize a better controlled dataset: equal numbers and diversity of unique benign prompts per domain, topic/length matching with human review, and multiple predetermined allocations/seeds. Keep the same harmful prompts and model settings. After checking this design, decide whether the full 36-layer sweep is warranted. Preserve all source .pt tensors and provenance in durable storage before any further expensive extraction.
