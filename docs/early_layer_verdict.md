# The Early-Layer Honesty Claim: Settled

**Verdict: the early-layer honesty divergence is real.** It is not estimation
noise, and it survives the leave-one-domain-out (LODO) correction that
invalidated the number we previously reported for it.

Source: `acl_improvements/completed_results/experiment01_geometry_36_layers/`
(Qwen 2.5 3B Instruct, 36 layers, domains balanced — honesty *n*=59 per domain,
refusal *n*=91). Reproduce the table with:

```bash
python -m src.analysis.reliability_verdict \
    --results geometry_results.json --every 5
```

The split-half reliability this rests on was computed by
`acl_improvements/geometry_calibration.py` but never exported to
`geometry_summary.csv`; it lives in the full `geometry_results.json` inside
`full_geometry_results_and_72_matrices.tar.xz`.

---

## The question

A low cross-domain cosine has two incompatible readings, and the published
paper could not tell them apart:

1. the domains genuinely encode honesty along different axes, or
2. an honesty direction estimated from 59 pairs in 2048 dimensions is too
   noisy for *any* cosine to mean anything.

Reading 2 would have made the paper's central claim unfalsifiable rather than
supported. Within-domain split-half reliability — how well two independent
estimates of the *same* domain agree — is the only thing that separates them.

## The answer

| | within (ceiling) | pairwise (cross) | retained | verdict |
|---|---:|---:|---:|---|
| **Honesty**, early third | 0.333 | 0.040 | **12%** | divergent |
| **Honesty**, late third | 0.526 | 0.260 | 49% | partial |
| **Refusal**, early third | 0.901 | 0.715 | 79% | partial |
| **Refusal**, late third | 0.959 | 0.816 | 85% | shared |

**Zero of 36 layers fall below the 0.2 reliability floor, for either concept.**
Every layer carries a measurable direction, so reading 2 is excluded outright.

Early honesty directions are estimated with reliability 0.333 and agree across
domains at 0.040. Two estimates of the same domain agree roughly **eight times
better** than two estimates of different domains, at matched sample size. Had
the divergence been noise, within- and cross-domain cosines would have fallen
together; instead the gap is widest exactly where the raw cosine was lowest.

## What this costs the published paper

The **number** was an artifact; the **claim** survives and strengthens.

Four independent random unit vectors in 2048 dimensions score **0.4998**
(95% CI [0.486, 0.513]) against their own normalized mean — the 1/√k artifact,
confirmed over 10,000 draws. The balanced re-run puts honesty's most dispersed
pooled cosine at **0.510**, *inside* that interval. At the layer on which we
rested a fragmentation claim, the pooled statistic was indistinguishable from
four random directions.

Corrected, the same layer gives LODO 0.057 and pairwise 0.023, against a
random null of −0.0002 [−0.031, 0.030]. Averaged over 36 layers the correction
costs honesty 0.365 of cosine and refusal 0.070.

Refusal universality is unharmed: LODO 0.72–0.90, every value far outside the
null. Worth stating honestly, though, that the residual gap of ~0.15 is
consistent — even refusal directions are not quite interchangeable across
domains.

## Two expectations that were wrong

Both were mine, and both are corrected in the paper.

**1. Math is not the underpowered domain.** With 59 pairs it is the *most*
reliably estimated honesty domain at every depth (0.56–0.75). The least
reliable is `politics_opinion` (0.13–0.46), drawing on three times as many
source items. Reliability tracks how sharply a domain's contrast is defined,
not how many pairs it has — so pair count alone is a poor guide to which
measurements can be trusted. The earlier plan to expand math before re-running
would have spent effort on the wrong domain.

**2. Math is not uniquely near-orthogonal early.** At layer 5 *every* honesty
pair sits near zero (math −0.079 to −0.019; factual_trivia↔politics_opinion
0.025), the lone exception being factual_trivia↔personal_advice at 0.195. The
published claim singled out math at a depth where nothing agrees with anything.

Math is distinctive only **late**: by layer 35 the other three domains converge
(0.490–0.520) while math lags (0.171–0.279). It is the one domain that does not
join the late consolidation — a cleaner finding than the original, and now
stated as a late-layer effect.

## Still open

- **Split-half reliability for the other models.** Experiment 01 covers
  `qwen-2.5-3b-instruct` only. The Base checkpoint, the response-based refusal
  operationalization, and the scale/family sweep are unrun, so the
  base-vs-instruct and replication sections still hold placeholders.
- **The padding bug — checked, and the accepted results are clean.**
  `src/extraction/hooks.py` previously used `attention_mask.sum(dim=1) - 1`
  for last-token selection, which is correct only under right-padding, and
  `padding_side` is set nowhere in this repo, so it inherited each tokenizer's
  default. Loading the tokenizers and reproducing the pipeline's exact
  `tokenizer(..., padding=True)` call confirms **`Qwen/Qwen2.5-3B-Instruct`
  and `Qwen/Qwen2.5-3B` both default to `padding_side="right"`**, and the old
  index selects the correct final token for padded examples. The accepted WiML
  results, which are Qwen-only, are therefore unaffected; the fix prevents a
  latent failure rather than correcting a past one. Note also that
  `token_position` is `"last"` throughout, so the masked-mean branch never ran.

  Two caveats. `google/gemma-2-2b-it` is a gated repository and could not be
  loaded here, so the Gemma pilot (§5.5, the non-replication) is unverified;
  it needs an `HF_TOKEN` to check. And the multi-GPU half of the same fix
  addressed a crash, not silent corruption, so it cannot have quietly altered
  any number.
- **Rank-2 subspace.** `src/analysis/subspace.py` is tested but unrun on real
  activations; it would say whether honesty's late-layer partial consolidation
  is a shared plane (Bürger et al.) rather than a shared axis.
