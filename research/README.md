# Forecast stability

**Does the corrected weekly model transfer across seasons?**

Proposed follow-up. Execution is pending. [Existing project](../README.md) · [Ideas and prior decisions](../docs/ideas-log.md) · [Learning notes](../NOTES.md)

## Reading and reproduction

A sequence of historical cutoffs simulates information availability. The four reused March origins provide limited evidence for choosing a new model. [Read the reference](https://otexts.com/fpptr/tscv.html)

Start with [the existing project entry point](../scripts/run_notebooks.py). Match its split, preprocessing, scorer and compute budget before changing one factor. Record the upstream revision, dataset version, reported value, reproduced value and difference. If the population or metric differs, report the two estimates separately.

## Comparison

| Choice | Proposed design |
| --- | --- |
| Reference | original V8 labels |
| Candidate | four-week-normalised targets |
| Outcome | forecast skill (higher is better) |
| Independent unit | non-overlapping year block |
| Development grid | historical window in years · 5, 8, 12 |

Freeze the scaling correction. Compare identical cutoffs using only released data and reserve years beyond model selection.

**Source fields.** origin, target month, municipality, report weeks, horizon, target and forecast. Keep raw data in its authorised environment. Export only paired aggregate scores. Check missingness, duplicate IDs, group sizes, outliers, failed runs and split overlap before fitting. Keep the same cases across settings.

## Interview questions

**How is the endpoint calculated?** Use the original skill calculation at each origin and aggregate within year. Check signed bias in five-report months.

**What could produce a misleading win?** Seasonal windows share outcomes. Group overlapping targets and inspect each held-out year separately.

**Why compare in pairs?** For matched scores A and B, Var(B − A) = Var(A) + Var(B) − 2 Cov(A,B). Shared difficulty can reduce the variance of the difference. Equal group weights answer a different question from pooling all cases.

## Next decision

Check the original study criteria first. Freeze the setting on development scores. Inspect the held-out effect, its interval and the failure cases before accepting a change. Treat this replay as exploratory wherever the project specifies a different scorer, weighting or multiple-testing rule.

[Remote workflow](REMOTE.md) · [Machine-readable grid](study.json) · [Paper draft](manuscript.md)
