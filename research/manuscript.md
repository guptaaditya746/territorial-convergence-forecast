# Forecast stability — working manuscript

## Abstract

A sequence of historical cutoffs simulates information availability. The four reused March origins provide limited evidence for choosing a new model. We propose a paired study of four-week-normalised targets against original V8 labels. The primary question is whether the change improves forecast skill on unseen groups.

## Methods

Freeze the scaling correction. Compare identical cutoffs using only released data and reserve years beyond model selection. The proposed search varies historical window in years over 5, 8, 12. We select the best mean development gain, resolving ties by the listed order. Each non-overlapping year block contributes equally to the exploratory estimate.

Use the original skill calculation at each origin and aggregate within year. Check signed bias in five-report months.

## Planned results

| Comparison | Independent groups | Reference | Candidate | Signed gain | Interval |
| --- | --- | --- | --- | --- | --- |
| forecast skill | pending | pending | pending | pending | pending |

Figure 1 will show the held-out paired gain with a zero reference line. Report the study-specific checks alongside the [replay report](REMOTE.md). Keep synthetic controls separate from measured evidence.

## Limitations

Seasonal windows share outcomes. Group overlapping targets and inspect each held-out year separately. The development search adds selection uncertainty. The group bootstrap conditions on the already selected setting. Report how many groups were available and whether confirmation used genuinely fresh data.

## Reference

[Rolling forecast origins](https://otexts.com/fpptr/tscv.html)
