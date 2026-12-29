# Ideas log (Territorial Convergence Forecast)

## To try

Start from [the V8 results and weekly scaling correction](../NOTES.md). Treat the four previously used March forecasts as development evidence. Use only inputs available at each forecast date.

### 1. How much did counting report weeks twice change the forecast?

Rebuild V8 with the original weekly labels and the corrected four-week target. Hold trees, input cutoffs and blending weights fixed. Add a monthly-only control. Compare four- and five-report months separately across municipalities, diseases and all three horizons.

**Decision.** Check forecast bias and skill together. Keep the correction for consistent units and claim a forecasting gain only if it transfers to unused dates. Save paired forecasts and a month-by-month error plot.

### 2. Can the selection procedure survive a change of season?

Build a rolling evaluation across several forecast months and years. At each origin choose among corrected V8, V10 and rank blends using earlier years only. Compare the selection rule with always using corrected V8. Leave a gap for overlapping targets and reporting delays.

**Decision.** Reserve complete years for evaluation. Require positive skill gain across seasons and a year-block interval above zero. If too few independent years remain, report the range and retain the fixed model.

### 3. Can related municipalities share evidence about rare disasters?

Fit a partially pooled event model with seasonal regional rates and lagged neighbour events. Compare with local trees and seasonal frequencies. Remove the neighbour component in a third fit. Use past-only features and reserve entire regions as a separate transfer test.

**Decision.** Require better mean disaster skill across future years and report flood, storm and landslide results separately. Check probability calibration and Brier score before interpreting the ranks as risks.

After each run, record the date, revision, split, compute used, paired scores, uncertainty and artifact link. Move the idea to the matching section below. Keep inconclusive results labelled as such.

## Tried: worked

| Idea | Result | Note |
| --- | --- | --- |
| V8 | Public skill 0.27058 | [Submission history](../NOTES.md) records the original weekly labels. |

## Tried: did not work (and why)

| Idea | Result | Why |
| --- | --- | --- |
| Full ranking model | Local 0.25692, public 0.25537, below V8 publicly | Four reused March origins gave an unstable model ranking. |
