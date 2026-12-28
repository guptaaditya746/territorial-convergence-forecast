# Results

Every result in `README.md` and `NOTES.md` comes from a file here.

| File | What it holds | Real or made up | Rebuild with |
|---|---|---|---|
| `kaggle/submissions.json` | Our ten submissions with their public scores | **real**, copied from our Kaggle submission list on 28 December 2026 | `python scripts/make_results.py --evidence FOLDER` |
| `kaggle/fold_skill.json` | Skill per notebook, model, year, target and lead time | **real**, from `experiment_log.csv` of ten of our Kaggle notebooks | same |
| `kaggle/subset_spread.json` | How much a difference changes between samples of 70% of the municipalities | **real**, from `subset_checks.csv` | same |
| `summary.json` | Averages, intervals and comparisons from the three files above | calculated from real scores | `python scripts/make_results.py` |
| `notebook_check.json` | Largest difference between the original notebooks and `src/` | made-up data | `python scripts/run_notebooks.py --out results/notebook_check.json` (5 min) |
| `label_bug.json` | The weekly step with and without its bug, in five made-up worlds | made-up data | `python scripts/make_results.py --label-bug` (2 min) |
| `demo/` | Output of the demo | made-up data | `python scripts/demo.py --out results/demo` |

**Only scores are stored.** No competition rows, no predictions, no trained models. The competition data (CC BY-SA 4.0) stays on Kaggle.

**Three local scores have no file.** For V1, V4 and V5 only the average in the owner's experiment log is left (`FROM_LOG` in
`scripts/make_results.py`), so they have no interval.

**The public scores are not final.** The competition ends on 31 March 2027. The public board uses about 30% of the municipalities, the
final ranking the other 70%.
