<h1 align="center">Territorial Convergence Forecast</h1>

<p align="center"><i>Can we see dengue, malaria, floods, landslides and storms coming one to three months ahead, for every municipality of Colombia?</i></p>

<p align="center"><img alt="Kaggle: Ahead of Impact" src="https://img.shields.io/badge/Kaggle-Ahead%20of%20Impact-20beff"> <img alt="status: competition open" src="https://img.shields.io/badge/status-competition%20open-f2a900"> <a href="https://github.com/guptaaditya746/territorial-convergence-forecast/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/guptaaditya746/territorial-convergence-forecast/actions/workflows/ci.yml/badge.svg"></a> <img alt="python: 3.10+" src="https://img.shields.io/badge/python-3.10+-3776ab"></p>

<p align="center"><img src="docs/figures/overview.png" alt="Skill for each of the five targets, and local score against public score for each submission" width="100%"></p>

**TL;DR.** For diseases yes, for disasters only a little. Against the usual level of the month, our best submission has a skill of 0.51
for dengue and 0.43 for malaria, but only 0.06 to 0.07 for floods, landslides and storms. It scores **0.271 on the public Kaggle board**
(0 = usual level, 1 = perfect; simple rules reach 0.167). A disaster counts when at least one person was affected. The version with our best local score did much worse in public. Four past
years are too few to choose between models that are almost equal.

> **Keep this repo private until the competition ends on 31 March 2027, 23:59 UTC.** See [Status and sharing rules](#status-and-sharing-rules).

**Preparing for an interview?** Read [NOTES.md](NOTES.md): every idea with a picture, results, failures, questions with answers.

## Results

**Local score:** stand in March of 2021, 2022, 2023 and 2024, train on the past only, score April to June, take the average.
**Public score:** Kaggle, about 30% of the municipalities, April to June 2025, read on 28 December 2026. Not final.

| Submission | What it adds | Local score (95% over 4 years) | Public score |
| :-- | :-- | :-: | --: |
| V1 | repeat the March cases; usual level for disasters | 0.172 † | 0.16741 |
| V4 | LightGBM, 20% simple rules | 0.242 † | 0.26127 |
| V5 | two LightGBM models | 0.243 † | 0.26372 |
| V6 | neighbours with a similar climate | 0.251 (0.191 to 0.311) | 0.26673 |
| V7 | one model per lead time | 0.251 (0.192 to 0.311) | 0.26329 |
| Selection | mix chosen on earlier years | 0.252 (0.192 to 0.312) | 0.27042 |
| **V8** | weekly disease step | 0.254 (0.196 to 0.312) | **0.27058** |
| V10 | V8 and 20% ranking model for disasters | 0.255 (0.197 to 0.313) | 0.26945 |
| Rank 60 | V8 and 60% ranking model | 0.256 (0.197 to 0.315) | 0.26263 |
| Rank 100 | V8 and 100% ranking model | **0.257** (0.198 to 0.316) | 0.25537 |

<sub>† Average from the experiment log; no score file was kept, so there is no interval. The intervals are wide because years differ a lot.</sub>

- **The big step was machine learning at all** (V1 to V4: +0.094 in public). Everything after V6 moved the public score by less than 0.016.
- **More local score did not mean more public score.** From V8 on, the local score went up and the public score went down.
- **V8 is not proven better than Selection.** The public difference is 0.0002; differences of about 0.002 are normal wobble
  ([chart](docs/figures/public_noise.png)).
- **Diseases carry the score:** 86% of the local score of V8 comes from dengue and malaria.
- **Two neural networks did not help** ([chart](docs/figures/changes.png)).

Saved scores and how to rebuild them: [results/](results/README.md).

## See it on one example

A **made-up** municipality with 232,905 people. It is the end of March 2025. How many dengue cases will come in April, May and June?

```mermaid
flowchart LR
    A["Past only<br/>until March"] --> B["Features<br/>last months, season,<br/>neighbours, weather"]
    B --> C["Two LightGBM<br/>models"]
    C --> D["Pull a little<br/>towards the<br/>March value"]
    D --> E["Forecast"]
    E --> F["Compare with the<br/>usual level"]
```

![Dengue forecast for one made-up municipality, and the flood ranking of all](results/demo/example.png)

| | April | May | June |
| :-- | --: | --: | --: |
| Usual level of the month (climatology) | 96 | 129 | 131 |
| **Our forecast** | **14** | **13** | **14** |
| What then happened | 11 | 8 | 6 |

1. **Input.** March had 11 cases, the last three months about 14. A big wave in 2023 is over.
2. **Usual level.** It is high because epidemic years pull the average up. That is why it is easy to beat after a wave.
3. **Forecast.** The model stays close to the recent months and gets near the truth. But just repeating March (11) was even closer here.
   Look at all places and years, not at one.
4. **Floods.** Here we give a probability. Our municipality is on place 124 of 150, and no flood came. The first and third place were hit, but
   most of the 14 floods hit places in the middle of the list. Disasters are hard.

**What the score can tell:** how much better we are than "as usual".
**What it cannot tell:** why cases rise, or whether a flood risk of 10% really means 10%. For disasters only the order counts.

## Try it in one minute

No Kaggle account, no GPU. About 45 seconds after the install, on 4 CPU threads.

```bash
pip install -e .
python scripts/demo.py          # made-up data, features, models, rolling validation, final forecast
python scripts/demo.py --full   # adds the weekly step and the ranking step of V10
```

![Rolling validation on made-up data, and skill per target](results/demo/scores.png)

| Made-up data, 150 invented places | Score 2021 to 2024 (95%, 4 years) | Hidden months of 2025 |
| :-- | :-: | --: |
| Repeat March | 0.051 (−0.031 to +0.133) | 0.043 |
| Simple rules (V1) | 0.127 (+0.053 to +0.200) | 0.128 |
| **Our model (V6)** | **0.244** (+0.185 to +0.304) | **0.208** |
| Cheating: trained on all rows, test answers included | 0.328 (+0.264 to +0.392) | not possible |

- **This says nothing about Colombia.** It shows that the pipeline works, and that the honest estimate is close to the hidden result.
- **Your numbers may differ a little** with other library versions: Python 3.10 gave 0.242 for our model instead of 0.244.
- **The last row is wrong on purpose.** The model has seen the answers it is tested on, so the score looks 0.08 better. Nobody can repeat that in real life.

## What runs where

| | Without competition data | With your own copy of the data |
| :-- | :-- | :-- |
| `scripts/demo.py`, tests, CI | yes, made-up data | not needed |
| `scripts/demo.py --data FOLDER` | tested on made-up files | should write a submission file; **not yet tried on the real files** |
| `notebooks/*.py` | `scripts/run_notebooks.py` runs all six on made-up data | ran on Kaggle; the scores above come from there |

The files in `notebooks/` are exact copies of the code that ran on Kaggle. `src/` gives the same forecasts as the notebooks for 2021 to 2024
([check](results/notebook_check.json)), with two bugs fixed: see [NOTES.md](NOTES.md#bugs-we-found). So a new file from `src/` will **not** be
exactly the one that scored 0.27058.

**To repeat the 0.27058 submission on Kaggle:** run [rolling forecasts](https://www.kaggle.com/code/adi4r86/territorial-cass-rolling-forecasts)
version 7 with the competition data and no internet, attach its output to
[weekly disease trials](https://www.kaggle.com/code/adi4r86/territorial-weekly-disease-trials) version 1, and take `weighted.csv`
(submission 60468015). The notebooks are private.

## Quick start

```bash
pip install -e ".[dev]"
ruff check . && pytest -q
python scripts/make_results.py              # tables and charts from the saved scores
pip install -e ".[notebooks]"               # torch, pandas 2
python scripts/run_notebooks.py             # the six original notebooks on made-up data, about 5 minutes
```

## Layout

```
NOTES.md                    interview notes: ideas, results, limits, questions
src/territorial_forecast/   data, features, models, ensemble, validation, submission, made-up data
scripts/                    demo, results and charts, notebook runner
notebooks/                  the original Kaggle code, unchanged
results/                    saved scores behind this page
tests/                      also check that the tables above match results/
docs/figures/               charts
```

## Status and sharing rules

**The competition is open until 31 March 2027, 23:59 UTC.** On 28 December 2026 we were on place 11 of 84 on the public board. That is not a
final result: the final ranking uses the other 70% of the municipalities.

- **Private sharing of code outside the team is not allowed** during the competition. That includes inviting an interviewer to this repo.
- **Public sharing is allowed only if the code is also shared on Kaggle** with the competition, under an open licence. The simple way is to wait.
- **A final top-10 place must publish its notebooks** on Kaggle, with an open licence and a short text, until 14 April 2027.
- **The data** is CC BY-SA 4.0 and is not in this repo. Other data sources, and looking up what happened in April to June 2025, are forbidden.

This is our short reading of the [rules](https://www.kaggle.com/competitions/territorial-convergence-ahead-of-impact/rules) on 28 December 2026.
Read them again before you share anything.

> These are forecasts from patterns, not causes. Rain in the model does not show that rain causes dengue.

**Sources.** [Territorial Convergence: Ahead of Impact](https://www.kaggle.com/competitions/territorial-convergence-ahead-of-impact), with data from NASA POWER,
INS – SIVIGILA, UNGRD and DANE.
