# Interview notes: Territorial Convergence Forecast

Short notes for revision. The [README](README.md) shows the project. This file explains it.
Every result comes from a file in [results/](results/README.md). **Real** scores come from our Kaggle notebooks and submissions.
**Made-up** scores come from invented data and say nothing about Colombia.

**Contents:** [1 Project](#1-the-project-in-five-sentences) · [2 Pipeline](#2-the-pipeline-in-one-picture) ·
[3 Key ideas](#3-key-ideas) · [4 Results](#4-results-including-the-failures) · [5 Limits](#5-limits) ·
[6 Questions](#6-interview-questions) · [7 Interview kit](#7-interview-kit) · [8 Code to explain](#8-functions-to-explain-line-by-line)

## 1. The project in five sentences

1. For each of the 1,121 municipalities of Colombia, I forecast dengue cases, malaria cases and the risk of floods, landslides and storms, one to three months ahead.
2. I use 18 years of monthly history, turn it into features that only look back, and train gradient-boosted trees.
3. I validate by standing in March of four past years and training only on what was known then.
4. The model is clearly better than "as usual" for diseases (skill 0.51 and 0.43) and only a little better for disasters (0.06 to 0.07); the public Kaggle score is 0.271, and the competition is still open.
5. My main lesson: after the first big gain, my local improvements were so small that four years could not tell me which model is really better.

## 2. The pipeline in one picture

```mermaid
flowchart LR
    A["Monthly table<br/>month x municipality"] --> B["Snapshot<br/>features that<br/>only look back"]
    B --> C["Five sets of<br/>tree models"]
    C --> D["Mix, and pull<br/>towards simple<br/>rules"]
    D --> E["Weekly step<br/>for diseases"]
    D --> F["Ranking step<br/>for disasters"]
    E --> G["Check and<br/>write file"]
    F --> G
```

Code, in this order: `data.py`, `features.py`, `models.py`, `ensemble.py`, `submission.py`. The score is in `validation.py`.
The best public submission (V8) uses the weekly step but not the ranking step.

## 3. Key ideas

### 3a. The task: 15 small forecasts

```mermaid
flowchart LR
    A["31 March"] --> B["April<br/>lead 1, 30%"]
    A --> C["May<br/>lead 2, 35%"]
    A --> D["June<br/>lead 3, 35%"]
    B --> E["2 diseases: counts, 47%<br/>3 disasters: probabilities, 53%"]
    C --> E
    D --> E
```

- 5 targets × 3 lead times = 15 groups. Each gets its own skill, then a weighted average. The score is called **CASS**.
- **Lead time** is how many months ahead we look.

### 3b. Skill: how much better than "as usual"?

```mermaid
flowchart LR
    A["Error of the<br/>usual level<br/>= 1.0"] --> C["Skill<br/>1 - 0.6 / 1.0<br/>= 0.4"]
    B["Our error<br/>= 0.6"] --> C
```

- **Climatology** is the average of this municipality in this calendar month over the earlier years. It is the reference.
- 1 = perfect, 0 = no better than usual, below 0 = worse. (The numbers in the picture are an example.)
- **Diseases:** the error is measured on logs, and larger places count more (weight = square root of the population).
- **What is a disaster event?** At least one person was affected, in that place and month.
- **Disasters:** average precision. It asks: are the places with a flood at the top of our list? Only the order counts.

### 3c. Logs for counts, smoothing for rare events

![Log errors and smoothed rates](docs/figures/logs_and_smoothing.png)

- **Logs:** forecasting 10 instead of 5 is about as wrong as 1,000 instead of 500. Without logs only the big cities would matter.
- We also mix two forecasts on the log scale: halfway between 0 and 99 is 9, not 49.5.
- **Smoothing:** one flood in April should not decide the April forecast alone. We pool the target month with its two neighbours (about 55 months in 18 years) and add 6 pseudo-months at the place's own rate of the last five years.
- A place without any flood still gets 0. The averages of its department and of places with a similar climate help there.

### 3d. Features: a snapshot of each place

```mermaid
flowchart LR
    A["Own past<br/>last months, averages,<br/>same month last years"] --> F["One row per<br/>place, month<br/>and lead"]
    B["Department<br/>average"] --> F
    C["15 places with<br/>similar climate"] --> F
    D["Weather<br/>now, and usual weather<br/>of the target month"] --> F
```

- `snapshot(t, h, j)` describes every place at month t for the forecast of month t+h.
- We do not know the weather of April yet. So we use the **usual** April weather from earlier years.
- The climate neighbours come from 2007 to 2010 only, before the first training month.

### 3e. Rolling validation

![Rolling validation windows](docs/figures/rolling_windows.png)

- Each round copies the real situation: it is the end of March, and nothing later is known.
- The easy mistake: a training row from February with lead 3 has its answer in May. In March we do not know May. So the rule is **target month ≤ March**, not feature month ≤ March (`known_at`).
- One test changes everything after March and checks that the forecast stays the same (up to rounding, 0.000000001).

### 3f. What cheating looks like (made-up data)

![Honest and cheating scores on made-up data](results/demo/scores.png)

- Same model, but trained on all rows, the test answers included: 0.328 instead of 0.244.
- The honest estimate (0.244) was near the result on the hidden months (0.208). The cheating one was not.

### 3g. Gradient boosting

```mermaid
flowchart LR
    A["Start with<br/>the average"] --> B["Small tree 1<br/>learns the error"]
    B --> C["Small tree 2<br/>learns what is left"]
    C --> D["... about 65 to<br/>155 trees"]
    D --> E["Sum = forecast"]
```

- Good for tables: mixed kinds of features, missing values, little preparation.
- We keep the trees small and slow (10 to 15 leaves, at least 100 rows per leaf in LightGBM), because the signal is weak.
- One LightGBM model learns only the **change** from the recent level. That is easier than learning the level.

### 3h. Mixing models, and choosing the mix fairly

```mermaid
flowchart LR
    A["2021 scores"] --> B["choose the mix<br/>for 2022"]
    B --> C["2021 and 2022<br/>scores"]
    C --> D["choose the mix<br/>for 2023"]
    D --> E["go only half<br/>of the way"]
```

- Different models make different mistakes, so an average is usually safer.
- The mix for a year is chosen on **earlier** years only.
- Then we go only half of the way from the simple mix to the chosen one. This is called **shrinkage**. It protects against a lucky winner.

### 3i. The weekly step (V8)

```mermaid
flowchart LR
    A["Month with<br/>5 Wednesdays"] --> B["Assumption:<br/>5 weekly reports"]
    B --> C["Cases x 4/5<br/>= per four weeks"]
    C --> D["Learn"]
    D --> E["Forecast x 5/4<br/>= full month"]
```

- Disease cases are reported by week. A month with five report weeks may look like an outbreak when it is only longer.
- We also added outbreak features (is a wave starting here or near here?) and gave large places more weight.
- **The submitted notebook has a bug here,** see [Bugs we found](#bugs-we-found).

### 3j. The ranking step (V9 and V10)

```mermaid
flowchart LR
    A["LambdaRank<br/>learns the order<br/>of the places"] --> B["Best place gets the<br/>highest old probability,<br/>and so on"]
    B --> C["Mix: 80% old<br/>20% new order"]
```

- The disaster score looks only at the order, so we trained a model directly on the order.
- It won locally. With more ranking the local score went up and the public score went down.

### 3k. Small differences and luck

![Public differences against normal wobble](docs/figures/public_noise.png)

- The public board uses only about 336 municipalities. Another sample would give other differences.
- The grey bars are a rough estimate: how much the same comparison moves between random samples of places.
- Only the drop of the full ranking model is outside of its bar. V8, V10 and Selection cannot be separated.

## 4. Results, including the failures

### All submissions (real)

![Skill per target and local against public score](docs/figures/overview.png)

| Submission | Local | Public | Local source |
|---|--:|--:|---|
| V1 | 0.17182 | 0.16741 | experiment log |
| V4 | 0.24166 | 0.26127 | experiment log |
| V5 | 0.24301 | 0.26372 | experiment log |
| V6 | 0.25107 | 0.26673 | score file |
| V7 | 0.25132 | 0.26329 | score file |
| Selection | 0.25158 | 0.27042 | score file |
| V8 | 0.25379 | 0.27058 | score file |
| V10 | 0.25492 | 0.26945 | score file |
| Rank 60 | 0.25627 | 0.26263 | score file |
| Rank 100 | 0.25692 | 0.25537 | score file |

Public scores: Kaggle, read on 28 December 2026. V2 and V3 stopped with an error and were never submitted.

### What each step changed (real)

![Change of the local score per step](docs/figures/changes.png)

| Step | Change of the local score (95% over 4 years) | Years better |
|---|:-:|:-:|
| Selection against V6 | +0.0005 (−0.0007 to +0.0017) | 2 of 4 |
| V8 against Selection | +0.0022 (+0.0001 to +0.0044) | 4 of 4 |
| V10 against V8 | +0.0011 (+0.0007 to +0.0015) | 4 of 4 |
| Rank 100 against V10 | +0.0020 (−0.0030 to +0.0070) | 2 of 4 |
| Temporal network against Selection | −0.0018 (−0.0100 to +0.0063) | 2 of 4 |
| Graph network against Selection | −0.0034 (−0.0132 to +0.0065) | 2 of 4 |

- These intervals are **too optimistic**. We tried many ideas on the same four years and kept the winners.
- V10 won in all four years and still lost in public. Its gain is real only for those four years.
- In 2021 Selection equals V6, because there was no earlier year to learn from.

### Failures and mistakes

| What went wrong | What I learned |
|---|---|
| Full ranking model: best local score, worst public score since V1 | Four years are too few to choose by small differences |
| A 60% ranking share looked best on 2018 to 2020 too, and still lost in public | Older years help, but they are not the future |
| The two neural networks did not beat the trees | With weak signals, simple models are hard to beat. Their flood skill rose, but not the total |
| "47 of 48 wins" in our log | The 48 checks were overlapping samples of the same 4 years, so they are closer to 4 checks than to 48 |
| A "climate regime" trial gave exactly the same scores as its comparison | Both versions got the same new features. The trial compared a model with itself |
| V2 and V3 stopped because feature names changed from month to month | Check the table layout before a long run |

### Bugs we found

Found on 28 December 2026 by running the notebooks next to `src/` on made-up data. The notebooks stay unchanged, because they made the submissions.

```mermaid
flowchart LR
    A["Labels stored<br/>as numpy views"] --> B["Y set back to<br/>raw counts"]
    B --> C["Labels change too:<br/>full month"]
    C --> D["Forecast still<br/>x 5/4"]
    D --> E["5-week months:<br/>too high"]
```

| Bug | Where | Effect | Now |
|---|---|---|---|
| The weekly step trained on raw counts, not on counts per four weeks, and then scaled the forecast by weeks/4 again | `weekly_disease_v1.py`, so also V8, V10 and both Rank submissions | Its part of the forecast is up to 25% too high in months with 5 report weeks. The better the model learned the length of a month, the closer to 25%. April 2025 has 5 | Fixed in `models.weekly_disease`; `notebook_labels=True` repeats the old way |
| December 2024 has no health reports. Two features counted it as a month without cases | `snapshot` in all notebooks with features | Only the final 2025 forecast. On made-up data one place changed by up to 10 cases; the effect on the real score is not measured | Fixed in `features.snapshot` |
| The score divides by zero if climatology is already perfect | `score` in all notebooks | Not on the real data; it stopped a run on 60 made-up places | Such a group is skipped |
| The network starts from a March-like level that counts a missing month as zero | `temporal_network_v2.py` | Only training rows of the final 2025 model, never submitted | Not fixed, noted here |
| With pandas 3 the weekly notebook stops, because arrays are read-only | `weekly_disease_v1.py` | Not on Kaggle's version | `.[notebooks]` asks for pandas 2 |

**Does the first fix help?** We do not know for the real data; that needs a new run on Kaggle. In five made-up worlds the disease skill changed by
+0.003 (−0.002 to +0.008), so not clearly.

## 5. Limits

- **The final result is open.** The private 70% decide after 31 March 2027.
- **Only four validation years,** and always the same season. The level of the score differs a lot between years (0.22 to 0.30 for V8).
- **We tuned on these four years,** so the local score is a bit too good.
- **Weak skill for disasters.** 0.06 is better than usual, but not enough to act on.
- **Probabilities are not checked.** The score only needs the order.
- **`src/` has not been run on the real files.** It was compared with the notebooks on made-up data.
- **Patterns, not causes.**
- **Population figures** come from a later projection (July 2025). The organisers allow this; we use them only as weights.

## 6. Interview questions

Answer out loud in under 90 seconds, then open the model answer. Do not learn them by heart: the next question is usually "why?".

**1. What is the project and what came out?**
<details><summary>Model answer</summary>

I forecast two diseases and three kinds of disasters for every municipality of Colombia, one to three months ahead. Compared with the usual level of the month, my skill is about 0.51 for dengue and 0.43 for malaria, but only 0.06 to 0.07 for disasters. The public Kaggle score is 0.271, where simple rules give 0.167. The competition is still open, so this is not a final result.

</details>

**2. What does a skill of 0.51 mean?**
<details><summary>Model answer</summary>

My error is about half of the error I would make by always forecasting the usual level of that month. Zero means no better than usual, one means perfect. It does not mean that 51 percent of the forecasts are right.

</details>

**3. Why not a normal random cross-validation?**
<details><summary>Model answer</summary>

Neighbouring months are similar. With a random split the model sees May 2023 in training and is tested on April 2023. That is impossible in real life. On my made-up data, training on all rows, including the test answers, lifted the score from 0.244 to 0.328. So I stand in March of each year and use only the past.

</details>

**4. What is the most subtle way to leak the future here?**
<details><summary>Model answer</summary>

The training label. A row made in February with a lead of three months has its answer in May. If I filter by the feature month, May slips into training in March. I filter by the target month. I also have a test that replaces everything after March and checks that the forecast stays the same.

</details>

**5. Why logs for the case counts?**
<details><summary>Model answer</summary>

Counts go from zero to thousands. Without logs a few big cities would decide everything. On the log scale a forecast that is twice too high costs about the same everywhere. The competition also measures the error on logs, so I train on what is scored.

</details>

**6. Why average precision for disasters, and not accuracy?**
<details><summary>Model answer</summary>

Only 1 to 11 percent of the places have an event in a month. Saying "no" everywhere gives a high accuracy and no help. Average precision asks if the places with an event are at the top of my list. It looks only at the order, so it does not check if the probabilities are right.

</details>

**7. Why gradient-boosted trees and not a neural network?**
<details><summary>Model answer</summary>

It is a table with many kinds of features, gaps and a weak signal. Trees are strong there and fast on a CPU. I also tried two small networks. Mixed in at 35 percent, the temporal one changed the local score by minus 0.002, with an interval from minus 0.010 to plus 0.006. So I had no reason to use the more complex model.

</details>

**8. Why are diseases easier than disasters?**
<details><summary>Model answer</summary>

Outbreaks last for months, so the last months tell a lot about the next ones. A flood is a short event that depends on the weather of that month, which I do not know in advance. The organisers also say that the link with rain is mostly in the same month.

</details>

**9. Your best local model was bad in public. What happened?**
<details><summary>Model answer</summary>

I replaced the order of the disaster forecasts completely by a ranking model. It was better in only two of four years, and the interval included zero. In public it lost 0.014. I think I picked a lucky winner after many tries. The disaster groups have few events, so they move a lot. The lesson is to trust small gains less and to go only part of the way.

</details>

**10. V8 beats Selection by 0.0002 in public. Is it better?**
<details><summary>Model answer</summary>

I cannot say from that. I estimated how much this difference moves between random samples of municipalities, and it is about 0.002. So 0.0002 is nothing. Locally V8 was better in all four years, but I chose it on those years.

</details>

**11. How did you get the intervals?**
<details><summary>Model answer</summary>

I have one score per year, so four values. I take the average and use the Student t distribution with three degrees of freedom. Municipalities in the same year are not independent, because an epidemic year hits many of them. So the year is my unit. The interval is wide, and that is honest.

</details>

**12. In your log you wrote "47 of 48 wins". Why do you not use it?**
<details><summary>Model answer</summary>

These were 12 samples in each of 4 years, and each sample had 70 percent of the same municipalities. They overlap heavily. If a model is better in one year, it wins almost all 12 samples of that year. So it looks like 48 proofs but is closer to four.

</details>

**13. How did you choose the mix of models without cheating?**
<details><summary>Model answer</summary>

For each year I choose the mix that was best in the earlier years. For the first year I have no history, so I keep the simple mix. Then I go only half of the way to the chosen one. But the list of candidates itself was made while looking at these years, so a little bias remains.

</details>

**14. Tell me about a bug you found.**
<details><summary>Model answer</summary>

I moved the notebook code into modules and compared both on made-up data. Everything matched except the weekly step. The notebook changed an array, stored slices of it as labels, and then set the array back. Numpy slices are views, not copies, so the labels changed back too. The model learned full months, and I still multiplied by weeks over four. With this explanation the numbers matched. I fixed it, but I have not measured the effect on the real data yet.

</details>

**15. How do you treat missing data?**
<details><summary>Model answer</summary>

December 2024 has no health reports at all. That is a gap, not zero cases. Averages skip it, and LightGBM can handle the gaps that are left. I found two features that counted the gap as a month without cases, and fixed them.

</details>

**16. How is this tested without the competition data?**
<details><summary>Model answer</summary>

I wrote a generator that makes files with the same names and columns, with invented places. The tests check that my features equal the notebook features, that the future cannot change the forecast, and that the score gives zero for the usual level and one for the truth. CI runs the whole pipeline on Python 3.10 and 3.12. I say openly that the modules have not run on the real files yet.

</details>

**17. What would you do next?**
<details><summary>Model answer</summary>

First rerun the weekly step with the fix. Then validate on more years and on other seasons, because four Marches are too few. For disasters I would test fewer ideas, decided before looking at the scores. And I would choose the two final submissions by what I trust, not by the public board.

</details>

**18. Would you use this for real warnings?**
<details><summary>Model answer</summary>

For dengue maybe as one signal next to experts. For disasters not yet, the skill is too small. I would also need to check the probabilities, and ask what a false alarm and a missed event cost. And the model shows patterns, not causes.

</details>

**19. What does a false alarm cost, and does your score know that?**
<details><summary>Model answer</summary>

No, average precision only looks at the order of the places. It does not know that a missed flood may cost much more than a false alarm. For real use I would ask the emergency service how many places they can prepare each month, take that many from the top of my list, and report how many real events are in it. I would also check that the predicted probabilities are right, not only their order.

</details>

## 7. Interview kit

```mermaid
flowchart LR
    A["Question<br/>what comes in<br/>1 to 3 months?"] --> B["Method<br/>look back only,<br/>boosted trees"]
    B --> C["Result<br/>good for diseases,<br/>weak for disasters"]
    C --> D["Insight<br/>small local gains<br/>did not hold"]
    D --> E["Next<br/>fix, more years,<br/>fewer tries"]
```

**60-second pitch** (practise it, then use your own words)

> I built a forecasting system for a Kaggle competition. For each of the 1,121 municipalities of Colombia it forecasts dengue and malaria cases and the risk of floods, landslides and
> storms, one to three months ahead. The most important part was validation: I stand in March of four past years and train only on what was known then. I use features that only look
> back, and an ensemble of boosted trees. For diseases it is clearly better than the usual level of the month, with a skill of 0.51 for dengue. For disasters it is only a little better. My
> public score is 0.271, where simple rules give 0.167; the competition is still open. The best lesson was a failure: the model with my highest local score dropped in public, because I had
> chosen between tiny differences on only four years. Later I turned the notebooks into tested modules, and that showed me a real bug in how I prepared the labels.

**CV bullet points** (use only what you can explain; update them after the final result)

- Built a 1-to-3-month forecasting pipeline for 5 health and disaster targets in 1,121 municipalities (LightGBM, CatBoost, 18 years of monthly data); public Kaggle score 0.271 against 0.167 for simple rules (competition open until March 2027).
- Designed a rolling-origin validation without future leakage and an ensemble that is chosen on earlier years only; skill of 0.51 for dengue and 0.43 for malaria against climatology.
- Compared local and public scores of 10 submissions and showed that gains below about 0.002 could not be separated from noise.
- Turned Kaggle notebooks into a tested Python package with CI and a one-command demo on synthetic data; found and fixed a label bug caused by numpy views.

**Be ready for these follow-ups**
- *"Can I see the code?"* Not before the competition ends: private sharing is against the rules. Show this explanation, or the demo idea on made-up data, and offer the code after 31 March 2027.
- *"What was your part?"* Say openly that you worked with an AI assistant (the rules allow it for coding). Then explain one decision and its reason.
- *"Are you in the top 10?"* Say the place and the date, and that it is the public board. Do not call it a final rank.

## 8. Functions to explain line by line

| Function | File | Say this |
|---|---|---|
| `known_at` | `src/territorial_forecast/validation.py` | A row may be used only if its target month is over |
| `score`, `cass` | `src/territorial_forecast/validation.py` | One skill per target, then a weighted average |
| `interval` | `src/territorial_forecast/validation.py` | Four years, Student t, so it is wide |
| `snapshot` | `src/territorial_forecast/features.py` | Every slice ends at t; five blocks of features |
| `climate_peers` | `src/territorial_forecast/data.py` | Standardise early climate, measure distances, take the 15 nearest |
| `rolling_forecasts` | `src/territorial_forecast/models.py` | For each target and March: filter rows, train, forecast three leads |
| `weekly_disease` | `src/territorial_forecast/models.py` | Per four weeks in, full month out, and why the copy matters |
| `hazard_ranking` | `src/territorial_forecast/models.py` | Learn the order, keep the old probabilities |
| `blend`, `regularize`, `select_ensemble` | `src/territorial_forecast/ensemble.py` | Mix on logs, pull to simple rules, choose on earlier years |
