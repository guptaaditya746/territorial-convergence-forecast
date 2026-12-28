"""The whole project in one command: data, features, models, rolling validation, final forecast. MADE-UP data, CPU only.

Usage:
  python scripts/demo.py                 # V6: two LightGBM models plus simple forecasts, about 45 seconds
  python scripts/demo.py --full          # adds the weekly disease step and the disaster ranking step (V10), about a minute
  python scripts/demo.py --data FOLDER   # your own copy of the competition files: writes a submission file, sends nothing

The first two forms write files in the format of the competition, read them back, and stand in March of 2021, 2022, 2023
and 2024. Each time they train on the past only and score April, May and June. Then they forecast April to June 2025.
Because we made the data up, we can open the hidden months and see how good the last forecast was.
"""
import argparse
import json
import pathlib
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from territorial_forecast import data, ensemble, models, submission, synthetic, validation  # noqa: E402

PAST, FINAL = [2021, 2022, 2023, 2024], 2025
SEED = 0  # the first seed we tried


def cheat(T, H, labels, t):
    """WRONG on purpose: train on every row with a known outcome, also those after month t."""
    return np.isfinite(labels)


def forecast(panel, years, full=False, tables=None, log=None):
    """The honest pipeline: train for every March in `years` on the past of that March."""
    parts = models.rolling_forecasts(panel, years, ("pred", "alt"), tables=tables, log=log)
    final = ensemble.simple_ensemble(panel, parts, years)
    if full:
        final = ensemble.join(models.weekly_disease(panel, final, years), models.hazard_ranking(panel, final, years))
    return final


def summary(rows):
    per_year = validation.yearly(rows)
    skill = {i: float(np.mean([r["skill"] for r in rows if r["target"] == i])) for i in data.IDS}
    return {"per_year": per_year, **validation.interval(list(per_year.values())), "skill": skill}


def example(panel, final, hidden):
    """Follow one municipality: the one with the most people. This rule was fixed before we saw any result."""
    i, t = int(np.argmax(panel.population[-1])), data.march(FINAL)
    x = models.snapshot(panel, t, 1, 0).iloc[i]
    clim = {h: validation.climatology(panel, t, h) for h in data.LEADS}
    risk = final[FINAL, 1][:, 2]
    return {"code": int(panel.codes[i]), "people": int(panel.population[-1][i]),
            "history": [None if np.isnan(v) else int(v) for v in panel.Y[-39:, i, 0]],
            "features": {k: float(np.expm1(x[k])) for k in ("lag0", "avg3", "avg12", "season", "peer_lag0")},
            "forecast": [float(final[FINAL, h][i, 0]) for h in data.LEADS],
            "climatology": [float(clim[h][i, 0]) for h in data.LEADS],
            "march_value": float(panel.Y[t][i, 0]), "truth": [int(hidden[h][i, 0]) for h in data.LEADS],
            "flood_risk": float(risk[i]), "flood_place": int((risk > risk[i]).sum()) + 1,
            "flood_truth": int(hidden[1][i, 2]), "flood_risks": [float(r) for r in risk],
            "floods": [int(v) for v in hidden[1][:, 2]]}


def run(seed=SEED, n=150, full=False, past=PAST, log=print):
    started, tables = time.time(), {}
    with tempfile.TemporaryDirectory() as folder:
        hidden = synthetic.write_competition_files(folder, seed, n)
        panel = data.load_panel(folder)
        sample = pd.read_csv(pathlib.Path(folder) / "sample_submission.csv")
    log(f"Made-up data: {panel.n} municipalities, {panel.months} months. Training for March of {past[0]} to {FINAL} ...")
    years = [*past, FINAL]
    final = forecast(panel, years, full, tables, log)
    file = submission.make_submission(panel, final, FINAL, sample)
    simple = ensemble.baseline(panel, years)
    march_value = {k: panel.Y[data.march(k[0])] for k in simple}
    leaky = ensemble.simple_ensemble(panel, models.rolling_forecasts(panel, past, ("pred", "alt"), known=cheat, tables=tables), past)

    def hidden_score(forecasts):
        t = data.march(FINAL)
        return validation.cass([r for h in data.LEADS for r in validation.score(
            panel, FINAL, h, forecasts[FINAL, h], validation.climatology(panel, t, h), hidden[h])])

    result = {"warning": "made-up data; says nothing about Colombia", "seed": seed, "municipalities": panel.n, "full": full,
              "scores": {name: summary(validation.backtest(panel, f, past)) for name, f in (
                  ("march_value", march_value), ("baseline", simple), ("model", final), ("cheating", leaky))},
              "hidden_2025": {"march_value": hidden_score(march_value), "baseline": hidden_score(simple), "model": hidden_score(final)},
              "submission_rows": len(file), "example": example(panel, final, hidden)}
    return {**result, "seconds": round(time.time() - started, 1)}, file


def draw_example(r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from figure_style import BLUE, GREEN, GREY, ORANGE, finish

    e = r["example"]
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.6), width_ratios=[1.25, 1])
    x = np.arange(-38, 1)
    left.plot(x, [np.nan if v is None else v for v in e["history"]], color=GREY, lw=1.8, label="cases so far")
    for key, colour, marker, name in (("climatology", ORANGE, "s", "usual level (climatology)"), ("forecast", BLUE, "o", "our forecast"),
                                      ("truth", GREEN, "D", "what then happened")):
        left.plot([1, 2, 3], e[key], color=colour, marker=marker, ms=6, lw=1.8, label=name)
    left.axvline(.5, color="#333333", lw=1, ls=":")
    left.set_xticks([-36, -24, -12, 0], ["Mar 22", "Mar 23", "Mar 24", "Mar 25"])
    left.set(title=f"Dengue in municipality {e['code']}", ylabel="cases per month", ylim=(0, None))
    left.legend(frameon=False, fontsize=9)
    order = np.argsort(e["flood_risks"])[::-1]
    risks, floods = np.array(e["flood_risks"])[order], np.array(e["floods"])[order]
    right.bar(np.arange(len(risks)) + 1, risks, width=1, color=[BLUE if f else "#cfd6de" for f in floods])
    right.bar([0], [0], color=BLUE, label="flood happened in April 2025")
    right.bar([0], [0], color="#cfd6de", label="no flood")
    right.annotate(f"our municipality,\nplace {e['flood_place']}", (e["flood_place"], e["flood_risk"]), xytext=(50, 40),
                   textcoords="offset points", arrowprops={"arrowstyle": "->"}, fontsize=9)
    right.set(title="Flood risk for April: only the order counts", xlabel="municipalities, highest forecast first", ylabel="forecast probability")
    right.legend(frameon=False, fontsize=9)
    finish(figure, path, "MADE-UP data. The municipality with the most people was chosen before looking at any result.")
    plt.close(figure)


def draw_scores(r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from figure_style import BLUE, GREY, ORANGE, YELLOW, finish

    figure, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.6), width_ratios=[1.5, 1])
    years = list(r["scores"]["model"]["per_year"])
    series = (("march_value", GREY, "repeat March"), ("baseline", YELLOW, "simple rules (V1)"), ("model", BLUE, "our model"),
              ("cheating", ORANGE, "cheating: test answers in training"))
    for i, (key, colour, name) in enumerate(series):
        s = r["scores"][key]
        left.bar(np.arange(len(years)) + (i-1.5)*.2, list(s["per_year"].values()), width=.19, color=colour, label=name,
                 hatch="//" if key == "cheating" else None, edgecolor="white")
        if key in r["hidden_2025"]:
            left.bar(len(years) + .3 + (i-1.5)*.2, r["hidden_2025"][key], width=.19, color=colour)
    left.axvline(len(years) - .35, color="#333333", lw=1, ls=":")
    left.set_xticks([*range(len(years)), len(years) + .3], [*map(str, years), "2025\n(hidden test)"])
    left.set(title="Rolling validation, then the hidden months", ylabel="score (0 = usual level, 1 = perfect)")
    left.set_ylim(None, left.get_ylim()[1]*1.3)
    left.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
    for key, colour, shift, name in (("baseline", YELLOW, -.2, "simple rules (V1)"), ("model", BLUE, .2, "our model")):
        right.barh(np.arange(5) + shift, [r["scores"][key]["skill"][i] for i in data.IDS], height=.38, color=colour, label=name)
    right.set_yticks(range(5), [data.NAMES[i] for i in data.IDS])
    right.invert_yaxis()
    right.set(title="Diseases are easier than disasters", xlabel="average skill, 2021 to 2024")
    right.legend(frameon=False, fontsize=9, loc="lower right")
    finish(figure, path, f"MADE-UP data, {r['municipalities']} invented municipalities. Says nothing about Colombia.")
    plt.close(figure)


def own_data(folder, out):
    """Real files in, submission file out. Checked on made-up files only, because we may not store the competition data."""
    panel = data.load_panel(folder)
    file = submission.make_submission(panel, forecast(panel, [FINAL], True, log=print), FINAL,
                                      pd.read_csv(pathlib.Path(folder) / "sample_submission.csv"))
    out.mkdir(parents=True, exist_ok=True)
    file.to_csv(out / "submission.csv", index=False)
    print(f"Wrote {out / 'submission.csv'} ({len(file)} rows). Nothing was sent anywhere.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", action="store_true", help="also run the weekly disease step and the ranking step")
    parser.add_argument("--data", help="folder with train.csv and sample_submission.csv")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", default="demo_output")
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    if args.data:
        return own_data(args.data, out)
    print("MADE-UP DATA. Nothing here says anything about Colombia.", flush=True)
    r, file = run(args.seed, full=args.full, log=lambda m: print(m, flush=True))
    print(f"\nScore: 0 = no better than the usual level of the month, 1 = perfect\n{'':34}{'2021-2024 [95%, 4 years]':>28}{'hidden 2025':>13}")
    for key, name in (("march_value", "repeat March"), ("baseline", "simple rules (V1)"), ("model", "our model"),
                      ("cheating", "cheating: test answers in training")):
        s, last = r["scores"][key], r["hidden_2025"].get(key)
        print(f"{name:34}{s['mean']:>8.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]{'' if last is None else format(last, '13.3f')}")
    e = r["example"]
    print(f"\nExample: municipality {e['code']}, dengue. March: {e['march_value']:.0f} cases. April to June: usual "
          f"{', '.join(f'{v:.0f}' for v in e['climatology'])}; forecast {', '.join(f'{v:.0f}' for v in e['forecast'])}; "
          f"truth {', '.join(map(str, e['truth']))}.")
    out.mkdir(parents=True, exist_ok=True)
    file.to_csv(out / "submission.csv", index=False)
    (out / "demo.json").write_text(json.dumps(r, indent=1) + "\n")
    draw_example(r, out / "example.png")
    draw_scores(r, out / "scores.png")
    print(f"\n{r['seconds']} s. Wrote demo.json, submission.csv ({len(file)} rows), example.png and scores.png to {out}/")


if __name__ == "__main__":
    main()
