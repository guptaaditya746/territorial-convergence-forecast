"""Numbers and charts behind README.md and NOTES.md.

  python scripts/make_results.py                      # rebuild results/summary.json and the charts from the saved scores
  python scripts/make_results.py --evidence FOLDER    # first read the scores again from downloaded Kaggle notebook outputs
  python scripts/make_results.py --label-bug          # repeat the label-bug check on five made-up worlds (about 3 minutes)

Only scores are read from Kaggle outputs: no predictions, no models, no competition rows.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from territorial_forecast import data, ensemble, models, synthetic, validation  # noqa: E402

RESULTS, FIGURES = ROOT / "results", ROOT / "docs" / "figures"
NOTEBOOKS = {"rolling": "cass-rolling-forecasts", "selection": "rolling-ensemble-selection", "weekly": "weekly-disease-trials",
             "ranking": "hazard-ranking-trials", "joint": "joint-forecasts", "network": "joint-temporal-network",
             "aggressive": "aggressive-ranking", "graph": "climate-peer-graph-network",
             "earlier_disease": "earlier-disease-checks", "earlier_hazard": "earlier-hazard-checks"}
# submission -> (version, what it is, notebook and model that hold its local scores)
SUBMITTED = {
    60465047: ("V1", "simple rules", None), 60465160: ("V4", "LightGBM + simple rules", None),
    60465261: ("V5", "two LightGBM models", None), 60465422: ("V6", "climate neighbours", ("rolling", "v6")),
    60465885: ("V7", "one model per lead", ("rolling", "horizon")),
    60465915: ("Selection", "mix chosen on earlier years", ("selection", "conservative")),
    60468015: ("V8", "weekly disease step", ("weekly", "weighted")),
    60468246: ("V10", "V8 + 20% ranking", ("joint", "combined")),
    60468587: ("Rank 60", "V8 + 60% ranking", ("aggressive", "rank60")),
    60468330: ("Rank 100", "V8 + 100% ranking", ("aggressive", "rank100"))}
# no score file was kept for these three: the local score is the one written in the owner's experiment log
FROM_LOG = {60465047: .171819, 60465160: .241655, 60465261: .243014}
COMPARE = {"Selection against V6": ("selection", "conservative", "v6"), "V8 against Selection": ("joint", "weighted", "current"),
           "V10 against V8": ("joint", "combined", "weighted"), "Rank 100 against V10": ("aggressive", "rank100", "current"),
           "Temporal network against Selection": ("network", "neural", "current"),
           "Graph network against Selection": ("graph", "neural", "current")}


def read(name):
    return json.loads((RESULTS / name).read_text())


def write(name, value):
    path = RESULTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + "\n")


def import_evidence(folder):
    """Keep only scores: skill per notebook, model, year, target and lead; public scores; spread over subsets."""
    import pandas as pd

    skills, spread = {}, {}
    for short, name in NOTEBOOKS.items():
        d = pd.read_csv(folder / f"territorial-{name}" / "experiment_log.csv")
        skills[short] = {m: {str(y): {i: [round(float(v), 6) for v in g.sort_values("lead").skill] for i, g in f.groupby("target")}
                             for y, f in e.groupby("year")} for m, e in d.groupby("model")}
    for label, (short, a, b) in COMPARE.items():
        d = pd.read_csv(folder / f"territorial-{NOTEBOOKS[short]}" / "subset_checks.csv")
        d["part"] = d.skill * d.weight
        g = d.groupby(["rep", "year", "method"])[["part", "weight"]].sum()
        c = (g.part/g.weight).unstack()
        sd = (c[a] - c[b]).unstack().std(ddof=1)
        spread[label] = {str(y): round(float(v), 6) for y, v in sd.items()}
    s = pd.read_csv(folder / "_territorial-convergence-ahead-of-impact" / "submissions.csv")
    write("kaggle/fold_skill.json", skills)
    write("kaggle/subset_spread.json", spread)
    write("kaggle/submissions.json", [{"id": int(r.ref), "time_utc": r.date[:16], "file": r.fileName, "public": float(r.publicScore)}
                                      for r in s.sort_values("date").itertuples()])


def rows_of(skill):
    """Back to the rows that validation.score gives, so that the repo's own cass() does the sum."""
    return [{"year": int(y), "lead": h, "target": i, "skill": v, "weight": (.235 if i[0] == "g" else .53/3)*validation.LEAD_WEIGHT[h]}
            for y, targets in skill.items() for i, values in targets.items() for h, v in enumerate(values, 1)]


def summary():
    skills, spread, public = read("kaggle/fold_skill.json"), read("kaggle/subset_spread.json"), read("kaggle/submissions.json")
    per_year = {n: {m: validation.yearly(rows_of(s)) for m, s in e.items()} for n, e in skills.items()}
    table = []
    for s in public:
        version, text, source = SUBMITTED[s["id"]]
        years = per_year[source[0]][source[1]] if source else None
        table.append({**s, "version": version, "what": text,
                      "local": validation.interval(list(years.values())) if years else {"mean": FROM_LOG[s["id"]]},
                      "local_per_year": years, "local_source": "score file" if source else "experiment log"})
    changes = {}
    for label, (n, a, b) in COMPARE.items():
        diff = [per_year[n][a][y] - per_year[n][b][y] for y in per_year[n][a]]
        # 12 samples of 70% of the municipalities were scored. A 30% sample, like the public board, varies about 7/3 as much.
        noise = float(np.sqrt(np.mean(np.square(list(spread[label].values())))))*7/3
        changes[label] = {**validation.interval(diff), "years_better": int(sum(d > 0 for d in diff)), "public_noise": noise}
    best = skills["weekly"]["weighted"]
    target = {i: validation.interval([np.mean(best[y][i]) for y in best]) for i in data.IDS}
    disease = sum(np.mean([np.dot(best[y][i], list(validation.LEAD_WEIGHT.values())) for y in best])*.235 for i in ("g1", "g2"))
    earlier = {n: {m: float(np.mean([sum(r["skill"]*r["weight"] for r in rows_of({y: s}) ) for y, s in e.items()]))
                   for m, e in skills[n].items()} for n in ("earlier_disease", "earlier_hazard")}
    return {"submissions": table, "changes": changes, "skill_by_target_V8": target,
            "disease_share_V8": float(disease/validation.interval(list(per_year["weekly"]["weighted"].values()))["mean"]),
            "earlier_years_2018_2020": earlier,
            "networks": {n: {m: float(np.mean(list(v.values()))) for m, v in per_year[n].items()} for n in ("network", "graph")}}


def label_bug(seeds=range(5)):
    """Fixed weekly step against the submitted one, in made-up worlds where a month with 5 reports has 5/4 of the cases."""
    rows, years = [], [2021, 2022, 2023, 2024]
    for seed in seeds:
        panel = data.make_panel(synthetic.split(synthetic.make_table(seed))[0])
        parts = models.rolling_forecasts(panel, years, ("pred", "alt"), targets=[0, 1])
        base = ensemble.simple_ensemble(panel, parts, years)
        score = [np.mean([r["skill"] for r in validation.backtest(panel, models.weekly_disease(panel, base, years, bug), years)
                          if r["target"][0] == "g"]) for bug in (True, False)]
        rows.append({"seed": seed, "with_bug": float(score[0]), "fixed": float(score[1])})
        print(rows[-1], flush=True)
    write("label_bug.json", {"data": "made up", "measure": "average disease skill, 2021 to 2024", "worlds": rows,
                             "change": validation.interval([r["fixed"] - r["with_bug"] for r in rows])})


def draw(s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from figure_style import BLUE, GREEN, GREY, ORANGE, finish

    FIGURES.mkdir(parents=True, exist_ok=True)
    source = "Real competition data, March 2021 to 2024. Public scores: Kaggle, 28 December 2026, not final."

    # 1. main figure: skill by target, and local against public score
    skills = read("kaggle/fold_skill.json")["weekly"]["weighted"]
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5), width_ratios=[1, 1.25])
    for k, i in enumerate(data.IDS):
        t = s["skill_by_target_V8"][i]
        left.barh(k, t["mean"], height=.55, color=BLUE if k < 2 else ORANGE)
        left.scatter([np.mean(skills[y][i]) for y in skills], [k]*4, color="#222222", s=16, zorder=3, label="one year" if not k else None)
        left.text(max(np.mean(skills[y][i]) for y in skills) + .015, k, f"{t['mean']:.2f}", va="center", fontsize=10)
    left.set_yticks(range(5), [data.NAMES[i] for i in data.IDS])
    left.invert_yaxis()
    left.set(title="Good at diseases, close to the usual level for disasters", xlabel="skill (0 = usual level, 1 = perfect)", xlim=(0, .72))
    left.legend(frameon=False, loc="lower right")
    points = [r for r in s["submissions"] if r["version"] != "V1"]
    place = {"V4": (8, -4), "V5": (8, -4), "V6": (-8, 8), "V7": (8, -12), "Selection": (-62, 4), "V8": (-6, 9), "V10": (8, 2),
             "Rank 60": (8, -2), "Rank 100": (-66, -4)}
    for r in points:
        colour = BLUE if r["version"] == "V8" else ORANGE if "Rank" in r["version"] else GREY
        right.scatter(r["local"]["mean"], r["public"], s=75, color=colour, zorder=3)
        right.annotate(r["version"], (r["local"]["mean"], r["public"]), xytext=place[r["version"]], textcoords="offset points", fontsize=10)
    right.set(title="Our best local score was our worst public one since V1", xlabel="local score (average of 4 years)",
              ylabel="public score on Kaggle", xlim=(.2405, .2585), ylim=(.2540, .2725))
    finish(figure, FIGURES / "overview.png", source + " V1 (0.172 local, 0.167 public) is outside the right chart.")
    plt.close(figure)

    # 2. each change with an interval over the four years
    figure, axis = plt.subplots(figsize=(9.5, 4.3))
    for k, (label, c) in enumerate(s["changes"].items()):
        colour = GREEN if c["lo"] > 0 else GREY
        axis.errorbar(c["mean"], k, xerr=[[c["mean"]-c["lo"]], [c["hi"]-c["mean"]]], fmt="o", color=colour, capsize=4, lw=2, ms=7)
        axis.text(.0165, k, f"better in {c['years_better']} of 4 years", va="center", fontsize=9)
    axis.axvline(0, color="#333333", lw=1)
    axis.set_yticks(range(len(s["changes"])), list(s["changes"]))
    axis.invert_yaxis()
    axis.set(title="What each step changed in the local score", xlabel="change of the score, with 95% interval over 4 years", xlim=(-.0165, .024))
    finish(figure, FIGURES / "changes.png", "Real competition data. We chose the steps on the same four years, so the gains look better than they are.")
    plt.close(figure)

    # 3. rolling validation
    figure, axis = plt.subplots(figsize=(9.5, 3.6))
    for k, y in enumerate(range(2021, 2026)):
        axis.barh(k, y + .25 - 2011, left=2011, color=BLUE, height=.5, label="train: outcomes until March" if not k else None)
        axis.barh(k, .25, left=y + .25, color=ORANGE if y < 2025 else GREY, height=.5,
                  label={0: "score: April to June", 4: "Kaggle's hidden months"}.get(k))
    axis.set_yticks(range(5), [f"March {y}" for y in range(2021, 2026)])
    axis.invert_yaxis()
    axis.set(title="Rolling validation: every round knows only its own past", xlim=(2011, 2026.4), ylim=(4.5, -1.35))
    axis.legend(frameon=False, ncol=3, loc="upper left", fontsize=9)
    finish(figure, FIGURES / "rolling_windows.png", "Training rows start in 2011: the four years before are only used to look back.")
    plt.close(figure)

    # 4. why logs, and why smoothing (arithmetic with made-up numbers)
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    truth, guess = np.array([5, 50, 500]), np.array([10, 100, 1000])
    left.bar(np.arange(3)-.2, (guess-truth)/500, width=.38, color=GREY, label="plain error (500 cases = 1)")
    left.bar(np.arange(3)+.2, np.log1p(guess)-np.log1p(truth), width=.38, color=BLUE, label="log error")
    left.set_xticks(range(3), [f"truth {a}\nforecast {b}" for a, b in zip(truth, guess)])
    left.set(title="Logs: twice too many counts almost the same everywhere", ylabel="error", ylim=(0, 1.35))
    left.legend(frameon=False, fontsize=9)
    events = np.arange(0, 7)  # floods in the target month and its two neighbours; 18 years x 3 months
    right.plot(events, events/54, color=GREY, marker="s", label="raw rate: floods / 54 months")
    for recent, colour, text in ((6/60, ORANGE, "recently active: 6 floods in 60 months"), (0, BLUE, "recently quiet: none in 60 months")):
        right.plot(events, (events + 6*recent)/(54+6), color=colour, marker="o", label=f"smoothed, {text}")
    right.set(title="Smoothing: the last five years pull the rate", xlabel="floods in these three months of the year, in 18 years",
              ylabel="estimated risk per month")
    right.legend(frameon=False, fontsize=9)
    finish(figure, FIGURES / "logs_and_smoothing.png", "Arithmetic with made-up numbers.")
    plt.close(figure)

    # 5. public differences against their noise
    figure, axis = plt.subplots(figsize=(9.5, 3.8))
    score = {r["version"]: r["public"] for r in s["submissions"]}
    pairs = [("Selection", "V6"), ("V8", "Selection"), ("V10", "V8"), ("Rank 100", "V10")]
    for k, (a, b) in enumerate(pairs):
        noise = s["changes"][f"{a} against {b}"]["public_noise"]
        axis.barh(k, 4*noise, left=-2*noise, color="#dfe5ec", height=.6, label="normal wobble (2 standard deviations)" if not k else None)
        axis.scatter(score[a]-score[b], k, color=ORANGE, s=70, zorder=3, label="change of the public score" if not k else None)
    axis.axvline(0, color="#333333", lw=1)
    axis.set_yticks(range(4), [f"{a} against {b}" for a, b in pairs])
    axis.set(title="Most public differences are too small to trust", xlabel="change of the score", ylim=(3.5, -1.2))
    axis.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
    finish(figure, FIGURES / "public_noise.png", "Real scores. Wobble: estimated from local 70% samples, scaled to a 30% sample. A rough guide.")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evidence", type=pathlib.Path)
    parser.add_argument("--label-bug", action="store_true")
    args = parser.parse_args()
    if args.evidence:
        import_evidence(args.evidence)
    if args.label_bug:
        label_bug()
    write("summary.json", summary())
    draw(read("summary.json"))
