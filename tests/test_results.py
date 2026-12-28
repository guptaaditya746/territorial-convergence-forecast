"""README and NOTES must match the saved numbers, and the saved numbers must come from this code."""
import json
import pathlib
import re
import subprocess

import demo
import make_results
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
README, NOTES = (ROOT / "README.md").read_text(), (ROOT / "NOTES.md").read_text()


def saved(name):
    return json.loads((ROOT / "results" / name).read_text())


def signed(v, digits=3):
    return f"{v:+.{digits}f}".replace("-", "−")


def line(text, start):
    return next(x for x in text.splitlines() if x.replace("*", "").startswith(f"| {start} |")).replace("*", "")


def test_summary_is_rebuilt_from_the_saved_scores():
    def close(a, b):
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
        if isinstance(a, list):
            return len(a) == len(b) and all(map(close, a, b))
        return a == pytest.approx(b) if isinstance(a, float) else a == b
    assert close(json.loads(json.dumps(make_results.summary())), saved("summary.json"))


def test_submission_tables():
    rows = saved("summary.json")["submissions"]
    assert len(rows) == 10
    for r in rows:
        in_readme, in_notes, local = line(README, r["version"]), line(NOTES, r["version"]), r["local"]
        assert f"{r['public']:.5f}" in in_readme and f"{r['public']:.5f}" in in_notes
        assert f"{local['mean']:.3f}" in in_readme and f"{local['mean']:.5f}" in in_notes and r["local_source"] in in_notes
        assert (f"({local['lo']:.3f} to {local['hi']:.3f})" if "lo" in local else "†") in in_readme


def test_table_of_changes():
    for label, c in saved("summary.json")["changes"].items():
        text = line(NOTES, label)
        assert f"{signed(c['mean'], 4)} ({signed(c['lo'], 4)} to {signed(c['hi'], 4)})" in text
        assert f"{c['years_better']} of 4" in text


def test_numbers_in_the_text():
    s = saved("summary.json")
    skill = {i: v["mean"] for i, v in s["skill_by_target_V8"].items()}
    assert f"{skill['g1']:.2f}" == "0.51" and f"{skill['g2']:.2f}" == "0.43"
    assert {f"{skill[i]:.2f}" for i in ("h1", "h2", "h3")} == {"0.06", "0.07"}
    assert f"{s['disease_share_V8']:.0%} of the local score" in README
    public = {r["version"]: r["public"] for r in s["submissions"]}
    local = {r["version"]: r["local"]["mean"] for r in s["submissions"]}
    assert max(public, key=public.get) == "V8" and max(local, key=local.get) == "Rank 100"
    assert min((v for v in public if v != "V1"), key=public.get) == "Rank 100"
    assert f"+{public['V4'] - public['V1']:.3f} in public" in README
    after = [public[v] for v in ("V6", "V7", "Selection", "V8", "V10", "Rank 60", "Rank 100")]
    assert max(after) - min(after) < .016
    assert f"{public['V8'] - public['Selection']:.4f}" == "0.0002" and f"{public['V10'] - public['Rank 100']:.3f}" == "0.014"
    assert f"{s['changes']['V8 against Selection']['public_noise']:.3f}" == "0.002"
    years = next(r for r in s["submissions"] if r["version"] == "V8")["local_per_year"].values()
    assert f"({min(years):.2f} to {max(years):.2f} for V8)" in NOTES
    earlier = s["earlier_years_2018_2020"]["earlier_hazard"]
    assert max(earlier, key=earlier.get) == "rank60"
    wind_and_flood = saved("kaggle/fold_skill.json")["network"]
    flood = {m: np.mean([wind_and_flood[m][y]["h1"] for y in wind_and_flood[m]]) for m in ("current", "neural")}
    assert flood["neural"] > flood["current"] and s["networks"]["network"]["neural"] < s["networks"]["network"]["current"]
    bug = saved("label_bug.json")["change"]
    assert f"{signed(bug['mean'])} ({signed(bug['lo'])} to {signed(bug['hi'])})" in NOTES


def test_demo_table_and_example():
    d = saved("demo/demo.json")
    for key, label in (("march_value", "Repeat March"), ("baseline", "Simple rules (V1)"), ("model", "Our model (V6)"),
                       ("cheating", "Cheating: trained on all rows, test answers included")):
        s, text = d["scores"][key], line(README, label)
        assert f"{s['mean']:.3f} ({signed(s['lo'])} to {signed(s['hi'])})" in text
        assert key == "cheating" or f"{d['hidden_2025'][key]:.3f}" in text
    e = d["example"]
    for label, values in (("Usual level of the month (climatology)", e["climatology"]), ("Our forecast", e["forecast"]),
                          ("What then happened", e["truth"])):
        assert re.findall(r"\d+", line(README, label)) == [f"{v:.0f}" for v in values]
    assert f"{e['people']:,} people" in README and f"March had {e['march_value']:.0f} cases" in README
    assert f"about {e['features']['avg3']:.0f}." in README
    assert f"place {e['flood_place']} of {d['municipalities']}" in README and not e["flood_truth"]
    order = np.argsort(e["flood_risks"])[::-1]
    hit = np.flatnonzero(np.array(e["floods"])[order]) + 1
    assert list(hit[:2]) == [1, 3] and hit[2] > 10 and f"most of the {len(hit)} floods" in README


def test_package_gave_the_same_forecasts_as_the_notebooks():
    for name, years in saved("notebook_check.json")["largest_difference"].items():
        assert all(years[y] < 1e-9 for y in ("2021", "2022", "2023", "2024")), name


def test_only_scores_are_stored():
    """No competition rows, predictions or models in the repo."""
    done = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    assert not [f for f in done.stdout.split() if f.endswith((".joblib", ".pt", ".pkl", ".parquet", ".csv"))]
    for models in saved("kaggle/fold_skill.json").values():
        for years in models.values():
            for targets in years.values():
                assert all(len(v) == 3 for v in targets.values())  # one number per lead time


def test_small_demo_runs(tmp_path):
    result, file = demo.run(n=60, past=[2023, 2024], log=lambda m: None)
    assert len(file) == 60*15 and set(result["scores"]) == {"march_value", "baseline", "model", "cheating"}
    demo.draw_example(result, tmp_path / "a.png")
    demo.draw_scores(result, tmp_path / "b.png")


def test_size_of_the_missing_month_fix():
    change = max(v["2025"] for v in saved("notebook_check.json")["largest_difference"].values())
    assert f"changed by up to {change:.0f} cases" in NOTES
