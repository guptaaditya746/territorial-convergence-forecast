"""Run the ORIGINAL notebooks, unchanged, on made-up data. Takes a few minutes. Needs pip install -e ".[notebooks]".

They expect Kaggle folders and exactly 1,121 municipalities. We replace only three things in the text: the folder, the
number of municipalities, and the number of submission rows.

  python scripts/run_notebooks.py            # all six, in the right order, then compare with the package
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from territorial_forecast import synthetic  # noqa: E402

# notebook -> the notebooks whose output it reads
ORDER = {"rolling_forecasts_v7": [], "ensemble_selection_v2": ["rolling_forecasts_v7"],
         "weekly_disease_v1": ["rolling_forecasts_v7"], "hazard_ranking_v1": ["rolling_forecasts_v7"],
         "joint_forecasts_v2": ["rolling_forecasts_v7", "weekly_disease_v1", "hazard_ranking_v1"],
         "temporal_network_v2": ["rolling_forecasts_v7"]}


def adapted(name, folder, n):
    code = (ROOT / "notebooks" / f"{name}.py").read_text()
    for old, new in {"/kaggle/input": str(folder), "n==1121": f"n=={n}", "len(f)==16815": f"len(f)=={n*15}"}.items():
        assert old in code, f"{name}: {old} not found"
        code = code.replace(old, new)
    return code


def run(work, n=200, names=ORDER):
    work = pathlib.Path(work).resolve()
    synthetic.write_competition_files(work / "data", n=n)
    for name in names:
        inputs, output = work / name / "input", work / name / "output"
        inputs.mkdir(parents=True, exist_ok=True)
        output.mkdir(exist_ok=True)
        # Kaggle shows attached data and notebooks as folders below one input folder. Copies, because rglob skips links.
        for source in [work / "data"] + [work / other / "output" for other in ORDER[name]]:
            target = inputs / (source.name if source.name == "data" else source.parent.name)
            target.mkdir(exist_ok=True)
            for file in source.iterdir():
                if source.name == "data" or file.name in ("forecasts.joblib", "variants.joblib"):
                    (target / file.name).write_bytes(file.read_bytes())
        (output / "adapted.py").write_text(adapted(name, inputs, n))
        env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4")}
        done = subprocess.run([sys.executable, "-W", "ignore", "adapted.py"], cwd=output, env=env, capture_output=True, text=True)
        (output / "log.txt").write_text(done.stdout + done.stderr)
        print(f"{name}: {'ran to the end' if done.returncode == 0 else 'FAILED, see ' + str(output / 'log.txt')}", flush=True)
        if done.returncode:
            print(done.stderr[-1500:])
            raise SystemExit(1)


def compare(work):
    """Largest difference between the forecasts of the notebooks and of src/, per year.

    We switch the known label bug of the weekly notebook on, to compare like with like. 2025 still differs: there the
    training months include December 2024, and src/ no longer counts that missing month as a month without cases.
    """
    import joblib
    import numpy as np

    from territorial_forecast import data, ensemble, models

    work, years = pathlib.Path(work).resolve(), range(2021, 2026)
    panel = data.load_panel(work / "data")
    notebook = dict(zip(models.FAMILIES, joblib.load(work / "rolling_forecasts_v7" / "output" / "forecasts.joblib")))
    ours = models.rolling_forecasts(panel, years)
    base, _ = ensemble.select_ensemble(panel, ours, years)
    final = ensemble.join(models.weekly_disease(panel, base, years, notebook_labels=True), models.hazard_ranking(panel, base, years))
    pairs = {**{name: (ours[name], notebook[name]) for name in models.FAMILIES},
             "final V10 forecast": (final, joblib.load(work / "joint_forecasts_v2" / "output" / "variants.joblib")["combined"])}
    result = {}
    for name, (a, b) in pairs.items():
        result[name] = {y: max(float(np.abs(a[y, h] - b[y, h]).max()) for h in data.LEADS) for y in years}
        print(f"{name:>20}: " + "  ".join(f"{y} {v:.1e}" for y, v in result[name].items()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", default="notebook_runs")
    parser.add_argument("--municipalities", type=int, default=200,
                        help="below about 150 the score of the notebooks can divide by zero")
    parser.add_argument("--out", help="save the comparison as JSON")
    args = parser.parse_args()
    run(args.work, args.municipalities)
    result = compare(args.work)
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps({"data": "made up", "municipalities": args.municipalities,
                                                      "largest_difference": result}, indent=1) + "\n")
