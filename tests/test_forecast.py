"""Does the code do what the notes say? Made-up data only."""
import ast
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

from territorial_forecast import data, ensemble, features, models, submission, synthetic, validation

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def panel():
    return synthetic.small_panel()


def notebook_functions(panel, name="rolling_forecasts_v7"):
    """Take snapshot() and score() out of the original notebook, unchanged, and give them our data."""
    tree = ast.parse((ROOT / "notebooks" / f"{name}.py").read_text())
    tree.body = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in ("snapshot", "score", "group_mean")]
    from sklearn.metrics import average_precision_score
    space = {"np": np, "pd": pd, "average_precision_score": average_precision_score, "Y": panel.Y, "P": panel.population,
             "n": panel.n, "dept": panel.dept, "nn": panel.peers, "ids": data.IDS,
             "weather": {k: panel.columns[k] for k in data.WEATHER}, "prior": {k: panel.columns[k] for k in data.PRIOR}}
    exec(compile(tree, name, "exec"), space)
    return space


# --- the package is still the code of the notebooks ---

@pytest.mark.parametrize("j", range(5))
@pytest.mark.parametrize("t", [48, 135, 206])
def test_features_equal_the_notebook(panel, t, j):
    pd.testing.assert_frame_equal(features.snapshot(panel, t, 2, j), notebook_functions(panel)["snapshot"](t, 2, j))


def test_only_the_missing_month_is_treated_differently(panel):
    """Bug fix: the notebook counted December 2024 (no reports) as a month without cases."""
    t = data.march(2025)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        old = notebook_functions(panel)["snapshot"](t, 1, 0)
    new = features.snapshot(panel, t, 1, 0)
    changed = [c for c in new if not np.allclose(new[c], old[c], equal_nan=True)]
    assert changed == ["active", "regional_active"]
    assert (new.active >= old.active).all()


def test_score_equals_the_notebook(panel):
    t, rng = data.march(2023), np.random.default_rng(0)
    pred, clim = rng.random((panel.n, 5)), validation.climatology(panel, t, 1)
    old = notebook_functions(panel)["score"](2023, 1, pred, clim, panel.Y[t+1], "x")
    new = validation.score(panel, 2023, 1, pred, clim, panel.Y[t+1])
    assert [r[2] for r in old] == [r["target"] for r in new]
    assert np.allclose([r[4:] for r in old], [[r["skill"], r["weight"]] for r in new])


# --- no look into the future ---

def test_features_do_not_change_when_the_future_changes(panel):
    t = data.march(2023)
    other = data.Panel(panel.codes, panel.dept, panel.Y.copy(), panel.population, {k: v.copy() for k, v in panel.columns.items()},
                       panel.peers)
    other.Y[t+1:] = 999
    for v in other.columns.values():
        v[t+1:] = 999
    for j in (0, 2):
        pd.testing.assert_frame_equal(features.snapshot(panel, t, 3, j), features.snapshot(other, t, 3, j))
        extra = [features.wetness_features(p, features.snapshot(p, t, 3, 2), t, 2) for p in (panel, other)]
        pd.testing.assert_frame_equal(*extra)


def test_forecast_does_not_change_when_the_future_changes(panel):
    """The strongest check: features, labels, training rows, weekly step and ranking step together."""
    t = data.march(2023)
    future = panel.Y.copy()
    future[t+1:, :, :2] = 50
    future[t+1:, :, 2:] = 1 - future[t+1:, :, 2:]
    other = data.Panel(panel.codes, panel.dept, future, panel.population, panel.columns, panel.peers)
    results = []
    for p in (panel, other):
        base = ensemble.simple_ensemble(p, models.rolling_forecasts(p, [2023], ("pred", "alt")), [2023])
        results.append(ensemble.join(models.weekly_disease(p, base, [2023]), models.hazard_ranking(p, base, [2023])))
    for h in data.LEADS:
        # not exactly equal: even the same input twice differs by about 1e-14, because LightGBM adds numbers in 4 threads
        assert np.allclose(results[0][2023, h], results[1][2023, h], rtol=0, atol=1e-9)


def test_training_rows_need_a_finished_target_month():
    T, H, labels = np.array([10, 10, 9, 9]), np.array([1, 3, 1, 1]), np.array([1., 1., 1., np.nan])
    assert validation.known_at(T, H, labels, 11).tolist() == [True, False, True, False]


def test_climate_peers_use_only_the_first_four_years(panel):
    changed = {k: v.copy() for k, v in panel.columns.items()}
    for v in changed.values():
        v[48:] = 0
    assert np.array_equal(data.climate_peers(changed, panel.dept), panel.peers)
    assert not (panel.peers == np.arange(panel.n)[:, None]).any()


def test_mix_is_chosen_on_earlier_years_only(panel):
    rng, years = np.random.default_rng(1), [2022, 2023]
    parts = {f: {(y, h): rng.random((panel.n, 5)) for y in years for h in data.LEADS} for f in models.FAMILIES}
    _, choices = ensemble.select_ensemble(panel, parts, years)
    assert choices[2022] == [0]*5  # nothing known yet: keep the simple forecast
    later = data.Panel(panel.codes, panel.dept, panel.Y.copy(), panel.population, panel.columns, panel.peers)
    later.Y[data.march(2023)+1:] = 1
    assert ensemble.select_ensemble(later, parts, years)[1] == choices


# --- the score ---

def test_climatology_scores_zero_and_truth_scores_one(panel):
    t = data.march(2024)
    clim, actual = validation.climatology(panel, t, 1), panel.Y[t+1]
    assert validation.cass(validation.score(panel, 2024, 1, clim, clim, actual)) == pytest.approx(0)
    assert validation.cass(validation.score(panel, 2024, 1, actual, clim, actual)) == pytest.approx(1)


def test_score_skips_groups_that_cannot_be_scored(panel):
    """No event, or a perfect climatology (the notebook divided by zero there)."""
    t = data.march(2024)
    clim, actual = validation.climatology(panel, t, 1), panel.Y[t+1].copy()
    actual[:, 2] = 0
    actual[:, 3] = clim[:, 3] == clim[:, 3].max()
    rows = validation.score(panel, 2024, 1, clim, clim, actual)
    assert [r["target"] for r in rows] == ["g1", "g2", "h3"]
    assert validation.cass(rows) == pytest.approx(0)  # the other weights are scaled up


def test_weights_sum_to_one(panel):
    actual = np.ones((panel.n, 5))
    actual[0] = 0
    clim = np.linspace(0, 1, panel.n*5).reshape(panel.n, 5)[::-1]
    rows = [r for h in data.LEADS for r in validation.score(panel, 2024, h, clim, clim, actual)]
    assert sum(r["weight"] for r in rows) == pytest.approx(1)


def test_interval_by_hand():
    result = validation.interval([1, 2, 3, 4])  # t = 3.182 for four values, standard error 0.6455
    assert result["mean"] == 2.5 and result["hi"] - 2.5 == pytest.approx(3.182*.6455, abs=.001)


# --- mixing, files, data ---

def test_cases_are_mixed_on_the_log_scale():
    a, b = np.full((1, 5), 0.), np.full((1, 5), 99.)
    assert ensemble.blend(a, b, .5)[0, 0] == pytest.approx(9)  # sqrt(1 * 100) - 1, not 49.5
    assert ensemble.blend(a, b, .5)[0, 2] == pytest.approx(49.5)


def test_weekly_labels_are_normalised_unless_we_ask_for_the_old_bug(monkeypatch):
    """In the notebook the labels were views, so they silently went back to raw counts."""
    Y, weeks = np.array([[10.], [20.]]), 5
    raw = Y.copy()
    Y[:] = raw*4/weeks
    label = Y[1]
    Y[:] = raw
    assert label[0] == 20  # not 16: this is what happened in the notebook

    seen = []

    class Spy(models.LGBMRegressor):
        def fit(self, X, y, **k):
            seen.append(np.expm1(y))
            return super().fit(X, y, **k)
    monkeypatch.setattr(models, "LGBMRegressor", Spy)
    panel = synthetic.small_panel()
    base = ensemble.baseline(panel, [2021])
    models.weekly_disease(panel, base, [2021])
    models.weekly_disease(panel, base, [2021], notebook_labels=True)
    ratio = seen[2] / np.where(seen[0] > 0, seen[0], np.nan)
    assert set(np.round(ratio[np.isfinite(ratio)], 6)) == {1, 1.25}


def test_submission_is_complete_and_checked(panel):
    forecasts, sample = ensemble.baseline(panel, [2025]), synthetic.sample_submission(panel.codes)
    file = submission.make_submission(panel, forecasts, 2025, sample.sample(frac=1, random_state=0))
    row = file.set_index("row_id").prediction
    code = panel.codes[3]
    assert row[f"{code}-2025-5-2-g1"] == panel.Y[data.march(2025), 3, 0]
    forecasts[2025, 1][0, 0] = np.nan
    with pytest.raises(AssertionError, match="missing or negative"):
        submission.make_submission(panel, forecasts, 2025, sample)


def test_incomplete_data_is_refused():
    seen, _ = synthetic.split(synthetic.make_table(n=20))
    with pytest.raises(AssertionError):
        data.make_panel(seen.drop(index=5))
    with pytest.raises(AssertionError, match="twice"):
        data.make_panel(pd.concat([seen, seen.head(1)]))


def test_files_hide_the_future(tmp_path):
    hidden = synthetic.write_competition_files(tmp_path, n=20)
    table = pd.read_csv(tmp_path / "train.csv")
    assert (table.year*100 + table.month).max() == 202503 and set(hidden) == {1, 2, 3}
    assert data.load_panel(tmp_path).months == 219


def test_wednesdays():
    assert features.wednesdays(0) == 5 and features.wednesdays(1) == 4  # January and February 2007
