"""Train the models of the notebooks for each March, on the past only."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker, LGBMRegressor

from .data import LEADS, march
from .features import outbreak_features, snapshot, wednesdays, wetness_features
from .validation import known_at, leads_at

THREADS = 4
FAMILIES = ("pred", "alt", "cat", "lead", "seed")  # the names used in forecasts.joblib


def training_table(panel, j, Y=None, extra=None, first=48):
    """Snapshots of all months from 2011 on. Returns features, labels, and the feature month T and lead H of each row."""
    Y = panel.Y if Y is None else Y
    chunks, labels, dates = [], [], []
    for t in range(first, panel.months):
        for h in leads_at(t):
            last = t == panel.months - 1
            if t+h >= panel.months and not last:
                continue
            x = snapshot(panel, t, h, j, Y)
            chunks.append(extra(x, t) if extra else x)
            labels.append(Y[t+h, :, j] if t+h < panel.months else np.full(panel.n, np.nan))  # the real future: unknown
            dates.append((t, h))
    T, H = np.repeat(np.array(dates), panel.n, axis=0).T
    return pd.concat(chunks, ignore_index=True), np.concatenate(labels), T, H


def lightgbm_pair(rep, disease):
    """rep 0 = plain model, rep 1 = slower and more careful model."""
    return (LGBMRegressor if disease else LGBMClassifier)(
        n_estimators=(145 if disease else 105) if rep else (110 if disease else 75), num_leaves=10 if rep else 15,
        min_child_samples=180 if rep else 120, learning_rate=.045 if rep else .065, colsample_bytree=.65 if rep else .8,
        reg_lambda=7 if rep else 4, max_bin=95, n_jobs=THREADS, random_state=42+rep, verbosity=-1)


def shallow_trees(seed, disease):
    return (LGBMRegressor if disease else LGBMClassifier)(
        n_estimators=90 if disease else 65, num_leaves=12, min_child_samples=100, reg_lambda=4, max_bin=63,
        learning_rate=.08, n_jobs=THREADS, random_state=seed, colsample_bytree=.72, subsample=.85, subsample_freq=1,
        verbosity=-1)


def catboost_model(disease):
    from catboost import CatBoostClassifier, CatBoostRegressor
    return (CatBoostRegressor if disease else CatBoostClassifier)(
        iterations=155, learning_rate=.085, depth=6, l2_leaf_reg=6, random_seed=324, verbose=False, thread_count=THREADS,
        border_count=64, allow_writing_files=False)


def recent_level(x):
    """A simple first guess for diseases (log scale). The careful model only learns the change from here."""
    return (.7*x.lag0.fillna(x.avg3) + .3*x.avg3).to_numpy()


def fit_predict(model, X, labels, Z, disease, from_recent=False):
    """Diseases are learned on the log scale and turned back into counts. Disasters give a probability."""
    if not disease:
        return model.fit(X, labels).predict_proba(Z)[:, 1]
    start = recent_level if from_recent else (lambda x: 0)
    model.fit(X, np.log1p(labels) - start(X))
    return np.expm1(model.predict(Z) + start(Z)).clip(0)


def rolling_forecasts(panel, years, families=FAMILIES, targets=range(5), known=known_at, tables=None, log=None):
    """forecasts[family][year, lead] is a table municipality x 5 targets. `known` decides which rows may be used.

    tables: an empty dict to keep the feature tables in, so that a second call does not build them again.
    """
    tables = {} if tables is None else tables
    out = {f: {(y, h): np.zeros((panel.n, 5)) for y in years for h in LEADS} for f in families}
    for j in targets:
        if j not in tables:
            tables[j] = training_table(panel, j)
        X, A, T, H = tables[j]
        disease = j < 2
        for y in years:
            t = march(y)
            ok = known(T, H, A, t)
            Z = X.loc[T == t]  # March rows, leads 1, 2, 3 one after the other
            models = {"pred": lambda: lightgbm_pair(0, disease), "alt": lambda: lightgbm_pair(1, disease),
                      "cat": lambda: catboost_model(disease), "seed": lambda: shallow_trees(907, disease)}
            for f in families:
                if f == "lead":  # one model per lead time
                    p = [fit_predict(shallow_trees(123+h, disease), X.loc[ok & (H == h)], A[ok & (H == h)],
                                     X.loc[(T == t) & (H == h)], disease) for h in LEADS]
                else:
                    p = np.split(fit_predict(models[f](), X.loc[ok], A[ok], Z, disease, from_recent=f == "alt"), 3)
                for h in LEADS:
                    out[f][y, h][:, j] = p[h-1]
        if log:
            log(f"target {j+1} of 5 done")
    return out


def weekly_disease(panel, base, years, notebook_labels=False):
    """V8: count cases per four weeks, add outbreak features, give large places more weight, then mix half and half.

    notebook_labels=True repeats a bug of the submitted notebook: the features were per four weeks, but the labels were
    raw counts, because numpy views changed back when the notebook restored Y. The forecast was then multiplied by
    weeks/4 although the model had already learned the full month.
    """
    out = {k: v.copy() for k, v in base.items()}
    weeks = np.array([wednesdays(t) for t in range(panel.months + 3)])
    for j in range(2):
        Y = panel.Y.copy()  # the notebook changed the shared array and restored it later; a copy is safer
        Y[:, :, j] = panel.Y[:, :, j]*4/weeks[:panel.months, None]
        X, A, T, H = training_table(panel, j, Y, lambda x, t: outbreak_features(panel, x, t, j, Y))
        W = np.nan_to_num(np.sqrt(panel.population[T, np.tile(np.arange(panel.n), len(T)//panel.n)]), nan=100.)
        if notebook_labels:
            A = A * weeks[T+H] / 4
        for y in years:
            t = march(y)
            ok = known_at(T, H, A, t)
            model = LGBMRegressor(n_estimators=125, num_leaves=13, min_child_samples=140, learning_rate=.06,
                                  colsample_bytree=.78, reg_lambda=5, max_bin=95, n_jobs=THREADS, random_state=42, verbosity=-1)
            model.fit(X.loc[ok], np.log1p(A[ok]), sample_weight=W[ok]/W[ok].mean())
            for h in LEADS:
                z = np.expm1(model.predict(X.loc[(T == t) & (H == h)])).clip(0) * weeks[t+h]/4
                out[y, h][:, j] = np.expm1(.5*np.log1p(base[y, h][:, j]) + .5*np.log1p(z))
    return out


def hazard_ranking(panel, base, years, share=.2):
    """V9: learn the ORDER of the municipalities (LambdaRank), keep the old probabilities, and mix in 20%."""
    out = {k: v.copy() for k, v in base.items()}
    for j in range(2, 5):
        X, A, T, H = training_table(panel, j, extra=lambda x, t: wetness_features(panel, x, t, j))
        for y in years:
            t = march(y)
            ok = known_at(T, H, A, t)
            rank = LGBMRanker(n_estimators=65, num_leaves=10, min_child_samples=140, learning_rate=.06, colsample_bytree=.72,
                              reg_lambda=7, max_bin=63, n_jobs=THREADS, random_state=42, verbosity=-1, objective="lambdarank",
                              lambdarank_truncation_level=70)
            rank.fit(X.loc[ok], A[ok].astype(int), group=[panel.n] * (ok.sum()//panel.n))  # one group = one month and lead
            for h in LEADS:
                p = base[y, h][:, j]
                b = np.empty_like(p)
                b[np.argsort(rank.predict(X.loc[(T == t) & (H == h)]))] = np.sort(p)  # best rank gets the highest probability
                out[y, h][:, j] = (1-share)*p + share*b
    return out
