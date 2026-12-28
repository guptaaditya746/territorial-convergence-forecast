"""Mix forecasts. Which mix to trust in a year is decided on earlier years only."""
import numpy as np
from scipy.stats import rankdata

from .data import IDS, LEADS, march
from .validation import climatology, score


def blend(x, z, f):
    """(1-f) of x plus f of z. Case counts are mixed on the log scale, because the score uses logs."""
    v = (1-f)*x + f*z
    v[:, :2] = np.expm1((1-f)*np.log1p(x[:, :2]) + f*np.log1p(z[:, :2]))
    return v


def regularize(p, a, now, clim):
    """V6: average the two LightGBM models, then pull towards simple forecasts (March value, climatology)."""
    reg = blend(p, a, .5)
    reg[:, 0] = .8*reg[:, 0] + .2*now[:, 0]
    reg[:, 2:] = .85*reg[:, 2:] + .15*clim[:, 2:]
    return reg


def rank_average(reg, C, L, S, pool):
    """Average the ranks of four models for the disasters, then hand out the pooled probabilities in that order."""
    ranks = pool.copy()
    for j in [2, 3, 4]:
        z = sum(k*rankdata(v[:, j]) for k, v in zip([.45, .275, .1375, .1375], [reg, C, L, S]))
        ranks[np.argsort(z), j] = np.sort(pool[:, j])
    return ranks


def candidates(reg, C, L, S):
    """The six mixes to choose from. Number 0 is the plain V6 forecast."""
    pool = blend(reg, .5*C + .25*L + .25*S, .55)
    return [reg, blend(reg, C, .4), blend(reg, L, .30), pool, rank_average(reg, C, L, S, pool), blend(reg, S, .33)]


def baseline(panel, years):
    """V1: repeat the March cases for the diseases, use climatology for the disasters. No machine learning."""
    return {(y, h): np.column_stack([panel.Y[march(y)][:, :2], climatology(panel, march(y), h)[:, 2:]])
            for y in years for h in LEADS}


def simple_ensemble(panel, forecasts, years):
    """V6 for every year and lead."""
    return {(y, h): regularize(forecasts["pred"][y, h], forecasts["alt"][y, h], panel.Y[march(y)], climatology(panel, march(y), h))
            for y in years for h in LEADS}


def select_ensemble(panel, forecasts, years):
    """Per target, use the mix that was best in the EARLIER years, and go only half of the way from V6 to it."""
    simple, out, history, choices = simple_ensemble(panel, forecasts, years), {}, [], {}
    for y in years:
        t = march(y)
        best = np.argmax(np.mean(history, axis=0), axis=0) if history else np.zeros(5, int)
        choices[y] = best.tolist()
        fold = np.zeros((6, 5))
        for h in LEADS:
            options = candidates(simple[y, h], *[forecasts[f][y, h] for f in ("cat", "lead", "seed")])
            chosen = np.column_stack([options[k][:, j] for j, k in enumerate(best)])
            out[y, h] = blend(simple[y, h], chosen, .5)
            if t+h < panel.months:  # the outcome is known, so later years may learn from it
                for i, v in enumerate(options):
                    for r in score(panel, y, h, v, climatology(panel, t, h), panel.Y[t+h]):
                        fold[i, IDS.index(r["target"])] += r["skill"]*r["weight"]
        if t+3 < panel.months:
            history.append(fold)
    return out, choices


def join(disease, hazard):
    """V10: diseases from one forecast, disasters from the other."""
    return {k: np.column_stack([disease[k][:, :2], hazard[k][:, 2:]]) for k in disease}
