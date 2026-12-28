"""Rolling validation: stand in March of a year, train on the past, score April to June. Then move one year on."""
import numpy as np
from scipy.stats import t as student_t
from sklearn.metrics import average_precision_score

from .data import IDS, LEADS, march

LEAD_WEIGHT = {1: .30, 2: .35, 3: .35}


def leads_at(t):
    """Every March gives training rows for all three leads. Other months give one lead each, in turn, to save time."""
    return [1, 2, 3] if t % 12 == 2 else [1 + (t + t//12) % 3]


def known_at(T, H, labels, t):
    """Rows we may train on in month t: their TARGET month (T+H), not only their feature month, must be over."""
    return (T + H <= t) & np.isfinite(labels)


def climatology(panel, t, h):
    """The reference: what usually happens here in the target month, from the years before."""
    return np.nanmean(panel.Y[(t+h) % 12:t+1:12], axis=0)


def score(panel, year, h, pred, clim, actual, ix=slice(None)):
    """Skill per target. 1 = perfect, 0 = no better than climatology, below 0 = worse. ix picks municipalities."""
    pred, clim, actual = pred[ix], clim[ix], actual[ix]
    rows = []
    for j in range(5):
        a, b, c = actual[:, j], pred[:, j], clim[:, j]
        if j < 2:
            w = np.sqrt(panel.population[march(year)][ix])

            def err(v):
                return np.sqrt(np.average((np.log1p(a) - np.log1p(v))**2, weights=w))
            skill = 1 - err(b)/err(c)
        else:
            if not a.sum():
                continue  # no event: average precision is not defined
            ref = average_precision_score(a, c)
            if ref == 1:
                continue  # climatology is already perfect: nothing to gain, and we would divide by zero
            skill = (average_precision_score(a, b) - ref) / (1 - ref)
        rows.append({"year": year, "lead": h, "target": IDS[j], "skill": float(skill),
                     "weight": (.235 if j < 2 else .53/3) * LEAD_WEIGHT[h]})
    return rows


def cass(rows):
    """The competition score: weighted average of the skills. Skipped groups leave the average, as on Kaggle."""
    return sum(r["skill"]*r["weight"] for r in rows) / sum(r["weight"] for r in rows)


def backtest(panel, forecasts, years):
    """Score forecasts[year, lead] for every year whose outcome is known."""
    rows = []
    for year in years:
        t = march(year)
        for h in LEADS:
            rows += score(panel, year, h, forecasts[year, h], climatology(panel, t, h), panel.Y[t+h])
    return rows


def yearly(rows):
    return {year: cass([r for r in rows if r["year"] == year]) for year in sorted({r["year"] for r in rows})}


def interval(values):
    """95% interval of a mean from a few independent values (Student t). With 4 years it is wide, and it should be."""
    values = np.asarray(values, float)
    half = student_t.ppf(.975, len(values)-1) * values.std(ddof=1) / np.sqrt(len(values))
    return {"mean": float(values.mean()), "lo": float(values.mean()-half), "hi": float(values.mean()+half)}
