"""MADE-UP data in the format of the competition files. No real municipality, no real case, no real disaster."""
from pathlib import Path

import numpy as np
import pandas as pd

from .data import FIRST_YEAR, IDS, LEADS, PRIOR, TARGETS, make_panel
from .features import wednesdays

MONTHS = 219  # January 2007 to March 2025, as in the competition


def wave(rng, months, columns, memory, size):
    """A slow random wave: each month keeps `memory` of the month before. Waves are what makes forecasting possible."""
    x = np.zeros((months, columns))
    x[0] = rng.normal(0, size, columns)
    for t in range(1, months):
        x[t] = memory*x[t-1] + rng.normal(0, size*np.sqrt(1-memory**2), columns)
    return x


def make_table(seed=0, n=150, departments=10):
    """Returns the table with three months more than the competition shows, so that we can check the final forecast."""
    rng = np.random.default_rng(seed)
    months, group = MONTHS + 3, np.sort(np.arange(n) % departments)
    codes = (group + 101)*1000 + np.arange(n) + 1  # codes that do not exist
    season = np.cos(2*np.pi*(np.arange(months)[:, None] - rng.uniform(0, 12, departments))/12)
    rain = wave(rng, months, departments, .7, 1.)
    height = rng.uniform(0, 2600, n)
    people = np.exp(rng.normal(9.8, 1., n))
    c = {k: (.8*season + rain)[:, group]*size + mean + rng.normal(0, size*.3, (months, n)) for k, mean, size in [
        ("PREC_MEAN", 6, 1.5), ("PREC_MAX_DIA", 30, 7), ("DIAS_LLUVIA_FUERTE", 5, 1.3), ("HSUELO_SUP_MEAN", .6, .06),
        ("HR_MEAN", 80, 3), ("VIENTO_MEAN", 2, .3)]}
    c["TMED_MEAN"] = 28 - height*.006 - .4*season[:, group] + rng.normal(0, .3, (months, n))
    c["ALTITUD_CELDA_M"] = np.broadcast_to(height, (months, n))

    # diseases: a long epidemic wave shared by the country, one per department, and a local level
    dengue = (np.log(people/9000) - height/900 + 1.6 + .25*season[:, group] + wave(rng, months, 1, .95, .7)
              + wave(rng, months, departments, .92, .8)[:, group] + wave(rng, months, n, .8, .4))
    malaria = np.where(group < 3, 1.8, -3.) + rng.normal(0, 1, n) + wave(rng, months, departments, .95, .5)[:, group]
    reports = np.log([wednesdays(t)/4 for t in range(months)])[:, None]  # a month with 5 weekly reports holds more cases
    dengue, malaria = dengue + reports, malaria + reports
    # disasters: rare, more likely in the wet season and in wet months, and in some places
    place = rng.normal(0, .9, (n, 3))
    wet = (.8*season + .6*rain)[:, group]
    risk = [1/(1+np.exp(-(level + place[:, i] + strength*wet))) for i, (level, strength) in
            enumerate([(-2.6, .9), (-3.2, .8), (-3., .3)])]
    y = [rng.poisson(np.exp(dengue.clip(None, 9))), rng.poisson(np.exp(malaria.clip(None, 9)))] + [
        (rng.random((months, n)) < p).astype(int) for p in risk]
    c.update({name: v.astype(float) for name, v in zip(TARGETS, y)})
    for k in PRIOR:
        c[k] = rng.poisson(3, (months, n)).astype(float) if not k.startswith("N_") else np.zeros((months, n))
    c["N_INUNDACION"], c["N_MOVIMIENTO_EN_MASA"], c["N_VENDAVAL"] = (v.astype(float) for v in y[2:])
    c["N_EMERGENCIAS"] = sum(y[2:]).astype(float)
    c["POBLACION_DANE"] = people*(1.01**(np.arange(months)[:, None]//12))
    for k in TARGETS[:2] + PRIOR[:2]:
        c[k][215] = np.nan  # the real data has no health reports for December 2024 either
    c["POBLACION_DANE"][:12, 0] = np.nan  # and no 2007 population for a few young municipalities

    t = np.repeat(np.arange(months), n)
    table = pd.DataFrame({"dane_code": np.tile(codes, months), "year": FIRST_YEAR + t//12, "month": t % 12 + 1})
    return table.assign(**{k: v.ravel() for k, v in c.items()})


def split(table):
    """What the forecaster may see, and the three months that come after."""
    seen = (table.year - FIRST_YEAR)*12 + table.month <= MONTHS
    return table[seen], table[~seen]


def truth(future):
    """truth[h]: municipality x 5 targets in the hidden month h."""
    return {h: g.sort_values("dane_code")[TARGETS].to_numpy(float) for h, (_, g) in enumerate(future.groupby("month"), 1)}


def sample_submission(codes):
    rows = [(c, 2025, 3+h, h, i, 0.) for c in codes for h in LEADS for i in IDS]
    f = pd.DataFrame(rows, columns=["dane_code", "year", "month", "lead_months", "target_id", "prediction"])
    f.insert(0, "row_id", [f"{r[0]}-2025-{r[2]}-{r[3]}-{r[4]}" for r in rows])
    return f


def write_competition_files(folder, seed=0, n=150):
    """Write made-up files with the names and columns of the competition. Returns the hidden future."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    seen, future = split(make_table(seed, n))
    seen.to_csv(folder / "train.csv", index=False)
    codes = np.sort(seen.dane_code.unique())
    sample = sample_submission(codes)
    sample.to_csv(folder / "sample_submission.csv", index=False)
    sample.drop_duplicates(["dane_code", "month"])[["dane_code", "year", "month", "lead_months"]].to_csv(
        folder / "test.csv", index=False)
    pd.DataFrame({"dane_code": codes}).to_csv(folder / "municipality_reference.csv", index=False)
    return truth(future)


def small_panel(seed=0, n=40):
    return make_panel(split(make_table(seed, n))[0])
