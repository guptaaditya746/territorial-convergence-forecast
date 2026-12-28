"""Read the competition files into one block of numbers: month x municipality."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

TARGETS = ["ENF_DENGUE", "ENF_MALARIA", "H1_INUNDACION_OCURRE", "H2_MOV_MASA_OCURRE", "H3_VENDAVAL_GRANIZO_OCURRE"]
IDS = ["g1", "g2", "h1", "h2", "h3"]  # dengue, malaria, flood, mass movement, windstorm or hail
NAMES = {"g1": "dengue", "g2": "malaria", "h1": "flood", "h2": "mass movement", "h3": "windstorm / hail"}
WEATHER = ["PREC_MEAN", "PREC_MAX_DIA", "DIAS_LLUVIA_FUERTE", "TMED_MEAN", "HSUELO_SUP_MEAN", "HR_MEAN", "VIENTO_MEAN",
           "ALTITUD_CELDA_M", "N_EMERGENCIAS"]
PRIOR = ["Respiratorias", "Digestivas_Hidricas", "N_INUNDACION", "N_MOVIMIENTO_EN_MASA", "N_VENDAVAL", "N_GRANIZADA",
         "N_CRECIENTE_O_CRECIENTE_SUBITA", "N_AVENIDA_TORRENCIAL"]
FIRST_YEAR = 2007
LEADS = (1, 2, 3)


@dataclass
class Panel:
    """t counts months from January 2007 (t=0). Every array starts with the axes (month, municipality)."""
    codes: np.ndarray       # municipality codes, sorted
    dept: np.ndarray        # department of each municipality
    Y: np.ndarray           # (month, municipality, 5 targets)
    population: np.ndarray
    columns: dict           # weather and count columns by name
    peers: np.ndarray       # the municipalities with the most similar climate

    @property
    def n(self):
        return len(self.codes)

    @property
    def months(self):
        return len(self.Y)

    def group_mean(self, values):
        """Average over the municipalities of the same department."""
        return pd.Series(values).groupby(self.dept).transform("mean").values


def march(year):
    """Month number of March, when the forecast is made. April is march(year) + 1."""
    return (year - FIRST_YEAR) * 12 + 2


def climate_peers(columns, dept, count=15):
    """Municipalities with a similar climate. Uses only 2007-2010, so it is fixed before the first training month."""
    M = np.hstack([columns[k][:48].T for k in ("PREC_MEAN", "HR_MEAN", "TMED_MEAN", "HSUELO_SUP_MEAN")])
    M = (M - M.mean(0)) / (M.std(0) + 1e-5)
    dist = cdist(M, M, "sqeuclidean") / M.shape[1] + .3 * (dept[:, None] != dept)
    np.fill_diagonal(dist, np.inf)  # nobody is their own peer
    return np.argsort(dist, axis=1)[:, :count]


def make_panel(d):
    """Turn train.csv (one row per municipality and month) into a Panel. Stops if a row is missing or doubled."""
    d = d.sort_values(["year", "month", "dane_code"])
    assert not d.duplicated(["year", "month", "dane_code"]).any(), "a municipality appears twice in one month"
    codes = d.dane_code.unique()
    n = len(codes)
    assert len(d) % n == 0 and (d.dane_code.values.reshape(-1, n) == codes).all(), "a municipality misses some months"
    time = ((d.year - FIRST_YEAR) * 12 + d.month - 1).values.reshape(-1, n)[:, 0]
    assert (time == np.arange(len(time))).all(), "months must run from January 2007 without a gap"

    def block(name):
        return d[name].to_numpy(float).reshape(-1, n)

    columns = {k: block(k) for k in WEATHER + PRIOR}
    dept = codes.astype(int) // 1000
    return Panel(codes, dept, np.stack([block(k) for k in TARGETS], 2), block("POBLACION_DANE"), columns,
                 climate_peers(columns, dept))


def load_panel(folder):
    """The folder must hold train.csv in the format of the competition."""
    names = ["year", "month", "dane_code", "POBLACION_DANE"] + TARGETS + WEATHER + PRIOR
    return make_panel(pd.read_csv(Path(folder) / "train.csv", usecols=names))
