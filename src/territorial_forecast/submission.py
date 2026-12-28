"""Write forecasts in the format of the competition, after checking them."""
import numpy as np
import pandas as pd

from .data import IDS, LEADS


def make_submission(panel, forecasts, year, sample):
    """sample = sample_submission.csv. Every row must get exactly one valid number."""
    frames = [pd.DataFrame(forecasts[year, h], index=pd.MultiIndex.from_product([[h], panel.codes]), columns=IDS) for h in LEADS]
    z = pd.concat(frames).stack().rename("prediction").reset_index()
    z.columns = ["lead_months", "dane_code", "target_id", "prediction"]
    f = sample.drop(columns="prediction").merge(z, how="left", validate="1:1", on=["lead_months", "dane_code", "target_id"])
    assert len(f) == panel.n * 15 and f.row_id.is_unique, "wrong number of rows"
    assert np.isfinite(f.prediction).all() and f.prediction.min() >= 0, "a forecast is missing or negative"
    assert f.loc[f.target_id.str.startswith("h"), "prediction"].max() <= 1, "a probability is above 1"
    return f[["row_id", "prediction"]]
