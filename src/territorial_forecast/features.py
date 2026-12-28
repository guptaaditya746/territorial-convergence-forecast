"""Describe every municipality at month t. Every slice ends at t, so nothing from the future can enter."""
import warnings

import numpy as np
import pandas as pd

from .data import FIRST_YEAR, PRIOR, WEATHER


def wednesdays(t):
    """Number of Wednesdays in month t: how many weekly reports the month holds (4 or 5)."""
    date = pd.Timestamp(FIRST_YEAR + t // 12, t % 12 + 1, 1)
    return len(pd.date_range(date, date + pd.offsets.MonthEnd(0), freq="W-WED"))


def snapshot(panel, t, h, j, Y=None):
    """Feature table for target j: known at the end of month t, meant for month t+h. One row per municipality."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")  # December 2024 has no health data at all
        return _snapshot(panel, t, h, j, panel.Y if Y is None else Y)


def _snapshot(panel, t, h, j, Y):
    n, nn, group_mean = panel.n, panel.peers, panel.group_mean
    weather = {k: panel.columns[k] for k in WEATHER}
    prior = {k: panel.columns[k] for k in PRIOR}
    a = Y[:t+1, :, j]  # the past of this target, and nothing else
    if j < 2:
        a = np.log1p(a)
    F = {"lead": np.full(n, h), "month": np.full(n, (t+h) % 12 + 1), "dept": panel.dept}

    # 1. Own history: last months, averages, the usual level of the target month
    hist = a[(t+h) % 12::12]
    for k in [0, 1, 2, 3, 5, 11, 12]:
        F["lag"+str(k)] = a[-1-k]
    F["prior_target_month"] = a[-13+h]
    for w in [3, 6, 12, 24, 60, 180]:
        F["avg"+str(w)] = np.nanmean(a[-w:], 0)
    F["season"] = np.nanmean(hist, 0)
    F["recentseason"] = np.nanmean(hist[-5:], 0)
    F["sd"] = np.nanstd(a[-36:], 0)
    F["peak"] = np.nanmax(a[-12:], 0)
    F["trend"] = a[-1] - F["avg12"]
    F["delta"] = a[-1] - a[-2]
    F["season_change"] = F["season"] - np.nanmean(a[t % 12::12], 0)

    # 2. The department, the other targets, the weather
    for k in ["lag0", "avg3", "avg12", "trend", "season_change", "delta"]:
        F["dept_"+k] = group_mean(F[k])
    for q in range(5):
        if q != j:
            F["other"+str(q)] = np.nanmean(Y[t-35:t+1, :, q], 0)
    for k, W in weather.items():
        F[k] = W[t]
        if k != "ALTITUD_CELDA_M":
            F[k+"_3"] = W[t-2:t+1].mean(0)
            F[k+"_annual"] = W[t-35:t+1].mean(0)
            F[k+"_future_normal"] = W[(t+h) % 12:t+1:12].mean(0)  # past years only: the usual weather of the target month

    # 3. Calendar and longer trends
    F["weeks_issue"] = np.full(n, wednesdays(t))
    F["weeks_target"] = np.full(n, wednesdays(t+h))
    F["spring"] = np.full(n, t % 12 == 2)
    F["active"] = np.nanmean(np.where(np.isnan(a[-60:]), np.nan, a[-60:] > 0), 0)  # a missing month is not a zero month
    F["recency"] = np.where((a > 0).any(0), np.argmax(a[::-1] > 0, axis=0), 240)
    F["peak60"] = np.nanmax(a[-60:], 0)
    F["quarter_signal"] = F["avg3"] - F["avg12"]
    F["baseline_shift"] = F["avg12"] - F["avg60"]
    for k in ["avg60", "season", "quarter_signal", "baseline_shift", "active"]:
        F["regional_"+k] = group_mean(F[k])
    for key in ["PREC_MEAN", "TMED_MEAN", "HSUELO_SUP_MEAN", "HR_MEAN"]:
        M = weather[key]
        F[key+"_anom"] = M[t] - M[t % 12:t+1:12].mean(0)
        F[key+"_change"] = F[key+"_future_normal"] - M[t % 12:t+1:12].mean(0)

    # 4. Rare events: mix the seasonal rate with the overall rate, so one event does not dominate
    if j >= 2:
        near = np.concatenate([a[m:t+1:12] for m in [(t+h+i) % 12 for i in [-1, 0, 1]]])
        F["smooth"] = (near.sum(0) + 6*F["avg60"]) / (len(near) + 6)
        F["dept_smooth"] = group_mean(F["smooth"])
        F["adjust"] = F["smooth"] - F["avg60"]

    # 5. Municipalities with a similar climate
    for k in ["lag0", "avg3", "avg12", "avg60", "trend", "season_change", "delta"]:
        F["peer_"+k] = np.nanmean(F[k][nn], 1)
    for k, M in prior.items():
        F[k+"_level"] = np.nanmean(M[t-35:t+1], 0)
    if j < 2:
        F["seen"] = np.log1p(np.nanmean(Y[t-11:t+1, :, j], 0))
        F["season_log"] = np.log1p(np.nanmean(Y[(t+h) % 12:t+1:12, :, j], 0))
        F["change_3"] = F["avg3"] - np.nanmean(a[-6:-3], 0)
        F["relative"] = a[-1] - F["peer_lag0"]
        F["prop"] = np.nanmean(a[-3:], 0) - np.nanmean(a[-15:-12], 0)
        F["peer_prop"] = np.nanmean(F["prop"][nn], 1)
    else:
        F["annual_rate"] = a.mean(0)
        F["annual_neighbor"] = F["annual_rate"][nn].mean(1)
        F["expected"] = F["annual_rate"] * (.02 + F["dept_smooth"]) / (.02 + group_mean(F["annual_rate"]))
        F["all_disasters"] = Y[:t+1, :, 2:].sum(2).mean(0)
        F["peer_prior"] = F["smooth"][nn].mean(1)
        F["region_activity"] = group_mean(F["annual_rate"])
        F["recent_peer"] = F["peer_avg3"] - F["peer_avg60"]
    return pd.DataFrame(F).astype("float32")


def outbreak_features(panel, x, t, j, Y):
    """Extra disease features of the weekly trial: is a wave starting, here or in similar places?"""
    a, nn = np.log1p(Y[t-11:t+1, :, j]), panel.peers
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        x["accel"] = a[-1] - 2*a[-2] + a[-3]
        x["since_peak"] = np.argmax(np.nan_to_num(a[::-1], nan=-1), axis=0)
        x["drop"] = a[-1] - np.nanmax(a, 0)
        x["wave6"] = np.nanmean(a[-3:], 0) - np.nanmean(a[-9:-3], 0)
        x["peers_rising"] = np.mean((a[-1] > a[-2])[nn], 1)
        x["local_slope"] = np.nanmean((a[-1] - a[-3])[nn], 1)
        x["widespread"] = panel.group_mean((a[-1] > a[-2]).astype(float))
    return x


def wetness_features(panel, x, t, j):
    """Extra disaster features of the ranking trial: is it wetter than usual, here and in similar places?"""
    Y, nn = panel.Y, panel.peers
    for k in ["PREC_MEAN", "PREC_MAX_DIA", "DIAS_LLUVIA_FUERTE", "HSUELO_SUP_MEAN", "VIENTO_MEAN"]:
        M = panel.columns[k]
        past = np.array([M[q-2:q+1].mean(0) for q in range(t-12, 1, -12)])  # the same three months in earlier years
        z = (M[t-2:t+1].mean(0) - past.mean(0)) / (past.std(0) + .001)
        x[k+"_wet"] = z.clip(-5, 5)
        x[k+"_zone"] = np.nanmean(z.clip(-5, 5)[nn], 1)
    x["saturation"] = x.PREC_MEAN_wet * x.HSUELO_SUP_MEAN_wet
    x["exposed"] = x.smooth * x.PREC_MEAN_future_normal
    x["cross_event"] = Y[t-2:t+1, :, 2:].sum((0, 2))
    x["cluster"] = np.mean(x.cross_event.values[nn] > 0, 1)
    x["prior_events"] = np.sum(Y[t-11:t+1, :, j], 0)
    return x
