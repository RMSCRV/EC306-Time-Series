"""Machinery for Q1: model search, two-step forecasts, the backtest and the figure."""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA

START = "1983-12"                                   # one month before 1984, so that the first change exists


def fit(series, p, q):
    """ARIMA(p,1,q), no constant, by maximum likelihood."""
    return ARIMA(series, order=(p, 1, q), trend="n").fit(method_kwargs={"maxiter": 2000})


def ljung_box(res, lags):
    k = len(res.params) - 1                         # AR and MA parameters (sigma2 excluded)
    if lags <= k:
        return np.nan
    return float(acorr_ljungbox(res.resid.iloc[1:], lags=[lags], model_df=k)["lb_pvalue"].iloc[0])


def grid_search(series):
    """All ARIMA(p,1,q) with p, q up to 4. Returns the table and the fitted models."""
    rows, models = [], {}
    for p in range(5):
        for q in range(5):
            res = fit(series, p, q)
            roots = np.r_[np.abs(res.arroots), np.abs(res.maroots)]
            ok = bool(res.mle_retvals["converged"]) and (len(roots) == 0 or roots.min() > 1.01)
            rows.append({"p": p, "q": q, "BIC": res.bic, "Ljung-Box p (12)": ljung_box(res, 12),
                         "Ljung-Box p (24)": ljung_box(res, 24), "admissible": ok})
            models[(p, q)] = res
    return pd.DataFrame(rows), models


def choose(table):
    """Lowest BIC among admissible models whose residuals pass Ljung-Box at 12 lags."""
    passing = table[table.admissible & (table["Ljung-Box p (12)"] > 0.05)].sort_values("BIC")
    return (int(passing.iloc[0].p), int(passing.iloc[0].q)), passing


def two_step(res, series):
    """Fixed parameters applied to `series`: the filtered model, and the forecast and its sd one and two months on."""
    full = res.apply(series.loc[START:], refit=False)
    f = full.get_forecast(2)
    return full, f.predicted_mean.values, np.sqrt(f.var_pred_mean.values)


def backtest(res, u, first, last, rw_from, rw_to, z, detail=False):
    """Two-month-ahead forecasts of a fixed model and of 'no change', with 80% ranges."""
    q_rw = np.quantile(u.loc[rw_from:rw_to].diff(2).dropna(), [0.10, 0.90])
    rows = []
    for t in pd.period_range(first, last, freq="M"):
        o = t - 2
        if np.isnan(u.loc[t]) or np.isnan(u.loc[o]):
            continue
        _, mean, sd = two_step(res, u.loc[:o])
        rows.append({"method": "ARIMA", "outcome": u.loc[t], "lo": mean[1] - z * sd[1], "point": mean[1], "hi": mean[1] + z * sd[1]})
        rows.append({"method": "No change", "outcome": u.loc[t], "lo": u.loc[o] + q_rw[0], "point": u.loc[o], "hi": u.loc[o] + q_rw[1]})
    bt = pd.DataFrame(rows)
    e = bt.outcome - bt.point
    bt = bt.assign(sq=e ** 2, abs=e.abs(), width=bt.hi - bt.lo,
                   inside=(bt.lo - 1e-9 <= bt.outcome) & (bt.outcome <= bt.hi + 1e-9))
    g = bt.groupby("method", sort=False)
    if detail:
        return bt                                   # every forecast, for the coverage tests
    return pd.DataFrame({"forecasts": g.size(), "RMSE": np.sqrt(g.sq.mean()), "MAE": g["abs"].mean(),
                         "coverage": g.inside.mean(), "width": g.width.mean()})


def figure(u, forms, target, model=None, actual=None, path=None, history=True):
    """History from 1960 (optional) and a zoom from 2025 with the forecasts: dot = 50% level, bar = 10% to 90%."""
    if history:
        fig, (left, ax) = plt.subplots(1, 2, figsize=(7.5, 3.0), gridspec_kw={"width_ratios": [1.3, 1]})
        s = u.loc["1960-01":]
        left.plot(s.index.to_timestamp(), s.values, lw=0.9)
        left.set_title("Unemployment rate (%), 1960m1-2026m9")
    else:
        fig, ax = plt.subplots(figsize=(5, 3.2))
    r = u.loc["2025-01":]
    ax.plot(r.index.to_timestamp(), r.values, color="black", marker=".", lw=1, label="Data")
    x, gap = target.to_timestamp(), pd.Timedelta(days=8)
    bars = [(x - gap if model else x, forms, "C1", "Mine 10/50/90%: {:.1f} / {:.1f} / {:.1f}")]
    if model:
        bars.append((x + gap, model, "C0", "ARIMA 10/50/90%: {:.2f} / {:.2f} / {:.2f}"))
    for where, f, color, label in bars:
        ax.errorbar(where, f["q50"], yerr=[[f["q50"] - f["q10"]], [f["q90"] - f["q50"]]], fmt="o", ms=4, capsize=4,
                    color=color, label=label.format(f["q10"], f["q50"], f["q90"]))
    if actual is not None:
        ax.hlines(actual, x - 4 * gap, x + 4 * gap, colors="black", linestyles=":", label=f"November outcome: {actual}")
    ax.set_title("November 2026 forecast (%)")
    ax.set_ylim(3.75, 5.15)
    ax.set_xlim(pd.Timestamp("2024-12-01"), pd.Timestamp("2027-01-01"))
    ax.set_xticks([pd.Timestamp(d) for d in ["2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01", "2026-11-01"]])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    plt.show()
