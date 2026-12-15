"""Shared paths, data and forecast-evaluation tools for all the notebooks (the equivalent of source() in R)."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.special import xlogy

# ---- paths: the repository is the folder above notebooks/
ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, TAB = ROOT / "data" / "EC306_2026.xlsx", ROOT / "figures", ROOT / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)
plt.rcParams.update({"savefig.dpi": 200, "font.size": 9})


# ---- data
def _load(sheet, freq):
    df = pd.read_excel(DATA, sheet_name=sheet, index_col=0, parse_dates=True)
    df.index = df.index.to_period(freq)
    return df


monthly = _load("Monthly", "M")
quarterly = _load("Quarterly", "Q")
log_gdp = np.log(quarterly["GDPC1"])
growth = (400 * log_gdp.diff()).dropna()                  # annualised quarterly real GDP growth, %

CRISIS = pd.period_range("2008Q1", "2009Q2", freq="Q")
CRISIS_SPAN = (pd.Timestamp("2008-01-01"), pd.Timestamp("2009-06-30"))
Z80 = stats.norm.ppf(0.90)                                # half-width of an 80% normal interval, in sds


# ---- forecast evaluation
def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def long_run_var(x, lags=0):
    """Variance of x with Bartlett-weighted autocovariances (lags = 0: no correction)."""
    c = np.asarray(x) - np.mean(x)
    return np.mean(c ** 2) + 2 * sum((1 - k / (lags + 1)) * np.mean(c[k:] * c[:-k]) for k in range(1, lags + 1))


def dm_p(d, lags=0, one_sided=False):
    """Diebold-Mariano p-value for one-step loss differences d, with the Harvey-Leybourne-Newbold factor."""
    n = len(d)
    stat = np.mean(d) / np.sqrt(long_run_var(d, lags) / n) * np.sqrt((n - 1) / n)
    return float(stats.t.sf(stat, n - 1) if one_sided else 2 * stats.t.sf(abs(stat), n - 1))


def interval_score(lo, hi, y):
    """Score of an 80% interval: width plus 10 times the distance of a miss. Lower is better."""
    return (hi - lo) + 10 * np.maximum(lo - y, 0) + 10 * np.maximum(y - hi, 0)


def evaluate_interval(y, lo, hi):
    """Coverage, Kupiec and Christoffersen tests and the score (interval score / 20 = mean pinball loss)."""
    below, above = np.asarray(y < lo), np.asarray(y > hi)
    hit = (below | above).astype(int)
    n, x = len(hit), hit.sum()
    uc = -2 * (xlogy(n - x, 0.8) + xlogy(x, 0.2) - xlogy(n - x, 1 - x / n) - xlogy(x, x / n))
    c = np.array([[np.sum((hit[:-1] == i) & (hit[1:] == j)) for j in (0, 1)] for i in (0, 1)])
    pi, trans = c[:, 1].sum() / c.sum(), c / c.sum(axis=1, keepdims=True)
    ind = -2 * (xlogy(c[:, 0].sum(), 1 - pi) + xlogy(c[:, 1].sum(), pi) - xlogy(c, trans).sum())
    loss = np.asarray(interval_score(lo, hi, y)) / 20
    row = {"misses": int(x), "below": int(below.sum()), "above": int(above.sum()), "coverage": 1 - x / n,
           "mean_width": float(np.mean(hi - lo)), "score": float(loss.mean()), "p_kupiec": stats.chi2.sf(uc, 1),
           "p_exact_binomial": stats.binomtest(int(x), n, 0.2).pvalue, "p_independence": stats.chi2.sf(ind, 1),
           "p_joint": stats.chi2.sf(uc + ind, 2)}
    return row, hit, loss


def variance_break(e, trim=0.15):
    """sup-LR test for one break in the variance of e (a pandas Series). Returns the first date after the break, sup-LR, 5% value."""
    e, n = e.dropna(), len(e.dropna())
    t = np.arange(int(trim * n), int((1 - trim) * n) + 1)                       # middle 70% of dates
    lr = [n * np.log(np.mean(e ** 2)) - k * np.log(np.mean(e.iloc[:k] ** 2)) - (n - k) * np.log(np.mean(e.iloc[k:] ** 2)) for k in t]
    return e.index[t[int(np.argmax(lr))]], max(lr), 8.85                         # 5% critical value, 1 restriction, 15% trimming
