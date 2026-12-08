"""AR(2) for growth with a choice of error variance, estimated by maximum likelihood.

Variance:  sigma2_t = omega + delta * D_t + alpha * e_{t-1}^2 + beta * sigma2_{t-1}
Errors:    normal, or Student-t when "nu" is one of the estimated terms.
Written by hand because the arch package cannot put a dummy in the variance equation.
"""
import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import gammaln

MEAN = ["c", "phi1", "phi2"]
BOUNDS = {"c": (None, None), "phi1": (None, None), "phi2": (None, None), "omega": (1e-6, None),
          "alpha": (0.0, None), "beta": (0.0, 0.9999), "delta": (None, None), "nu": (2.05, 500.0)}


def _ols(y):
    """AR(2) by OLS: coefficients and errors (used for starting values)."""
    X = np.column_stack([np.ones(len(y) - 2), y[1:-1], y[:-2]])
    b = np.linalg.lstsq(X, y[2:], rcond=None)[0]
    return b, y[2:] - X @ b


def _paths(p, y, D, first):
    """Errors and variances from the third observation on. `first` starts the variance recursion."""
    e = y[2:] - p["c"] - p["phi1"] * y[1:-1] - p["phi2"] * y[:-2]
    s2 = np.empty(len(e))
    lag_e2, lag_s2 = first, first
    for t in range(len(e)):
        s2[t] = max(p["omega"] + p.get("delta", 0) * D[t + 2] + p.get("alpha", 0) * lag_e2 + p.get("beta", 0) * lag_s2, 1e-10)
        lag_e2, lag_s2 = e[t] ** 2, s2[t]
    return e, s2


def _loglik(p, y, D, first):
    """Log likelihood of each quarter."""
    e, s2 = _paths(p, y, D, first)
    if "nu" not in p:
        return -0.5 * (np.log(2 * np.pi) + np.log(s2) + e ** 2 / s2)
    nu = p["nu"]
    return (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2)) - 0.5 * np.log(s2)
            - (nu + 1) / 2 * np.log1p(e ** 2 / (s2 * (nu - 2))))


def _sandwich_se(x, ll):
    """Robust standard errors, A^-1 B A^-1 / T, with numerical derivatives."""
    k, T = len(x), len(ll(x))

    def slopes(th):
        h = 1e-5 * np.maximum(1.0, np.abs(th))
        return np.column_stack([(ll(th + h[j] * np.eye(k)[j]) - ll(th - h[j] * np.eye(k)[j])) / (2 * h[j]) for j in range(k)])

    G = slopes(x)
    H = np.empty((k, k))
    for j in range(k):
        h = 1e-4 * max(1.0, abs(x[j]))
        step = h * np.eye(k)[j]
        H[:, j] = (slopes(x + step).mean(0) - slopes(x - step).mean(0)) / (2 * h)
    A_inv = np.linalg.inv(-0.5 * (H + H.T))
    return np.sqrt(np.diag(A_inv @ (G.T @ G / T) @ A_inv / T))


def fit(y, D, variance_terms):
    """Estimate AR(2) plus the listed variance terms, e.g. ["omega", "delta"]."""
    y, D = np.asarray(y, float), np.asarray(D, float)
    free = MEAN + variance_terms
    b, e = _ols(y)
    w = 0.94 ** np.arange(min(75, len(e)))                      # start of the recursion, as in the arch package
    first = float(np.sum(w * e[:len(w)] ** 2) / w.sum())
    early, late = (e[D[2:] == 0].var(), e[D[2:] == 1].var()) if "delta" in free else (e.var(), e.var())

    def ll(x):
        return _loglik(dict(zip(free, x)), y, D, first)

    cons = []
    if "alpha" in free:
        cons.append({"type": "ineq", "fun": lambda x: 0.9999 - x[free.index("alpha")] - x[free.index("beta")]})
    if "delta" in free:
        cons.append({"type": "ineq", "fun": lambda x: x[free.index("omega")] + x[free.index("delta")] - 1e-4})

    best = None
    for a0, b0 in [(0.05, 0.2), (0.1, 0.8)] if "alpha" in free else [(0.0, 0.0)]:     # several starting points
        start = {"c": b[0], "phi1": b[1], "phi2": b[2], "omega": (1 - a0 - b0) * early,
                 "delta": (1 - a0 - b0) * (late - early), "alpha": a0, "beta": b0, "nu": 20.0}
        r = optimize.minimize(lambda x: -ll(x).sum(), [start[n] for n in free], method="SLSQP",
                              bounds=[BOUNDS[n] for n in free], constraints=cons, options={"maxiter": 2000, "ftol": 1e-12})
        if best is None or r.fun < best.fun:
            best = r
    return {"params": dict(zip(free, best.x)), "se": dict(zip(free, _sandwich_se(best.x, ll))),
            "loglik": -best.fun, "k": len(free), "nobs": len(y) - 2, "first": first}


def paths(model, y, D):
    """Errors and variances of a fitted model over the series y (from its third observation)."""
    return _paths(model["params"], np.asarray(y, float), np.asarray(D, float), model["first"])


def forecast(model, y, D):
    """One-step-ahead mean, sd and 80% interval for each date of y, with parameters held fixed."""
    e, s2 = paths(model, y, D)
    out = pd.DataFrame({"mean": y.values[2:] - e, "sd": np.sqrt(s2)}, index=y.index[2:])
    nu = model["params"].get("nu")
    q = stats.norm.ppf(0.90) if nu is None else stats.t.ppf(0.90, nu) * np.sqrt((nu - 2) / nu)
    out["lo"], out["hi"] = out["mean"] - q * out["sd"], out["mean"] + q * out["sd"]
    return out


def estimates_table(models):
    """One column per model: estimate with its robust standard error in brackets."""
    names = ["c", "phi1", "phi2", "omega", "delta", "alpha", "beta", "nu"]
    return pd.DataFrame({label: [f"{m['params'][n]:.3f} ({m['se'][n]:.3f})" if n in m["params"] else "" for n in names]
                         for label, m in models.items()}, index=names)
