"""U-MIDAS and restricted (exponential Almon) MIDAS, after Foroni, Marcellino and Schumacher (2015).

Target:  quarterly GDP growth g_t. Regressors: lags of g and monthly values up to month m of quarter t.
Every forecast of quarter t is estimated on the quarters up to t-1 only (expanding window).
"""
from itertools import product

import numpy as np
import pandas as pd
from scipy import optimize

MAX_P, MAX_K = 4, 6                       # most lags of GDP growth (quarters) and of the monthly series (months)


class Midas:
    def __init__(self, growth, X, first="1961Q1", last="2019Q4"):
        self.quarters = pd.period_range(first, last, freq="Q")
        self.y = growth.reindex(self.quarters).values
        self.g_lags = np.column_stack([growth.reindex(self.quarters - j).values for j in range(1, MAX_P + 1)])
        self.X = X

    def months(self, series, m, n_lags):
        """Rows: quarters. Columns: the monthly series 0, 1, 2, ... months before month m of the quarter."""
        newest = self.quarters.asfreq("M", how="start") + (m - 1)
        return np.column_stack([self.X[series].reindex(newest - k).values for k in range(n_lags)])

    # ---- unrestricted MIDAS (and the AR benchmark, when series is empty)
    def select(self, series, m, n):
        """OLS on the first n quarters; lags of GDP (p) and of each monthly series (K) chosen by BIC."""
        blocks = [self.months(s, m, MAX_K) for s in series]
        best = None
        for p, K in product(range(0 if series else 1, MAX_P + 1), range(1, MAX_K + 1) if series else [0]):
            Z = np.column_stack([np.ones(len(self.y)), self.g_lags[:, :p]] + [b[:, :K] for b in blocks])
            b = np.linalg.lstsq(Z[:n], self.y[:n], rcond=None)[0]
            e = self.y[:n] - Z[:n] @ b
            bic = n * np.log(e @ e / n) + Z.shape[1] * np.log(n)
            if best is None or bic < best["bic"]:
                best = {"bic": bic, "p": p, "K": K, "b": b, "Z": Z, "sigma": np.sqrt(e @ e / (n - Z.shape[1]))}
        return best

    def recursive(self, series, m, start="2007Q1"):
        """One forecast per quarter from `start`: lags re-selected and coefficients re-estimated each time."""
        first = self.quarters.get_loc(pd.Period(start, "Q"))
        rows = []
        for n in range(first, len(self.quarters)):
            f = self.select(series, m, n)
            rows.append({"forecast": f["Z"][n] @ f["b"], "sigma": f["sigma"], "p": f["p"], "K": f["K"], "constant": f["b"][0]})
        return pd.DataFrame(rows, index=self.quarters[first:])

    def recursive_choice(self, candidates, start="2007Q1"):
        """As above, but the series are re-chosen too: lowest average BIC over m = 1, 2, 3 at each forecast date."""
        first = self.quarters.get_loc(pd.Period(start, "Q"))
        rows = {m: [] for m in range(4)}
        for n in range(first, len(self.quarters)):
            fits = {c: {m: self.select(c, m, n) for m in (1, 2, 3)} for c in candidates}
            chosen = min(candidates, key=lambda c: sum(fits[c][m]["bic"] for m in (1, 2, 3)))
            for m in range(4):
                f = fits[chosen][m] if m else self.select(chosen, 0, n)
                rows[m].append({"forecast": f["Z"][n] @ f["b"], "sigma": f["sigma"], "p": f["p"], "K": f["K"],
                                "series": " + ".join(chosen), "constant": f["b"][0],
                                **{name: f["b"][1 + f["p"] + i * f["K"]:1 + f["p"] + (i + 1) * f["K"]].sum()      # sum over its months
                                   for i, name in enumerate(chosen)}})
        return {m: pd.DataFrame(r, index=self.quarters[first:]) for m, r in rows.items()}

    # ---- restricted MIDAS: exponential Almon weights, one lag of GDP, common factor, non-linear least squares
    def almon_recursive(self, series, m, start="2007Q1", K=MAX_K):
        x = self.months(series, m, K + 3)
        now, before = x[:, :K], x[:, 3:K + 3]                      # this quarter's window and the one a quarter earlier
        g1, j = self.g_lags[:, 0], np.arange(K)

        def weights(t1, t2):
            a = t1 * j + t2 * j ** 2
            w = np.exp(a - a.max())
            return w / w.sum()

        def solve(theta, n):
            """Given the weights and the GDP coefficient, the constant and slope follow by OLS."""
            t1, t2, lam = theta
            z = (now - lam * before) @ weights(t1, t2)
            Z = np.column_stack([np.ones(len(z)), z])
            target = self.y - lam * g1
            b = np.linalg.lstsq(Z[:n], target[:n], rcond=None)[0]
            return b, Z, target

        def residuals(theta, n):
            b, Z, target = solve(theta, n)
            return target[:n] - Z[:n] @ b

        first = self.quarters.get_loc(pd.Period(start, "Q"))
        grid = list(product([-0.5, 0.0, 0.5], [-0.01, -0.1, -0.5, -1.0], [0.0, 0.3]))        # starting values, as in the paper
        rows = []
        for n in range(first, len(self.quarters)):
            start_at = min(grid, key=lambda th: np.sum(residuals(th, n) ** 2))
            theta = optimize.least_squares(residuals, start_at, args=(n,), bounds=([-100, -100, -0.99], [5, 0, 0.99])).x
            b, Z, _ = solve(theta, n)
            lam = theta[2]
            rows.append({"forecast": Z[n] @ b + lam * g1[n], "slope": b[1], "lambda": lam,
                         **{f"w{k}": v for k, v in enumerate(weights(*theta[:2]))}})
        return pd.DataFrame(rows, index=self.quarters[first:])
