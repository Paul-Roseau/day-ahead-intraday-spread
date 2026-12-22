"""Econometric toolbox.

Stage 1 of the thesis (explanatory analysis) and stage 3 (stability):

* OLS with Newey-West or day-clustered covariance, estimated after partialling
  out calendar fixed effects and controls (Frisch-Waugh-Lovell);
* Shapley decomposition of R-squared by group of regressors;
* pass-through by season and block of hours;
* asymmetry (sign split), state dependence and a threshold specification with
  a wild block bootstrap for the sup-F statistic;
* quantile regression (Frisch-Newton interior point) with a kernel/HAC
  sandwich covariance and an optional moving-block bootstrap;
* sub-period, rolling-window and structural-break analysis (Chow-type Wald
  tests at candidate dates, sup-Wald for an unknown date);
* volatility regression on residual load and the flat-load counterfactual.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd
from scipy import stats

from . import config as cfg

FE_FULL = ("hour", "dow", "month")
FE_QR = ("block", "season", "weekend")


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
def dummies(d: pd.DataFrame, cols: tuple) -> np.ndarray:
    if not cols:
        return np.empty((len(d), 0))
    cats = d[list(cols)].astype("category")
    return pd.get_dummies(cats, drop_first=True).to_numpy(dtype=float)


def z_matrix(d: pd.DataFrame, fe: tuple, controls: tuple) -> np.ndarray:
    parts = [np.ones((len(d), 1)), dummies(d, fe)]
    if controls:
        parts.append(d[list(controls)].to_numpy(dtype=float))
    return np.hstack(parts)


def partial_out(m: np.ndarray, z: np.ndarray) -> np.ndarray:
    return m - z @ np.linalg.lstsq(z, m, rcond=None)[0]


def nw_meat(xu: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West (Bartlett) long-run covariance of the score series ``xu``."""
    s = xu.T @ xu
    for lag in range(1, lags + 1):
        g = xu[lag:].T @ xu[:-lag]
        s += (1.0 - lag / (lags + 1.0)) * (g + g.T)
    return s


def cluster_meat(xu: np.ndarray, groups: np.ndarray) -> np.ndarray:
    codes, _ = pd.factorize(groups)
    sums = np.zeros((codes.max() + 1, xu.shape[1]))
    np.add.at(sums, codes, xu)
    return sums.T @ sums


@dataclass
class Fit:
    names: list
    params: np.ndarray
    cov: np.ndarray
    nobs: int
    r2: float            # share of the variance of y explained by the full model
    r2_partial: float    # share of the variance left by controls and fixed effects
    y_sd: float = np.nan

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))

    @property
    def t(self) -> np.ndarray:
        return self.params / self.se

    @property
    def p(self) -> np.ndarray:
        return 2.0 * stats.norm.sf(np.abs(self.t))

    def get(self, name: str) -> tuple:
        i = self.names.index(name)
        return float(self.params[i]), float(self.se[i]), float(self.p[i])

    def wald(self, restrictions: np.ndarray, value: np.ndarray | None = None) -> tuple:
        """Wald test of R b = q. Returns (statistic, degrees of freedom, p-value)."""
        r = np.atleast_2d(np.asarray(restrictions, dtype=float))
        q = np.zeros(r.shape[0]) if value is None else np.asarray(value, dtype=float)
        diff = r @ self.params - q
        stat = float(diff @ np.linalg.solve(r @ self.cov @ r.T, diff))
        return stat, r.shape[0], float(stats.chi2.sf(stat, r.shape[0]))

    def contrast(self, weights: dict) -> tuple:
        """Linear combination of coefficients with its standard error and p-value."""
        w = np.zeros(len(self.names))
        for name, val in weights.items():
            w[self.names.index(name)] = val
        est = float(w @ self.params)
        se = float(np.sqrt(w @ self.cov @ w))
        return est, se, float(2.0 * stats.norm.sf(abs(est / se)))


def ols(df: pd.DataFrame, y: str, x: list, controls: tuple = (), fe: tuple = FE_FULL,
        cov: str = "nw", lags: int = cfg.HAC_LAGS, cluster: str = "day") -> Fit:
    """OLS of ``y`` on ``x`` with controls and fixed effects partialled out.

    ``cov="nw"`` assumes the rows are consecutive hours; use ``cov="cluster"``
    (clusters = delivery days) on samples that are not contiguous in time.
    """
    d = df.dropna(subset=[y, *x, *controls])
    yv = d[y].to_numpy(dtype=float)
    z = z_matrix(d, fe, controls)
    yt, xt = partial_out(yv, z), partial_out(d[list(x)].to_numpy(dtype=float), z)
    xtx_inv = np.linalg.inv(xt.T @ xt)
    b = xtx_inv @ xt.T @ yt
    u = yt - xt @ b
    n, k = len(yv), xt.shape[1] + z.shape[1]
    xu = xt * u[:, None]
    meat = nw_meat(xu, lags) if cov == "nw" else cluster_meat(xu, d[cluster].to_numpy())
    v = xtx_inv @ meat @ xtx_inv * n / (n - k)
    sst = float(((yv - yv.mean()) ** 2).sum())
    return Fit(list(x), b, v, n, 1.0 - float(u @ u) / sst, 1.0 - float(u @ u) / float(yt @ yt),
               float(yv.std()))


def r_squared(y: np.ndarray, x: np.ndarray) -> float:
    u = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    return 1.0 - float(u @ u) / float(((y - y.mean()) ** 2).sum())


def shapley_r2(df: pd.DataFrame, y: str, groups: dict, fe: tuple = FE_FULL) -> pd.Series:
    """Shapley (LMG) decomposition of R-squared across groups of regressors.

    ``groups`` maps a label to a list of columns; the label "Calendar" stands
    for the fixed effects. The shares add up to the R-squared of the full model.
    """
    cols = sorted({c for g in groups.values() for c in g if c != "FE"})
    d = df.dropna(subset=[y, *cols])
    yv = d[y].to_numpy(dtype=float)
    blocks = {name: (dummies(d, fe) if g == ["FE"] else d[g].to_numpy(dtype=float))
              for name, g in groups.items()}
    names, m = list(groups), len(groups)
    const = np.ones((len(d), 1))
    r2 = {(): 0.0}
    for size in range(1, m + 1):
        for subset in combinations(names, size):
            r2[subset] = r_squared(yv, np.hstack([const] + [blocks[s] for s in subset]))
    out = {}
    for g in names:
        others = [n for n in names if n != g]
        val = 0.0
        for size in range(m):
            w = factorial(size) * factorial(m - size - 1) / factorial(m)
            for subset in combinations(others, size):
                with_g = tuple(n for n in names if n in subset or n == g)
                val += w * (r2[with_g] - r2[subset])
        out[g] = val
    return pd.Series(out)


def by_cell(df: pd.DataFrame, y: str, x: list, controls: tuple = (),
            cells: tuple = ("season", "block")) -> pd.DataFrame:
    """Pass-through by cell (season x block of hours), day-clustered standard errors."""
    rows = []
    for key, d in df.groupby(list(cells), observed=True):
        # a regressor without variation in the cell (solar at night) is not identified
        live = [name for name in x if d[name].std() > 0.5 * df[name].std()]
        fit = ols(d, y, live, controls=controls, fe=("dow",), cov="cluster")
        row = dict(zip(cells, key))
        for name in x:
            b, se, p = fit.get(name) if name in live else (np.nan, np.nan, np.nan)
            row.update({name: b, f"{name}_se": se, f"{name}_p": p})
        row["n"] = fit.nobs
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Threshold specification (Hansen, 2000) with a wild block bootstrap
# --------------------------------------------------------------------------
def threshold_test(df: pd.DataFrame, y: str, xvar: str, qvar: str, other: list,
                   controls: tuple = (), fe: tuple = FE_FULL, grid=None,
                   reps: int = cfg.BOOTSTRAP_REPS, seed: int = cfg.SEED) -> dict:
    """Two-regime model: the coefficient on ``xvar`` differs across ``qvar <= gamma``.

    ``gamma`` is estimated by least squares over ``grid`` (quantiles of qvar).
    The sup-F test of "no threshold" is not chi-squared distributed because
    gamma is not identified under the null; its p-value comes from a wild
    bootstrap with Rademacher weights drawn by delivery day.
    """
    d = df.dropna(subset=[y, xvar, qvar, *other, *controls])
    grid = np.arange(0.15, 0.851, 0.01) if grid is None else grid
    cuts = np.quantile(d[qvar], grid)
    z = z_matrix(d, fe, tuple(other) + tuple(controls))
    qz, _ = np.linalg.qr(z)

    def resid(m):
        return m - qz @ (qz.T @ m)

    yv, xv, qv = d[y].to_numpy(float), d[xvar].to_numpy(float), d[qvar].to_numpy(float)
    x0 = resid(xv)
    lows = np.column_stack([resid(xv * (qv <= c)) for c in cuts])      # n x G
    highs = x0[:, None] - lows
    n, k = len(yv), z.shape[1] + 2
    # sufficient statistics of the 2x2 regressions, one per grid point
    a11, a22, a12 = (lows ** 2).sum(0), (highs ** 2).sum(0), (lows * highs).sum(0)
    det = a11 * a22 - a12 ** 2

    def sup_f(yt: np.ndarray):
        ssr0 = float(yt @ yt) - float(x0 @ yt) ** 2 / float(x0 @ x0)
        b1, b2 = lows.T @ yt, highs.T @ yt
        beta_lo = (a22 * b1 - a12 * b2) / det
        beta_hi = (a11 * b2 - a12 * b1) / det
        ssr1 = float(yt @ yt) - (beta_lo * b1 + beta_hi * b2)
        f = (ssr0 - ssr1) / (ssr1 / (n - k))
        j = int(np.argmax(f))
        return float(f[j]), j, float(beta_lo[j]), float(beta_hi[j])

    yt = resid(yv)
    f_obs, j, lo, hi = sup_f(yt)
    # bootstrap under the null of a single regime
    b0 = float(x0 @ yt) / float(x0 @ x0)
    u0 = yt - b0 * x0
    day_codes, _ = pd.factorize(d["day"].to_numpy())
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(reps):
        w = rng.choice((-1.0, 1.0), size=day_codes.max() + 1)[day_codes]
        exceed += sup_f(resid(b0 * x0 + u0 * w))[0] >= f_obs
    return {"gamma_quantile": float(grid[j]), "gamma": float(cuts[j]), "beta_low": lo,
            "beta_high": hi, "sup_f": f_obs, "p_boot": (exceed + 1) / (reps + 1), "nobs": n}


# --------------------------------------------------------------------------
# Quantile regression
# --------------------------------------------------------------------------
def _bound(x: np.ndarray, dx: np.ndarray) -> np.ndarray:
    out = np.full_like(x, 1e20)
    neg = dx < 0
    out[neg] = -x[neg] / dx[neg]
    return out


def rq_fit(x: np.ndarray, y: np.ndarray, tau: float, max_iter: int = 80, tol: float = 1e-7) -> np.ndarray:
    """Quantile regression by the Frisch-Newton interior point method.

    Port of the dual formulation in Portnoy and Koenker (1997): maximise y'a
    subject to X'a = (1 - tau) X'1 and a in [0, 1]^n.
    """
    n = x.shape[0]
    a_mat = x.T                                   # p x n
    c = -y
    upper = np.ones(n)
    xk = np.full(n, 1.0 - tau)
    b_rhs = a_mat @ xk
    s = upper - xk
    yk = np.linalg.lstsq(x, c, rcond=None)[0]
    r = c - yk @ a_mat
    r = r + 0.001 * (r == 0)
    zk = np.where(r > 0, r, 0.0)
    w = zk - r
    scale = max(1.0, float(np.abs(y).sum()))
    gap = float(c @ xk - yk @ b_rhs + w @ upper)
    it = 0
    while gap > tol * scale and it < max_iter:
        it += 1
        q = 1.0 / (zk / xk + w / s)
        r = zk - w
        aq = a_mat * q
        aqa = aq @ a_mat.T
        rhs = aq @ r
        dy = np.linalg.solve(aqa, rhs)
        dx = q * (dy @ a_mat - r)
        ds = -dx
        dz = -zk * (1.0 + dx / xk)
        dw = -w * (1.0 + ds / s)
        fp = min(0.9995 * min(_bound(xk, dx).min(), _bound(s, ds).min()), 1.0)
        fd = min(0.9995 * min(_bound(w, dw).min(), _bound(zk, dz).min()), 1.0)
        if min(fp, fd) < 1.0:
            mu = float(zk @ xk + w @ s)
            g = float((zk + fd * dz) @ (xk + fp * dx) + (w + fd * dw) @ (s + fp * ds))
            mu = mu * (g / mu) ** 3 / (2.0 * n)
            dxdz, dsdw = dx * dz, ds * dw
            xinv, sinv = 1.0 / xk, 1.0 / s
            xi = mu * (xinv - sinv)
            rhs2 = rhs + a_mat @ (q * (dxdz - dsdw - xi))
            dy = np.linalg.solve(aqa, rhs2)
            dx = q * (dy @ a_mat + xi - r - dxdz + dsdw)
            ds = -dx
            dz = mu * xinv - zk - xinv * zk * dx - dxdz
            dw = mu * sinv - w - sinv * w * ds - dsdw
            fp = min(0.9995 * min(_bound(xk, dx).min(), _bound(s, ds).min()), 1.0)
            fd = min(0.9995 * min(_bound(w, dw).min(), _bound(zk, dz).min()), 1.0)
        xk, s = xk + fp * dx, s + fp * ds
        yk, w, zk = yk + fd * dy, w + fd * dw, zk + fd * dz
        gap = float(c @ xk - yk @ b_rhs + w @ upper)
    return -yk


def _sparsity_bandwidth(tau: float, n: int, u: np.ndarray) -> float:
    """Hall-Sheather bandwidth, expressed on the scale of the residuals."""
    z = stats.norm.ppf(tau)
    h = n ** (-1 / 3) * stats.norm.ppf(0.975) ** (2 / 3) * (
        1.5 * stats.norm.pdf(z) ** 2 / (2 * z ** 2 + 1)) ** (1 / 3)
    lo, hi = max(tau - h, 1e-4), min(tau + h, 1 - 1e-4)
    sigma = min(u.std(), (np.quantile(u, 0.75) - np.quantile(u, 0.25)) / 1.34)
    return (stats.norm.ppf(hi) - stats.norm.ppf(lo)) * sigma


def quantreg(df: pd.DataFrame, y: str, x: list, controls: tuple = (), fe: tuple = FE_QR,
             taus: tuple = cfg.QUANTILES, lags: int = cfg.HAC_LAGS) -> dict:
    """Quantile regressions with a kernel/HAC sandwich covariance.

    The covariance is D^-1 S D^-1 with D = sum f_i x_i x_i' (Gaussian kernel
    estimate of the conditional density at the quantile) and S the Newey-West
    long-run covariance of the quantile score (tau - 1{u_i < 0}) x_i.
    """
    d = df.dropna(subset=[y, *x, *controls])
    yv = d[y].to_numpy(dtype=float)
    xm = np.hstack([d[list(x)].to_numpy(dtype=float), z_matrix(d, fe, controls)])
    sd = xm.std(0)
    sd[sd == 0] = 1.0
    xs = xm / sd                                   # scaling improves conditioning
    out = {}
    for tau in taus:
        b = rq_fit(xs, yv, tau)
        u = yv - xs @ b
        h = _sparsity_bandwidth(tau, len(yv), u)
        f = stats.norm.pdf(u / h) / h
        d_inv = np.linalg.inv((xs * f[:, None]).T @ xs)
        score = xs * (tau - (u < 0))[:, None]
        v = d_inv @ nw_meat(score, lags) @ d_inv
        k = len(x)
        out[tau] = Fit(list(x), (b / sd)[:k], (v / np.outer(sd, sd))[:k, :k], len(yv),
                       np.nan, np.nan)
    return out


def quantreg_block_bootstrap(df: pd.DataFrame, y: str, x: list, controls: tuple = (),
                             fe: tuple = FE_QR, taus: tuple = (0.05, 0.5, 0.95),
                             reps: int = 100, seed: int = cfg.SEED) -> dict:
    """Moving-block bootstrap (blocks = delivery days) for quantile-regression SEs."""
    d = df.dropna(subset=[y, *x, *controls])
    yv = d[y].to_numpy(dtype=float)
    xm = np.hstack([d[list(x)].to_numpy(dtype=float), z_matrix(d, fe, controls)])
    sd = xm.std(0)
    sd[sd == 0] = 1.0
    xs = xm / sd
    codes, _ = pd.factorize(d["day"].to_numpy())
    order = np.argsort(codes, kind="stable")
    starts = np.searchsorted(codes[order], np.arange(codes.max() + 2))
    rng = np.random.default_rng(seed)
    k = len(x)
    draws = {tau: [] for tau in taus}
    for _ in range(reps):
        pick = rng.integers(0, codes.max() + 1, codes.max() + 1)
        rows = np.concatenate([order[starts[j]:starts[j + 1]] for j in pick])
        for tau in taus:
            draws[tau].append((rq_fit(xs[rows], yv[rows], tau) / sd)[:k])
    return {tau: pd.Series(np.std(np.array(v), axis=0, ddof=1), index=x) for tau, v in draws.items()}


# --------------------------------------------------------------------------
# Stability: rolling windows and structural breaks
# --------------------------------------------------------------------------
def rolling(df: pd.DataFrame, y: str, x: list, controls: tuple = (), fe: tuple = FE_FULL,
            months: int = cfg.ROLLING_WINDOW_MONTHS) -> pd.DataFrame:
    """Coefficients and partial R-squared on trailing windows of ``months`` months."""
    days = pd.DatetimeIndex(df["day"])
    ends = pd.date_range(days.min() + pd.DateOffset(months=months), days.max() + pd.Timedelta(days=1),
                         freq="MS")
    rows = []
    for end in ends:
        d = df[(days >= end - pd.DateOffset(months=months)) & (days < end)]
        fit = ols(d, y, x, controls=controls, fe=fe)
        row = {"end": end, "r2_partial": fit.r2_partial, "n": fit.nobs}
        for name in x:
            b, se, _ = fit.get(name)
            row.update({name: b, f"{name}_se": se})
        rows.append(row)
    return pd.DataFrame(rows).set_index("end")


def _break_fit(d: pd.DataFrame, y: str, x: list, controls: tuple, fe: tuple, date: pd.Timestamp) -> tuple:
    d = d.copy()
    post = (pd.DatetimeIndex(d["day"]) >= date).astype(float)
    inter = []
    for name in x:
        d[f"{name}_post"] = d[name] * post
        inter.append(f"{name}_post")
    d["post"] = post
    fit = ols(d, y, list(x) + inter, controls=tuple(controls) + ("post",), fe=fe)
    r = np.zeros((len(x), 2 * len(x)))
    r[np.arange(len(x)), len(x) + np.arange(len(x))] = 1.0
    return fit, fit.wald(r)


def break_tests(df: pd.DataFrame, y: str, x: list, controls: tuple = (), fe: tuple = FE_FULL,
                dates: dict = cfg.CANDIDATE_BREAKS, window_months: int = 12) -> pd.DataFrame:
    """Wald tests of equal pass-through before and after each candidate date.

    Each test uses the ``window_months`` on either side of the date (less if the
    sample ends earlier) so that it is not contaminated by other breaks.
    """
    days = pd.DatetimeIndex(df["day"])
    rows = []
    for date, label in dates.items():
        t0 = pd.Timestamp(date)
        d = df[(days >= t0 - pd.DateOffset(months=window_months)) &
               (days < t0 + pd.DateOffset(months=window_months))]
        after = int((pd.DatetimeIndex(d["day"]) >= t0).sum())
        if after < 24 * 60 or len(d) - after < 24 * 60:
            continue
        fit, (stat, dof, p) = _break_fit(d, y, x, controls, fe, t0)
        row = {"date": t0, "event": label, "wald": stat, "df": dof, "p": p,
               "months_after": round(after / 24 / 30.4, 1)}
        for name in x:
            b0, _, _ = fit.get(name)
            db, se, pp = fit.get(f"{name}_post")
            row.update({f"{name}_before": b0, f"{name}_change": db, f"{name}_change_se": se,
                        f"{name}_change_p": pp})
        rows.append(row)
    return pd.DataFrame(rows)


def sup_wald(df: pd.DataFrame, y: str, x: list, controls: tuple = (), fe: tuple = FE_FULL,
             trim: float = 0.15, nsim: int = 20000, seed: int = cfg.SEED) -> dict:
    """Andrews (1993) sup-Wald test for one break at an unknown date.

    Candidate dates are the first days of the months inside the trimmed sample.
    The p-value is obtained by simulating the limiting distribution (supremum of
    a normalised squared tied-down Bessel process of order len(x)) on the same
    grid of sample fractions.
    """
    days = pd.DatetimeIndex(df["day"])
    n_days = (days.max() - days.min()).days + 1
    lo = days.min() + pd.Timedelta(days=int(trim * n_days))
    hi = days.min() + pd.Timedelta(days=int((1 - trim) * n_days))
    cands = pd.date_range(lo, hi, freq="MS")
    stats_ = [(_break_fit(df, y, x, controls, fe, c)[1][0]) for c in cands]
    j = int(np.argmax(stats_))
    fracs = np.array([(c - days.min()).days / n_days for c in cands])
    return {"date": cands[j], "sup_wald": float(stats_[j]),
            "p": sup_wald_pvalue(float(stats_[j]), len(x), fracs, nsim, seed),
            "path": pd.Series(stats_, index=cands)}


def sup_wald_pvalue(stat: float, p: int, fracs: np.ndarray, nsim: int = 20000,
                    seed: int = cfg.SEED, steps: int = 1000) -> float:
    rng = np.random.default_rng(seed)
    at = np.clip(np.round(fracs * steps).astype(int), 1, steps - 1)
    lam = at / steps
    exceed = 0
    for start in range(0, nsim, 2000):
        m = min(2000, nsim - start)
        w = rng.standard_normal((m, steps, p)).cumsum(axis=1) / np.sqrt(steps)
        bridge = w[:, at - 1, :] - lam[None, :, None] * w[:, -1:, :]
        q = (bridge ** 2).sum(axis=2) / (lam * (1 - lam))[None, :]
        exceed += int((q.max(axis=1) >= stat).sum())
    return (exceed + 1) / (nsim + 1)


# --------------------------------------------------------------------------
# Volatility, residual load and large flat loads
# --------------------------------------------------------------------------
def volatility(df: pd.DataFrame, y: str = "abs_s_rel") -> Fit:
    """Absolute relative spread on the level and curvature of forecast residual load."""
    d = df.copy()
    d["abs_s_rel"] = d["s_rel"].abs()
    d["rl_da_sq"] = d["rl_da"] ** 2
    return ols(d, y, ["rl_da", "rl_da_sq", "abs_ramp"], fe=FE_FULL)


def flat_load_effect(fit: Fit, df: pd.DataFrame, blocks_gw: tuple) -> pd.DataFrame:
    """Change in the mean absolute spread if a flat load of ``x`` GW is added in every hour.

    Partial-equilibrium reading of the volatility regression: residual load
    shifts up by x GW and nothing else changes. Evaluated on the rows of
    ``df`` (the last twelve months of the sample in the thesis), for all hours
    and separately for the hours in the bottom and top deciles of residual load.
    """
    d = df.dropna(subset=["rl_da", "s_rel", "pref"])
    lo, hi = d["rl_da"].quantile(0.10), d["rl_da"].quantile(0.90)
    subsets = {"all": d, "surplus": d[d["rl_da"] <= lo], "tight": d[d["rl_da"] >= hi]}
    rows = []
    for x in blocks_gw:
        row = {"block_gw": x, "share_of_load": x / float(d["load_DA"].mean())}
        for name, sub in subsets.items():
            rl = sub["rl_da"].to_numpy()
            est, se, p = fit.contrast({"rl_da": x, "rl_da_sq": float(np.mean(2 * rl * x + x ** 2))})
            base = float(sub["s_rel"].abs().mean())
            row.update({f"{name}_pp": est, f"{name}_se": se, f"{name}_p": p,
                        f"{name}_pct": 100.0 * est / base,
                        f"{name}_eur": est / 100.0 * float(sub["pref"].mean())})
        rows.append(row)
    return pd.DataFrame(rows)


def binned_volatility(df: pd.DataFrame, bins: int = 20) -> pd.DataFrame:
    """Mean absolute relative spread by quantile bin of forecast residual load."""
    d = df.dropna(subset=["rl_da", "s_rel"])
    q = pd.qcut(d["rl_da"], bins, labels=False, duplicates="drop")
    g = d.assign(abs_s_rel=d["s_rel"].abs()).groupby(q)
    return pd.DataFrame({"rl_da": g["rl_da"].mean(), "abs_s_rel": g["abs_s_rel"].mean(),
                         "n": g.size()})


# --------------------------------------------------------------------------
# Descriptive statistics
# --------------------------------------------------------------------------
def describe(df: pd.DataFrame, cols: dict) -> pd.DataFrame:
    rows = {}
    for col, label in cols.items():
        s = df[col].dropna()
        rows[label] = {"N": len(s), "Mean": s.mean(), "SD": s.std(), "P1": s.quantile(0.01),
                       "P25": s.quantile(0.25), "Median": s.median(), "P75": s.quantile(0.75),
                       "P99": s.quantile(0.99), "Skew": s.skew(), "Kurt": s.kurt() + 3.0,
                       "AC1": s.autocorr(1), "AC24": s.autocorr(24)}
    return pd.DataFrame(rows).T
