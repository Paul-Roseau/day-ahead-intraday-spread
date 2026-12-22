"""The estimators agree with reference implementations and with known answers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from daid import models as md


@pytest.fixture(scope="module")
def frame():
    """Hourly frame with serially correlated, heteroskedastic errors and calendar effects."""
    rng = np.random.default_rng(11)
    n = 24 * 250
    idx = pd.date_range("2022-01-01", periods=n, freq="h", tz="UTC")
    x1, x2, c1 = rng.standard_normal(n), rng.standard_normal(n), rng.standard_normal(n)
    e = np.zeros(n)
    shocks = rng.standard_normal(n) * (1.0 + 0.5 * np.abs(x1))
    for t in range(1, n):
        e[t] = 0.6 * e[t - 1] + shocks[t]
    hour, dow = idx.hour.to_numpy(), idx.dayofweek.to_numpy()
    y = 1.0 - 2.0 * x1 + 0.5 * x2 + 0.8 * c1 + 0.3 * np.sin(hour / 24 * 2 * np.pi) + 0.2 * (dow >= 5) + e
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "c1": c1, "hour": hour, "dow": dow,
                         "day": idx.normalize().tz_localize(None)}, index=idx)


def _full_design(d):
    dums = pd.get_dummies(d[["hour", "dow"]].astype("category"), drop_first=True).to_numpy(float)
    return np.hstack([d[["x1", "x2"]].to_numpy(), np.ones((len(d), 1)), dums, d[["c1"]].to_numpy()])


def test_ols_newey_west_matches_statsmodels(frame):
    fit = md.ols(frame, "y", ["x1", "x2"], controls=("c1",), fe=("hour", "dow"), cov="nw", lags=24)
    ref = sm.OLS(frame["y"].to_numpy(), _full_design(frame)).fit(
        cov_type="HAC", cov_kwds={"maxlags": 24, "use_correction": True})
    assert np.allclose(fit.params, ref.params[:2], rtol=1e-9, atol=1e-10)
    assert np.allclose(fit.se, ref.bse[:2], rtol=1e-8)
    assert fit.r2 == pytest.approx(ref.rsquared, abs=1e-10)
    assert fit.nobs == len(frame)


def test_ols_cluster_matches_statsmodels(frame):
    fit = md.ols(frame, "y", ["x1", "x2"], controls=("c1",), fe=("hour", "dow"), cov="cluster", cluster="day")
    x = _full_design(frame)
    groups = pd.factorize(frame["day"])[0]
    ref = sm.OLS(frame["y"].to_numpy(), x).fit(
        cov_type="cluster", cov_kwds={"groups": groups, "use_correction": False})
    n, k = x.shape
    # same sandwich; the package applies the factor n / (n - k) and no G / (G - 1) term
    assert np.allclose(fit.se, ref.bse[:2] * np.sqrt(n / (n - k)), rtol=1e-8)


def test_partial_r2_is_the_share_of_what_controls_leave_unexplained(frame):
    fit = md.ols(frame, "y", ["x1", "x2"], controls=("c1",), fe=("hour", "dow"))
    restricted = md.ols(frame, "y", ["c1"], fe=("hour", "dow"))
    expected = (fit.r2 - restricted.r2) / (1.0 - restricted.r2)
    assert fit.r2_partial == pytest.approx(expected, abs=1e-10)


def test_wald_and_contrast_agree_with_direct_calculation(frame):
    fit = md.ols(frame, "y", ["x1", "x2"], fe=("hour",))
    stat, dof, p = fit.wald(np.array([[1.0, 0.0]]))
    assert dof == 1 and stat == pytest.approx(fit.t[0] ** 2)
    assert p == pytest.approx(fit.p[0])
    est, se, _ = fit.contrast({"x1": 1.0, "x2": 1.0})
    assert est == pytest.approx(fit.params.sum())
    assert se == pytest.approx(np.sqrt(fit.cov.sum()))
    # the true coefficients are not rejected, a wrong value is
    assert fit.wald(np.eye(2), value=np.array([-2.0, 0.5]))[2] > 0.01
    assert fit.wald(np.eye(2), value=np.array([-1.0, 0.5]))[2] < 1e-6


def test_missing_rows_are_dropped_consistently(frame):
    d = frame.copy()
    d.loc[d.index[::50], "x2"] = np.nan
    fit = md.ols(d, "y", ["x1", "x2"], fe=("hour",), cov="cluster")
    assert fit.nobs == d["x2"].notna().sum()


@pytest.mark.parametrize("tau", [0.05, 0.25, 0.5, 0.9])
def test_quantile_regression_matches_statsmodels(tau):
    rng = np.random.default_rng(5)
    n = 4000
    x = np.column_stack([np.ones(n), rng.standard_normal(n), rng.uniform(0, 2, n)])
    y = 1.0 + 2.0 * x[:, 1] - x[:, 2] + (0.5 + 0.8 * x[:, 2]) * rng.standard_t(4, n)
    mine = md.rq_fit(x, y, tau)
    ref = sm.QuantReg(y, x).fit(q=tau, max_iter=5000, p_tol=1e-10).params

    def check_loss(b):
        u = y - x @ b
        return float(np.sum(u * (tau - (u < 0))))

    assert check_loss(mine) <= check_loss(ref) * (1 + 1e-7)        # at least as good an optimum
    assert np.allclose(mine, ref, atol=5e-3)


def test_quantile_regression_recovers_a_location_scale_model():
    rng = np.random.default_rng(8)
    n = 24 * 400
    idx = pd.date_range("2022-01-01", periods=n, freq="h", tz="UTC")
    x = rng.standard_normal(n)
    scale = rng.uniform(0.5, 1.5, n)
    d = pd.DataFrame({"x": x, "s": scale, "y": 1.0 + 2.0 * x + scale * rng.standard_normal(n),
                      "block": idx.hour // 6, "season": idx.month % 12 // 3,
                      "weekend": (idx.dayofweek >= 5).astype(int), "day": idx.normalize().tz_localize(None)},
                     index=idx)
    fits = md.quantreg(d, "y", ["x"], taus=(0.1, 0.5, 0.9), lags=4)
    for tau, fit in fits.items():
        b, se, _ = fit.get("x")
        assert abs(b - 2.0) < 4 * se, (tau, b, se)                 # slope is 2 at every quantile
        assert 0.005 < se < 0.05
    boot = md.quantreg_block_bootstrap(d, "y", ["x"], taus=(0.5,), reps=30, seed=3)
    assert boot[0.5]["x"] == pytest.approx(fits[0.5].get("x")[1], rel=0.5)


def test_shapley_shares_add_up_to_r_squared(frame):
    groups = {"A": ["x1"], "B": ["x2"], "C": ["c1"], "Calendar": ["FE"]}
    shares = md.shapley_r2(frame, "y", groups, fe=("hour", "dow"))
    full = sm.OLS(frame["y"].to_numpy(), _full_design(frame)).fit().rsquared
    assert shares.sum() == pytest.approx(full, abs=1e-10)
    assert (shares > 0).all() and shares["A"] > shares["B"]


def test_threshold_test_finds_a_real_threshold_and_not_a_spurious_one():
    rng = np.random.default_rng(21)
    n = 24 * 300
    idx = pd.date_range("2022-01-01", periods=n, freq="h", tz="UTC")
    x, q = rng.standard_normal(n), rng.uniform(0, 1, n)
    base = pd.DataFrame({"x": x, "q": q, "z": rng.standard_normal(n), "hour": idx.hour,
                         "day": idx.normalize().tz_localize(None)}, index=idx)
    noise = rng.standard_normal(n)
    with_thr = base.assign(y=np.where(q <= 0.3, 3.0, 1.0) * x + 0.5 * base["z"] + noise)
    res = md.threshold_test(with_thr, "y", "x", "q", ["z"], fe=("hour",), reps=99, seed=1)
    assert abs(res["gamma"] - 0.3) < 0.02
    assert res["beta_low"] == pytest.approx(3.0, abs=0.15) and res["beta_high"] == pytest.approx(1.0, abs=0.1)
    assert res["p_boot"] == pytest.approx(0.01)                    # smallest value 99 replications allow

    without = base.assign(y=1.0 * x + 0.5 * base["z"] + noise)
    assert md.threshold_test(without, "y", "x", "q", ["z"], fe=("hour",), reps=99, seed=1)["p_boot"] > 0.10


def test_sup_wald_p_value_reproduces_the_tabulated_critical_values():
    coarse = np.linspace(0.15, 0.85, 40)
    p = [md.sup_wald_pvalue(s, 3, coarse, nsim=4000, seed=2) for s in (0.0, 8.0, 12.0, 16.0, 40.0)]
    assert p[0] == pytest.approx(1.0) and p[-1] < 0.001
    assert all(a > b for a, b in zip(p[:-1], p[1:]))
    # Andrews (1993), Table I, three restrictions and 15% trimming: 12.27 (10%), 14.15 (5%), 18.07 (1%)
    dense = np.arange(0.15, 0.8501, 0.001)
    for critical, level in ((12.27, 0.10), (14.15, 0.05), (18.07, 0.01)):
        assert md.sup_wald_pvalue(critical, 3, dense, nsim=20000, seed=5) == pytest.approx(level, rel=0.15)
    # with few candidate dates the supremum is smaller, hence the simulation on the grid actually used
    assert md.sup_wald_pvalue(14.15, 3, coarse, nsim=20000, seed=5) < 0.04


def test_break_test_detects_a_planted_break_and_only_that_one():
    rng = np.random.default_rng(4)
    idx = pd.date_range("2022-01-01", "2024-12-31 23:00", freq="h", tz="UTC")
    n = len(idx)
    day = idx.normalize().tz_localize(None)
    x = rng.standard_normal(n)
    beta = np.where(day >= pd.Timestamp("2023-07-01"), -1.5, -1.0)
    d = pd.DataFrame({"x": x, "y": beta * x + rng.standard_normal(n), "day": day, "hour": idx.hour,
                      "dow": idx.dayofweek, "month": idx.month}, index=idx)
    res = md.break_tests(d, "y", ["x"], dates={"2023-07-01": "planted", "2023-01-15": "placebo"},
                         window_months=5).set_index("event")
    assert res.loc["planted", "p"] < 1e-6
    assert res.loc["planted", "x_change"] == pytest.approx(-0.5, abs=0.08)
    assert res.loc["placebo", "p"] > 0.05
    sw = md.sup_wald(d, "y", ["x"], nsim=2000)
    assert abs((sw["date"] - pd.Timestamp("2023-07-01")).days) <= 31 and sw["p"] < 0.01


def test_flat_load_effect_is_the_shift_implied_by_the_quadratic(frame):
    rng = np.random.default_rng(3)
    n = len(frame)
    rl = rng.uniform(5, 60, n)
    d = frame.assign(rl_da=rl, abs_ramp=np.abs(rng.standard_normal(n)), pref=50.0, load_DA=55.0,
                     month=frame.index.month)
    d["s_rel"] = (2.0 - 0.10 * rl + 0.004 * rl ** 2) * rng.choice((-1.0, 1.0), n) * (1 + 0.05 * rng.standard_normal(n))
    fit = md.volatility(d)
    assert fit.get("rl_da")[0] == pytest.approx(-0.10, abs=0.01)
    assert fit.get("rl_da_sq")[0] == pytest.approx(0.004, abs=0.0002)
    eff = md.flat_load_effect(fit, d, (1.0,)).iloc[0]
    expected = float(np.mean(-0.10 + 0.004 * (2 * rl + 1.0)))        # mean change for +1 GW
    assert eff["all_pp"] == pytest.approx(expected, abs=0.01)
    assert eff["tight_pp"] > eff["all_pp"] > eff["surplus_pp"]       # convexity
    assert eff["share_of_load"] == pytest.approx(1 / 55)
