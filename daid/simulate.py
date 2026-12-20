"""Simulated placeholder panel.

The module generates an hourly panel for DE-LU and DK1 from a fully documented
data-generating process (thesis, Appendix B) so that

* every estimator, test and backtest in the pipeline can be validated against
  parameters that are known by construction, and
* the tables and figures of the thesis can be laid out before the real
  ENTSO-E / EPEX SPOT / Nord Pool data are loaded.

The process is stylised. Capacities, error variances and price levels are set
to plausible orders of magnitude; they are not calibrated to market data.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from . import config as cfg
from . import timeutils as tu

# --------------------------------------------------------------------------
# Parameters of the data-generating process
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ZoneDGP:
    lat: float                    # latitude used for the clear-sky profile
    lon: float
    load: tuple                   # mean load, GW (start, end of sample)
    wind_cap: tuple               # wind capacity, GW (start, end)
    pv_cap: tuple                 # solar capacity, GW (start, end)
    k_disp: tuple                 # dispatchable reference capacity, GW (start, end)
    wind_cf_shift: float          # shifts the mean wind capacity factor
    s_wind: float                 # wind forecast-error scale (share of capacity)
    s_pv: float                   # solar forecast-error scale (share of capacity x profile)
    s_load: float                 # load forecast-error scale (share of load)
    kappa: float                  # asymmetry: shortfalls weigh (1+kappa), surpluses (1-kappa)
    own_weight: float             # share of the local merit-order slope that reaches the price
    spill: float                  # pass-through of the DE-LU net surprise (0 for DE-LU itself)
    pi_full: tuple                # share of the fundamental shift in the full-session index (before, after)
    pi_full_break: str            # date at which pi_full steps up
    theta0: float                 # initial share of the public revision priced at entry
    theta_steps: dict             # date -> step in theta
    sigma_noise: float            # scale of non-fundamental intraday noise, EUR/MWh at g = 1
    sigma_prem: float             # scale of the persistent premium, EUR/MWh at g = 1
    prem_scale: float             # multiplier on the deterministic block premium
    outage_rate: float            # forced outages per day
    outage_size: tuple            # GW (min, max)
    volume: tuple                 # mean traded volume per hourly contract, MWh (start, end)


DGP = {
    "DE_LU": ZoneDGP(
        lat=51.0, lon=10.0, load=(56.0, 54.0), wind_cap=(62.0, 78.0), pv_cap=(49.0, 118.0),
        k_disp=(68.0, 68.0), wind_cf_shift=-1.20, s_wind=0.036, s_pv=0.050, s_load=0.014,
        kappa=0.20, own_weight=1.0, spill=0.0, pi_full=(0.62, 0.70), pi_full_break="2024-06-13",
        theta0=0.60,
        theta_steps={"2019-11-19": 0.06, "2021-09-21": 0.05, "2022-11-29": 0.05,
                     "2024-06-13": 0.12, "2025-10-01": 0.07, "2026-01-14": 0.02},
        sigma_noise=4.6, sigma_prem=0.9, prem_scale=1.0,
        outage_rate=0.45, outage_size=(0.3, 1.1), volume=(4500.0, 9000.0)),
    "DK1": ZoneDGP(
        lat=56.0, lon=9.0, load=(2.6, 3.0), wind_cap=(4.6, 5.6), pv_cap=(0.9, 3.6),
        k_disp=(3.0, 3.0), wind_cf_shift=-0.72, s_wind=0.060, s_pv=0.065, s_load=0.022,
        kappa=0.30, own_weight=0.22, spill=0.45, pi_full=(0.55, 0.65), pi_full_break="2025-03-19",
        theta0=0.50,
        theta_steps={"2019-11-19": 0.06, "2021-09-21": 0.04, "2022-11-29": 0.05,
                     "2024-06-13": 0.14, "2025-03-19": 0.10, "2025-10-01": 0.05},
        sigma_noise=5.0, sigma_prem=1.4, prem_scale=1.4,
        outage_rate=0.07, outage_size=(0.1, 0.4), volume=(250.0, 450.0)),
}

# Common parameters
PHI_ERR = 0.93          # hourly persistence of forecast errors
PHI_DAY = 0.50          # day-to-day persistence of the forecast bias and of the premium
W_BIAS = {"wind": 0.25, "solar": 0.20, "load": 0.30}   # weight of the persistent daily bias
RHO_WIND_ERR = 0.30     # correlation of DK1 wind-error innovations with DE-LU
ID_SLOPE_FACTOR = 1.25  # intraday supply is steeper than day-ahead supply
P_NORM = 36.5           # price (EUR/MWh) at which the slope equals the g = 1 slope of the curve
PI_3, PI_1 = 0.80, 0.95  # share of late information priced in the ID3 / ID1 windows
INFO_DECAY_HOURS = 10.0  # e-folding time of what the 08:00 update knows about hour h
NAIVETY = (1.0, 0.15)    # share of the predictable forecast bias that moves the price (start, end)
PREM_DECAY = (1.0, 0.35)  # scale of the predictable premium (start, end)
BLOCK_PREMIUM = {"Night": -0.15, "Morning": 0.45, "Midday": -0.35, "Evening": 0.55, "Late": 0.05}

# Fuel / price-level index g_t: anchors interpolated linearly in time
G_ANCHORS = {
    "2019-01-01": 0.95, "2019-07-01": 0.85, "2020-01-01": 0.75, "2020-05-01": 0.50,
    "2020-10-01": 0.80, "2021-01-01": 1.05, "2021-06-01": 1.50, "2021-10-01": 3.20,
    "2021-12-15": 4.20, "2022-03-01": 4.00, "2022-06-01": 4.20, "2022-08-25": 6.50,
    "2022-10-15": 4.00, "2022-12-10": 4.50, "2023-01-20": 2.80, "2023-04-01": 2.20,
    "2023-10-01": 1.90, "2024-03-01": 1.70, "2024-10-01": 2.10, "2025-02-01": 2.60,
    "2025-07-01": 2.00, "2026-01-15": 2.30, "2026-06-01": 1.90, "2026-10-15": 2.00,
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def ar1(n: int, phi: float, rng: np.random.Generator, burn: int = 500) -> np.ndarray:
    """Unit-variance Gaussian AR(1)."""
    eps = rng.standard_normal(n + burn) * np.sqrt(1.0 - phi ** 2)
    return lfilter([1.0], [1.0, -phi], eps)[burn:]


def linear_path(idx: pd.DatetimeIndex, start: float, end: float) -> np.ndarray:
    frac = (idx - idx[0]) / (idx[-1] - idx[0])
    return start + (end - start) * np.asarray(frac, dtype=float)


def step_path(idx: pd.DatetimeIndex, base: float, steps: dict) -> np.ndarray:
    out = np.full(len(idx), base)
    for date, step in steps.items():
        out[idx >= cfg.ts(date)] += step
    return out


def merit_order(u: np.ndarray) -> np.ndarray:
    """Stylised day-ahead supply curve: price (EUR/MWh at g = 1) against utilisation."""
    return (5.0 + 70.0 * u + 400.0 * np.maximum(u - 0.7, 0.0) ** 2
            - 150.0 * np.maximum(0.15 - u, 0.0))


def merit_order_slope(u: np.ndarray) -> np.ndarray:
    return 70.0 + 800.0 * np.maximum(u - 0.7, 0.0) + 150.0 * (u < 0.15)


def price_level(u: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Fuel costs scale the positive part of the curve; negative prices do not scale with fuel."""
    m = merit_order(u)
    return g * np.maximum(m, 0.0) + np.minimum(m, 0.0)


def soft_floor(u: np.ndarray) -> np.ndarray:
    """Exports, storage and curtailment bound utilisation from below."""
    return np.where(u >= 0.2, u, 0.2 - 0.2 * np.tanh((0.2 - u) / 0.3))


def asym(n: np.ndarray, kappa: float) -> np.ndarray:
    """Shortfalls (n > 0) weigh (1 + kappa), surpluses (1 - kappa)."""
    return (1.0 + kappa) * np.maximum(n, 0.0) + (1.0 - kappa) * np.minimum(n, 0.0)


def clear_sky(idx: pd.DatetimeIndex, lat: float, lon: float) -> np.ndarray:
    """Clear-sky profile in [0, 1] from solar elevation at mid-hour."""
    mid = idx + pd.Timedelta(minutes=30)
    doy = mid.dayofyear.to_numpy()
    solar_time = mid.hour.to_numpy() + mid.minute.to_numpy() / 60.0 + lon / 15.0
    decl = np.deg2rad(23.44) * np.sin(2 * np.pi * (doy - 81) / 365.0)
    hour_angle = np.deg2rad(15.0 * (solar_time - 12.0))
    la = np.deg2rad(lat)
    sin_el = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(hour_angle)
    return np.maximum(sin_el, 0.0) ** 1.2


@dataclass
class SimData:
    prices: pd.DataFrame          # zone, delivery_start, p_da, p_id_full, p_id3, p_id1, vol_id
    vintages: pd.DataFrame        # zone, variable, vintage, delivery_start, value, available_at
    outages: pd.DataFrame         # zone, start, end, mw, published_at
    truth: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Main generator
# --------------------------------------------------------------------------
def simulate(seed: int = cfg.SEED, start: str = cfg.SAMPLE_START,
             end: str = cfg.SAMPLE_END) -> SimData:
    idx = tu.delivery_index(start, end)
    n = len(idx)
    cal = tu.calendar(idx)
    hour = cal["hour"].to_numpy()
    days = cal["day"]
    day_codes, day_index = pd.factorize(days)
    n_days = len(day_index)
    doy = tu.to_local(idx).dayofyear.to_numpy()
    rng = np.random.default_rng(seed)

    # Price-level index
    anchors = pd.Series(G_ANCHORS)
    anchors.index = pd.DatetimeIndex([cfg.ts(d) for d in anchors.index])
    g = np.interp(idx.asi8, anchors.index.asi8, anchors.to_numpy())
    g = g * np.exp(0.08 * ar1(n, 0.999, rng))

    naivety = linear_path(idx, *NAIVETY)
    prem_decay = linear_path(idx, *PREM_DECAY)

    # Share of the final error that the 08:00 update already knows, by local hour
    omega = np.where(hour >= cfg.RES_ID_UPDATE_HOUR,
                     np.exp(-(hour - cfg.RES_ID_UPDATE_HOUR) / INFO_DECAY_HOURS), 0.0)

    # Shared unit-variance innovations for DE-LU wind (weather fronts reach both zones)
    shared = {k: ar1(n, PHI_ERR, rng) for k in ("z1", "z2")}
    shared_cf = ar1(n, 0.985, rng)

    built, truth = {}, {"g": pd.Series(g, idx)}
    for code in ("DE_LU", "DK1"):
        p = DGP[code]
        zr = np.random.default_rng([seed, 1 if code == "DE_LU" else 2])

        load_mean = linear_path(idx, *p.load)
        wind_cap = linear_path(idx, *p.wind_cap)
        pv_cap = linear_path(idx, *p.pv_cap)
        k_disp = linear_path(idx, *p.k_disp)

        # ---- day-ahead forecasts --------------------------------------
        seas = 0.35 * np.cos(2 * np.pi * (doy - 15) / 365.0)
        own_cf = ar1(n, 0.985, zr)
        latent = shared_cf if code == "DE_LU" else 0.6 * shared_cf + 0.8 * own_cf
        cf_w = 0.9 / (1.0 + np.exp(-(p.wind_cf_shift + seas + 1.1 * latent)))
        wind_da = wind_cap * cf_w

        prof = clear_sky(idx, p.lat, p.lon) / 0.9
        cloud = 0.25 + 0.60 / (1.0 + np.exp(-1.2 * ar1(n, 0.97, zr)))
        solar_da = pv_cap * 0.85 * 0.9 * prof * cloud

        diurnal = -0.12 * np.cos(2 * np.pi * (hour - 3) / 24.0) - 0.04 * np.cos(4 * np.pi * (hour - 3) / 24.0)
        weekly = -0.09 * cal["weekend"].to_numpy()
        annual = 0.10 * np.cos(2 * np.pi * (doy - 15) / 365.0)
        load_da = load_mean * (1.0 + annual + diurnal + weekly + 0.02 * ar1(n, 0.95, zr))

        # ---- forecast errors -------------------------------------------
        def daily_bias() -> np.ndarray:
            return ar1(n_days, PHI_DAY, zr)[day_codes]

        def comp(key: str) -> np.ndarray:
            own = ar1(n, PHI_ERR, zr)
            if code == "DE_LU":
                return shared[key]
            return RHO_WIND_ERR * shared[key] + np.sqrt(1 - RHO_WIND_ERR ** 2) * own

        sig_w = p.s_wind * wind_cap * (0.5 + 2.0 * cf_w * (1.0 - cf_w / 0.9))
        sig_pv = p.s_pv * pv_cap * prof
        sig_l = p.s_load * load_da

        wb, sb, lb = W_BIAS["wind"], W_BIAS["solar"], W_BIAS["load"]
        bias_w, bias_pv, bias_l = daily_bias(), daily_bias(), daily_bias()
        z1w, z2w = comp("z1"), comp("z2")
        z1s, z2s = ar1(n, PHI_ERR, zr), ar1(n, PHI_ERR, zr)

        a_w = sig_w * np.sqrt(1 - wb ** 2) * omega * z1w              # known at 08:00
        e_w = sig_w * wb * bias_w + a_w + sig_w * np.sqrt(1 - wb ** 2) * np.sqrt(1 - omega ** 2) * z2w
        a_pv = sig_pv * np.sqrt(1 - sb ** 2) * omega * z1s
        e_pv = sig_pv * sb * bias_pv + a_pv + sig_pv * np.sqrt(1 - sb ** 2) * np.sqrt(1 - omega ** 2) * z2s
        e_l = sig_l * (lb * bias_l + np.sqrt(1 - lb ** 2) * ar1(n, 0.90, zr))

        wind_act = np.clip(wind_da + e_w, 0.0, wind_cap)
        solar_act = np.clip(solar_da + e_pv, 0.0, None)
        load_act = load_da + e_l
        e_w, e_pv = wind_act - wind_da, solar_act - solar_da          # after clipping

        # the part of the forecast bias that the market has already priced in
        known_w = (1.0 - naivety) * sig_w * wb * bias_w
        known_pv = (1.0 - naivety) * sig_pv * sb * bias_pv
        known_l = (1.0 - naivety) * sig_l * lb * bias_l

        wind_id08 = np.where(hour >= cfg.RES_ID_UPDATE_HOUR, np.clip(wind_da + a_w, 0.0, wind_cap), np.nan)
        solar_id08 = np.where(hour >= cfg.RES_ID_UPDATE_HOUR, np.clip(solar_da + a_pv, 0.0, None), np.nan)
        wind_latest = np.clip(wind_act - 0.25 * sig_w * zr.standard_normal(n), 0.0, wind_cap)
        solar_latest = np.clip(solar_act - 0.25 * sig_pv * zr.standard_normal(n), 0.0, None)

        # ---- forced outages notified after day-ahead gate closure -------
        outage, events = np.zeros(n), []
        n_events = zr.poisson(p.outage_rate * n_days)
        starts = np.sort(zr.integers(24, n - 1, n_events))
        for s in starts:
            size = zr.uniform(*p.outage_size)
            dur = int(np.clip(np.exp(zr.normal(np.log(14.0), 0.7)), 2, 72))
            # the outage is news for the delivery day in progress and, if it starts after
            # 12:00, for the next delivery day as well (its auction has already closed)
            cutoff_day = day_codes[s] + (1 if hour[s] >= cfg.DA_GATE_CLOSURE_HOUR else 0)
            stop = min(s + dur, n)
            news = np.arange(s, stop)
            news = news[day_codes[news] <= cutoff_day]
            outage[news] += size
            events.append((code, idx[s], idx[stop - 1] + pd.Timedelta(hours=1), size * 1000.0,
                           idx[s] + pd.Timedelta(hours=1)))

        # ---- day-ahead price --------------------------------------------
        rl_da = load_da - wind_da - solar_da
        u = soft_floor(rl_da / k_disp)
        local_price = price_level(u, g)
        noise_da = 4.0 * np.sqrt(g) * ar1(n, 0.90, zr)
        if code == "DE_LU":
            p_da = local_price + noise_da
        else:
            p_da = 0.72 * built["DE_LU"]["p_da"].to_numpy() + 0.28 * local_price + 1.25 * noise_da

        # ---- intraday prices --------------------------------------------
        # slope of intraday supply, EUR/MWh per GW: proportional to the price level of the
        # delivery week (fuel costs scale the whole curve) and to the local shape of the curve
        daily_mean = pd.Series(p_da).groupby(day_codes).mean()
        week = daily_mean.rolling(7, center=True, min_periods=4).mean().clip(lower=10.0)
        p_week = week.to_numpy()[day_codes]
        lam = p.own_weight * ID_SLOPE_FACTOR * (p_week / P_NORM) * merit_order_slope(u) / k_disp
        n_net = (e_l - known_l) - (e_w - known_w) - (e_pv - known_pv) + outage
        n_pub = -(a_w + a_pv)
        # expected value of the asymmetric shift, which a rational day-ahead price embeds
        c_abs = np.sqrt(2.0 / np.pi)
        sig_net = np.sqrt(sig_w ** 2 + sig_pv ** 2 + sig_l ** 2)
        sig_pub = np.sqrt(1 - wb ** 2) * omega * np.sqrt(sig_w ** 2 + sig_pv ** 2)
        exp_net = lam * (outage.mean() + p.kappa * c_abs * sig_net)
        exp_pub = lam * p.kappa * c_abs * sig_pub
        delta = lam * asym(n_net, p.kappa) - exp_net
        delta_pub = lam * asym(n_pub, p.kappa) - exp_pub
        if p.spill > 0:
            de = truth["DE_LU"]
            delta = delta + p.spill * de["delta"]
            delta_pub = delta_pub + p.spill * de["delta_pub"]

        pi_full = np.where(idx >= cfg.ts(p.pi_full_break), p.pi_full[1], p.pi_full[0])
        theta = np.minimum(step_path(idx, p.theta0, p.theta_steps), 0.99)

        block = cal["block"].astype(str).to_numpy()
        mu = np.array([BLOCK_PREMIUM[b] for b in block]) * p.prem_scale
        prem_ar = np.empty(n)
        for b in cfg.BLOCK_ORDER:
            m = block == b
            prem_ar[m] = ar1(n_days, PHI_DAY, zr)[day_codes[m]]
        xi = prem_decay * np.sqrt(g) * (mu + p.sigma_prem * prem_ar)

        s_noise = p.sigma_noise * np.sqrt(g) * (1.0 + 0.6 * np.maximum(u - 0.6, 0.0) / 0.2 + 0.6 * (u < 0.15))
        t5 = zr.standard_t(5, n + 500) / np.sqrt(5.0 / 3.0)
        common = lfilter([np.sqrt(1 - 0.5 ** 2)], [1.0, -0.5], t5)[500:] * s_noise
        eta = zr.standard_normal((3, n)) * s_noise

        p_full = p_da + pi_full * delta + xi + 0.85 * common + 0.25 * eta[0]
        p_id3 = p_da + theta * (delta_pub + PI_3 * (delta - delta_pub)) + xi + common + 0.30 * eta[1]
        p_id1 = p_da + delta_pub + PI_1 * (delta - delta_pub) + xi + common + 0.15 * eta[1] + 0.45 * eta[2]

        vol = linear_path(idx, *p.volume) * np.exp(0.45 * zr.standard_normal(n) - 0.10)

        built[code] = pd.DataFrame({
            "p_da": p_da, "p_id_full": p_full, "p_id3": p_id3, "p_id1": p_id1, "vol_id": vol,
            "load_DA": load_da, "load_ACTUAL": load_act,
            "wind_DA": wind_da, "wind_ID08": wind_id08, "wind_LATEST": wind_latest, "wind_ACTUAL": wind_act,
            "solar_DA": solar_da, "solar_ID08": solar_id08, "solar_LATEST": solar_latest,
            "solar_ACTUAL": solar_act, "outage_gw": outage}, index=idx)
        truth[code] = {"lam": lam, "n_net": n_net, "n_pub": n_pub, "theta": pd.Series(theta, idx),
                       "pi_full": pd.Series(pi_full, idx), "u": u, "k_disp": k_disp,
                       "delta": delta, "delta_pub": delta_pub,
                       "events": pd.DataFrame(events, columns=["zone", "start", "end", "mw", "published_at"])}

    return SimData(prices=_prices_long(built), vintages=_vintages_long(built, days),
                   outages=pd.concat([truth[z]["events"] for z in built], ignore_index=True),
                   truth=truth)


# --------------------------------------------------------------------------
# Output in the same long formats as the real ingestion modules
# --------------------------------------------------------------------------
def _prices_long(built: dict) -> pd.DataFrame:
    frames = []
    for zone, df in built.items():
        f = df[["p_da", "p_id_full", "p_id3", "p_id1", "vol_id"]].copy()
        f.insert(0, "zone", zone)
        frames.append(f.reset_index())
    return pd.concat(frames, ignore_index=True)


def availability(variable: str, vintage: str, delivery_start: pd.DatetimeIndex,
                 days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Time from which a value may be used, under the conservative rule of the thesis.

    Publication deadlines of Regulation (EU) No 543/2013 are used whenever the
    true publication time is not known: day-ahead load forecast two hours before
    gate closure (10:00 on D-1); day-ahead wind and solar forecast 18:00 on D-1;
    intraday update 08:00 on D; realised values one hour after the end of the
    delivery hour. LATEST has no regulatory deadline and is never treated as
    available before delivery.
    """
    if vintage == "DA":
        hour = cfg.LOAD_FC_PUBLICATION_HOUR if variable == "load" else cfg.RES_FC_DEADLINE_HOUR
        return tu.local_time_utc(days, hour, day_offset=-1)
    if vintage == "ID08":
        return tu.local_time_utc(days, cfg.RES_ID_UPDATE_HOUR)
    if vintage == "LATEST":
        return delivery_start + pd.Timedelta(hours=1)
    if vintage == "ACTUAL":
        return delivery_start + pd.Timedelta(hours=2)
    raise ValueError(vintage)


def _vintages_long(built: dict, days: pd.Series) -> pd.DataFrame:
    frames = []
    day_idx = pd.DatetimeIndex(days.to_numpy())
    for zone, df in built.items():
        for col in df.columns:
            if "_" not in col or col.split("_")[0] not in ("load", "wind", "solar"):
                continue
            variable, vintage = col.split("_")
            f = pd.DataFrame({"zone": zone, "variable": variable, "vintage": vintage,
                              "delivery_start": df.index, "value": df[col].to_numpy(),
                              "available_at": availability(variable, vintage, df.index, day_idx)})
            frames.append(f.dropna(subset=["value"]))
    return pd.concat(frames, ignore_index=True)
