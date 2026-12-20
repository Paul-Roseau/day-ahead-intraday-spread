"""Construction of the hourly analysis panel.

Input (identical for real and simulated data)
    prices    zone, delivery_start, p_da, p_id_full, p_id3, p_id1, vol_id
    vintages  long vintage table (see ``vintage.py``)
    outages   zone, start, end, mw, published_at

Output: one DataFrame per zone on a UTC hourly index. Sign conventions

    spread            s = intraday index - day-ahead price            (EUR/MWh)
    forecast error    e = realised value - day-ahead forecast          (GW)
    net surprise      n = e_load - e_wind - e_solar                    (GW, > 0: system shorter)

so that a positive wind or solar surprise is expected to lower the spread and a
positive load surprise to raise it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg
from . import timeutils as tu
from .vintage import VintageStore


def _outage_news(idx: pd.DatetimeIndex, days: pd.DatetimeIndex, events: pd.DataFrame) -> np.ndarray:
    """GW of unplanned outages active in each hour and published after that hour's DA gate closure."""
    out = np.zeros(len(idx))
    gate = tu.da_gate_closure(days)
    pos = pd.Series(np.arange(len(idx)), index=idx)
    for ev in events.itertuples(index=False):
        sel = pos[(idx >= ev.start) & (idx < ev.end)].to_numpy()
        if len(sel):
            sel = sel[gate[sel] < ev.published_at]
            out[sel] += ev.mw / 1000.0
    return out


def _by_day_hour(panel: pd.DataFrame, col: str) -> pd.DataFrame:
    """Day x local-hour table (the repeated hour of a 25-hour day is averaged)."""
    return panel.pivot_table(index="day", columns="hour", values=col, aggfunc="mean")


def _map_back(panel: pd.DataFrame, table: pd.DataFrame) -> np.ndarray:
    stacked = table.stack(future_stack=True)
    key = pd.MultiIndex.from_arrays([panel["day"], panel["hour"]])
    return stacked.reindex(key).to_numpy()


def build_zone(zone: str, prices: pd.DataFrame, store: VintageStore, outages: pd.DataFrame) -> pd.DataFrame:
    px = prices[prices["zone"] == zone].set_index("delivery_start").drop(columns="zone").sort_index()
    df = px.join(store.wide(zone), how="left")
    idx = pd.DatetimeIndex(df.index)
    df = pd.concat([df, tu.calendar(idx)], axis=1)
    days = pd.DatetimeIndex(df["day"])

    # ---- spreads ----------------------------------------------------------
    df["s_full"] = df["p_id_full"] - df["p_da"]
    df["s_id3"] = df["p_id3"] - df["p_da"]
    df["s_id1"] = df["p_id1"] - df["p_da"]
    df["drift"] = df["p_id1"] - df["p_id3"]
    # cleaning rule (thesis, Section 4.5): below 10 MW of trades the full-session index falls back to
    # the day-ahead price, so the spread of the hour is zero by construction. The hour is flagged here
    # and left out of the regressions (analysis.prepare); the trading tests keep it.
    df["id_fallback"] = df["vol_id"] < cfg.ID_FALLBACK_MW

    # ---- forecast errors and revisions (GW) -------------------------------
    for v in ("wind", "solar", "load"):
        df[f"e_{v}"] = df[f"{v}_ACTUAL"] - df[f"{v}_DA"]
    for v in ("wind", "solar"):
        df[f"r_{v}"] = df[f"{v}_LATEST"] - df[f"{v}_DA"]          # last forecast before delivery
        df[f"a_{v}"] = df[f"{v}_ID08"] - df[f"{v}_DA"]            # public 08:00 revision
    df["e_res"] = df["e_wind"] + df["e_solar"]
    df["n_net"] = df["e_load"] - df["e_res"]
    df["shortfall"] = np.maximum(-df["e_res"], 0.0)                # under-production
    df["surplus"] = np.maximum(df["e_res"], 0.0)                   # over-production
    df["a_net"] = -(df["a_wind"] + df["a_solar"])                  # public net shortfall at 08:00

    # ---- system state -----------------------------------------------------
    df["rl_da"] = df["load_DA"] - df["wind_DA"] - df["solar_DA"]
    df["ramp"] = df["rl_da"].diff()
    df["abs_ramp"] = df["ramp"].abs()
    df["load_ramp"] = df["load_DA"].diff()
    ev = outages[outages["zone"] == zone]
    df["outage_gw"] = _outage_news(idx, days, ev)

    # ---- price regime (known at the day-ahead decision for day D) ----------
    daily_price = df.groupby("day")["p_da"].mean()
    pbar = daily_price.rolling(30, min_periods=20).mean().shift(2)
    df["pbar30"] = pbar.reindex(df["day"]).to_numpy()
    # price level of the delivery week (ex post; used only in explanatory regressions)
    pref = daily_price.rolling(7, center=True, min_periods=4).mean().clip(lower=10.0)
    df["pref"] = pref.reindex(df["day"]).to_numpy()
    df["s_rel"] = 100.0 * df["s_full"] / df["pref"]
    df["regime"] = "Post-crisis"
    for name, (a, b) in cfg.REGIMES.items():
        df.loc[(days >= a) & (days <= b), "regime"] = name
    df["regime"] = pd.Categorical(df["regime"], categories=list(cfg.REGIMES))
    df["crisis"] = (df["regime"] == "Crisis").astype(int)

    # ---- decision times ---------------------------------------------------
    df["t_da"] = tu.da_gate_closure(days) - pd.Timedelta(minutes=cfg.DECISION_LEAD_MIN)
    df["t_entry"] = idx - pd.Timedelta(hours=cfg.ID3_WINDOW_HOURS)

    # ---- lagged information available at the day-ahead decision -----------
    # the spread of delivery day D-2 is final long before 11:30 on D-1
    tab = _by_day_hour(df, "s_full")
    df["s_lag2d"] = _map_back(df, tab.shift(2))
    df["s_trail7"] = _map_back(df, tab.shift(2).rolling(7, min_periods=5).mean())
    df["avail_s_lag"] = tu.local_time_utc(days, 0, day_offset=-1)       # end of D-2
    # realised errors of hours 04:00-10:00 on D-1 are published by 11:00 (H+1 after the hour ends)
    for v in ("wind", "solar", "load"):
        e = df[f"e_{v}"]
        recent = e[(df["hour"] >= 4) & (df["hour"] < 10)].groupby(df["day"]).mean().shift(1)
        df[f"e_{v}_recent"] = recent.reindex(df["day"]).to_numpy()
        trail = e.groupby(df["day"]).mean().shift(2).rolling(7, min_periods=5).mean()
        df[f"e_{v}_trail7"] = trail.reindex(df["day"]).to_numpy()
    df["avail_e_recent"] = tu.local_time_utc(days, 11, day_offset=-1)
    df["rl_da_noRES"] = df["load_DA"]                                    # conservative information set
    return df


def build_panel(prices: pd.DataFrame, vintages: pd.DataFrame, outages: pd.DataFrame) -> dict:
    """Hourly panel per zone; DK1 also carries the DE-LU surprises (spillover regressors)."""
    store = VintageStore(vintages)
    panels = {z: build_zone(z, prices, store, outages) for z in prices["zone"].unique()}
    if "DE_LU" in panels and "DK1" in panels:
        de = panels["DE_LU"][["n_net", "a_net", "e_wind", "e_solar"]].add_suffix("_de")
        panels["DK1"] = panels["DK1"].join(de, how="left")
    first = pd.Timestamp(cfg.SAMPLE_START)
    return {z: p[pd.DatetimeIndex(p["day"]) >= first] for z, p in panels.items()}


def estimation_sample(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Rows with complete data on ``cols``."""
    return df.dropna(subset=cols)
