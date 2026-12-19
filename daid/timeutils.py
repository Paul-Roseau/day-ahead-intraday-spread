"""Time handling.

All series are stored on a UTC index. Local time (CET/CEST) is derived when a
market rule requires it: delivery days, gate closures and publication deadlines
are defined in local time, and the delivery day has 23 or 25 hours on the two
clock-change days of each year.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg


def delivery_index(start: str = cfg.SAMPLE_START, end: str = cfg.SAMPLE_END,
                   freq: str = "h") -> pd.DatetimeIndex:
    """UTC index covering the local delivery days ``start`` .. ``end`` inclusive."""
    first = pd.Timestamp(start, tz=cfg.TZ_LOCAL)
    last = pd.Timestamp(end, tz=cfg.TZ_LOCAL) + pd.Timedelta(days=1)
    return pd.date_range(first.tz_convert("UTC"), last.tz_convert("UTC"),
                         freq=freq, inclusive="left", name="delivery_start")


def to_local(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if idx.tz is None:
        raise ValueError("index must be timezone-aware (UTC)")
    return idx.tz_convert(cfg.TZ_LOCAL)


def delivery_day(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Local delivery day of each delivery period, as tz-naive midnight timestamps."""
    return to_local(idx).tz_localize(None).normalize()


def local_midnight_utc(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """UTC instant of local midnight for tz-naive delivery days."""
    return pd.DatetimeIndex(days).tz_localize(cfg.TZ_LOCAL).tz_convert("UTC")


def local_time_utc(days: pd.DatetimeIndex, hour: int, minute: int = 0,
                   day_offset: int = 0) -> pd.DatetimeIndex:
    """UTC instant of ``hour:minute`` local time on ``day + day_offset``.

    Built from the local wall-clock time, so it is correct on clock-change days.
    """
    d = pd.DatetimeIndex(days) + pd.Timedelta(days=day_offset)
    wall = d + pd.Timedelta(hours=hour, minutes=minute)
    return wall.tz_localize(cfg.TZ_LOCAL).tz_convert("UTC")


def da_gate_closure(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Day-ahead gate closure (12:00 local on D-1) for delivery days ``days``."""
    return local_time_utc(days, cfg.DA_GATE_CLOSURE_HOUR, day_offset=-1)


def hours_per_delivery_day(idx: pd.DatetimeIndex) -> pd.Series:
    """Number of delivery hours in each local day (23, 24 or 25)."""
    return pd.Series(1, index=delivery_day(idx)).groupby(level=0).sum()


def calendar(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Local calendar features for a UTC delivery index."""
    loc = to_local(idx)
    out = pd.DataFrame(index=idx)
    out["day"] = delivery_day(idx)
    out["hour"] = loc.hour
    out["dow"] = loc.dayofweek
    out["month"] = loc.month
    out["year"] = loc.year
    out["weekend"] = (loc.dayofweek >= 5).astype(int)
    out["season"] = pd.Categorical(pd.Series(loc.month).map(cfg.SEASONS).to_numpy(),
                                   categories=cfg.SEASON_ORDER)
    block = np.empty(len(idx), dtype=object)
    for name, lo, hi in cfg.BLOCKS:
        block[(loc.hour >= lo) & (loc.hour < hi)] = name
    out["block"] = pd.Categorical(block, categories=cfg.BLOCK_ORDER)
    return out


def to_hourly(series: pd.Series) -> pd.Series:
    """Average a sub-hourly series (15 or 30 minutes) to delivery hours.

    Hours with missing sub-periods are returned as NaN rather than averaged
    over an incomplete set.
    """
    per_hour = series.groupby(series.index.floor("h"))
    n = per_hour.count()
    expected = n.max()
    out = per_hour.mean()
    out[n < expected] = np.nan
    out.index.name = "delivery_start"
    return out
