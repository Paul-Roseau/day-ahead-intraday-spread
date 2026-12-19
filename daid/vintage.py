"""Vintage-stamped storage of forecasts and realised values.

ENTSO-E forecast series are revised after first publication, and the API only
returns the latest version. Every value is therefore stored with the time from
which it could have been used (``available_at``), and nothing in the estimation
or backtest code is allowed to read a value earlier than that.

Long format, one row per publication:

    zone | variable | vintage | delivery_start | value | available_at

``vintage`` is one of DA (day-ahead forecast), ID08 (intraday update published
at 08:00 on the delivery day), LATEST (last forecast before delivery) and
ACTUAL (realised value). The store is append-only: a revised value is a new row
with a later ``available_at``, never an overwrite.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

COLUMNS = ["zone", "variable", "vintage", "delivery_start", "value", "available_at"]
VINTAGE_ORDER = {"DA": 0, "ID08": 1, "LATEST": 2, "ACTUAL": 3}


class LookAheadError(AssertionError):
    """Raised when a feature would be read before it was published."""


class VintageStore:
    def __init__(self, df: pd.DataFrame | None = None):
        if df is None:
            df = pd.DataFrame(columns=COLUMNS)
        missing = set(COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        for col in ("delivery_start", "available_at"):
            if len(df) and df[col].dt.tz is None:
                raise ValueError(f"{col} must be timezone-aware (UTC)")
        self.df = df[COLUMNS].reset_index(drop=True)

    # ---- persistence ------------------------------------------------------
    @classmethod
    def read(cls, path: str | Path) -> "VintageStore":
        return cls(pd.read_parquet(path))

    def write(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.df.to_parquet(path, index=False)

    def append(self, new: pd.DataFrame) -> int:
        """Append publications and return the number of rows added.

        A row is kept only if its value differs from the value known immediately
        before it for the same zone, variable, vintage and delivery period. Each
        revision is therefore recorded once, with the time at which it was first
        seen, and a value that is revised and later revised back is recorded as
        two revisions.
        """
        before = len(self.df)
        key = ["zone", "variable", "vintage", "delivery_start"]
        frames = [f for f in (self.df, new[COLUMNS]) if len(f)]
        if not frames:
            return 0
        both = pd.concat(frames, ignore_index=True).sort_values(key + ["available_at"], kind="stable")
        previous = both.groupby(key, sort=False)["value"].shift()
        both = both[previous.isna() | (both["value"] != previous)]
        self.df = both.sort_values(["available_at", *key], kind="stable").reset_index(drop=True)
        return len(self.df) - before

    # ---- queries ----------------------------------------------------------
    def as_of(self, zone: str, variable: str, decision_time: pd.Timestamp,
              vintages: tuple | None = None) -> pd.Series:
        """Best value known at ``decision_time`` for every delivery period.

        Among the publications with ``available_at <= decision_time`` the most
        recent one wins; ties are resolved in favour of the later vintage.
        """
        d = self.df
        m = (d["zone"] == zone) & (d["variable"] == variable) & (d["available_at"] <= decision_time)
        if vintages is not None:
            m &= d["vintage"].isin(vintages)
        d = d.loc[m].assign(_rank=d.loc[m, "vintage"].map(VINTAGE_ORDER))
        d = d.sort_values(["delivery_start", "available_at", "_rank"])
        return d.groupby("delivery_start")["value"].last()

    def wide(self, zone: str) -> pd.DataFrame:
        """First publication of every vintage, with its availability time.

        Columns ``<variable>_<vintage>`` hold values and ``avail_<variable>_<vintage>``
        the time from which each value may be used.
        """
        d = self.df[self.df["zone"] == zone].sort_values("available_at")
        d = d.drop_duplicates(["variable", "vintage", "delivery_start"], keep="first")
        key = d["variable"] + "_" + d["vintage"]
        val = d.assign(key=key).pivot(index="delivery_start", columns="key", values="value")
        avail = d.assign(key="avail_" + key).pivot(index="delivery_start", columns="key",
                                                   values="available_at")
        out = pd.concat([val, avail], axis=1).sort_index()
        out.columns.name = None
        return out

    def revision_audit(self, zone: str) -> pd.DataFrame:
        """Size of revisions between the first and the last publication of a vintage."""
        d = self.df[self.df["zone"] == zone].sort_values("available_at")
        g = d.groupby(["variable", "vintage", "delivery_start"])["value"]
        rev = (g.last() - g.first()).rename("revision").reset_index()
        n_pub = g.size().rename("n").reset_index()["n"]
        rev["n_publications"] = n_pub.to_numpy()
        return rev.groupby(["variable", "vintage"]).agg(
            periods=("revision", "size"),
            revised_share=("revision", lambda x: float((x != 0).mean())),
            mean_abs_revision=("revision", lambda x: float(x.abs().mean())),
            max_abs_revision=("revision", lambda x: float(x.abs().max())),
            max_publications=("n_publications", "max"))


def assert_no_lookahead(panel: pd.DataFrame, features: dict, decision_col: str) -> None:
    """Check that every feature was published before the decision it feeds.

    ``features`` maps a feature column to the column holding its availability
    time. Rows where the feature is missing are ignored.
    """
    for feat, avail_col in features.items():
        used = panel[feat].notna()
        late = used & (panel[avail_col] > panel[decision_col])
        if late.any():
            first = panel.index[late][0]
            raise LookAheadError(
                f"{feat}: {int(late.sum())} values used before publication "
                f"(first at delivery {first}: available {panel.loc[first, avail_col]}, "
                f"decision {panel.loc[first, decision_col]})")
