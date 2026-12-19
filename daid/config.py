"""Central configuration: sample, zones, break dates, costs, backtest variants.

Everything a reader needs in order to reproduce a table is defined here and
nowhere else. The backtest variants in particular are fixed in this file
*before* any out-of-sample result is looked at (thesis, Section 5.6).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "output"
TABLE_DIR = ROOT / "thesis" / "tables"
FIG_DIR = ROOT / "thesis" / "figures"

# --------------------------------------------------------------------------
# Sample
# --------------------------------------------------------------------------
TZ_LOCAL = "Europe/Berlin"       # CET/CEST. DK1 (Europe/Copenhagen) has the same offset.
SAMPLE_START = "2019-01-01"      # first local delivery day (after the DE/AT split of 1 Oct 2018)
SAMPLE_END = "2026-09-30"        # last local delivery day
OOS_START = "2021-01-01"         # first out-of-sample delivery day (two years of burn-in)

# Market timing, local time
DA_GATE_CLOSURE_HOUR = 12        # SDAC order book closes 12:00 on D-1
DECISION_LEAD_MIN = 30           # anticipation rule decides 30 min before gate closure
LOAD_FC_PUBLICATION_HOUR = 10    # Reg. 543/2013 Art. 6(2)(b): two hours before DA gate closure
RES_FC_DEADLINE_HOUR = 18        # Reg. 543/2013 Art. 14(2): 18:00 Brussels time on D-1
RES_ID_UPDATE_HOUR = 8           # Reg. 543/2013 Art. 14(2): update at 08:00 on D
ID3_WINDOW_HOURS = 3             # EPEX ID3: trades in the last three hours before delivery
ID_FALLBACK_MW = 10.0            # the full-session index equals the day-ahead price below this traded volume

# --------------------------------------------------------------------------
# Zones
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Zone:
    code: str             # internal code used in file names and tables
    entsoe: str           # ENTSO-E area code understood by entsoe-py
    label: str            # label used in tables and figures
    exchange: str         # source of the intraday index
    half_spread: float    # baseline half bid-ask spread on an intraday leg, EUR/MWh (assumption)
    pos_limit_mw: float   # position limit per delivery hour, MW (assumption)
    neighbours: tuple     # borders pulled for cross-border flows


ZONES = {
    "DE_LU": Zone("DE_LU", "DE_LU", "DE-LU", "EPEX SPOT", 0.50, 10.0,
                  ("DK_1", "DK_2", "NL", "BE", "FR", "CH", "AT", "CZ", "PL", "SE_4", "NO_2")),
    "DK1": Zone("DK1", "DK_1", "DK1", "Nord Pool", 1.25, 2.0,
                ("DE_LU", "NL", "NO_2", "SE_3", "DK_2", "GB")),
}

# --------------------------------------------------------------------------
# Costs (assumptions; see thesis Section 5.6 and Table 5.1)
# --------------------------------------------------------------------------
FEE_DA = 0.05          # exchange + clearing fee per MWh on the day-ahead leg
FEE_ID = 0.10          # exchange + clearing fee per MWh on an intraday leg
SPREAD_REGIME_ELASTICITY = 0.5   # half-spread scales with (price level / reference)^0.5
PRICE_REFERENCE = 45.0           # EUR/MWh; price level at which the baseline half-spread applies
COST_MULTIPLIERS = (0.0, 0.5, 1.0, 2.0, 4.0)

# --------------------------------------------------------------------------
# Price regimes and candidate break dates (first delivery day concerned)
# --------------------------------------------------------------------------
REGIMES = {
    "Pre-crisis": ("2019-01-01", "2021-06-30"),
    "Crisis": ("2021-07-01", "2023-03-31"),
    "Post-crisis": ("2023-04-01", "2026-09-30"),
}

CANDIDATE_BREAKS = {
    "2019-11-19": "SIDC second wave (seven further countries)",
    "2021-09-21": "SIDC third wave (Italy)",
    "2022-11-29": "SIDC fourth wave (Greece, Slovakia)",
    "2024-06-13": "SIDC intraday auctions (IDAs)",
    "2025-03-19": "15-minute cross-border intraday products, Nordics",
    "2025-10-01": "15-minute market time unit in SDAC",
    "2026-01-14": "30-minute cross-zonal intraday gate closure (first borders)",
}

# --------------------------------------------------------------------------
# Econometric settings
# --------------------------------------------------------------------------
HAC_LAGS = 48                      # Newey-West truncation, hours
HAC_LAGS_ALT = (24, 96, 168)
QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
BOOTSTRAP_REPS = 200               # block-bootstrap replications
ROLLING_WINDOW_MONTHS = 12
SEED = 20261114

SEASONS = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
           6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
SEASON_ORDER = ("Winter", "Spring", "Summer", "Autumn")
BLOCKS = (("Night", 0, 6), ("Morning", 6, 10), ("Midday", 10, 16),
          ("Evening", 16, 20), ("Late", 20, 24))
BLOCK_ORDER = tuple(b[0] for b in BLOCKS)

# --------------------------------------------------------------------------
# Pre-specified backtest variants (fixed before any out-of-sample result)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Variant:
    name: str
    tier: str          # "anticipation" (DA -> intraday) or "reaction" (intraday -> intraday)
    signal: str
    threshold: float
    baseline: bool = False


VARIANTS = (
    # Tier 1 - anticipation: position taken in the day-ahead auction, closed intraday.
    Variant("A1", "anticipation", "conservative", 0.5),
    Variant("A2", "anticipation", "conservative", 1.0, baseline=True),
    Variant("A3", "anticipation", "conservative", 2.0),
    Variant("A4", "anticipation", "optimistic", 0.5),
    Variant("A5", "anticipation", "optimistic", 1.0),
    Variant("A6", "anticipation", "optimistic", 2.0),
    # Tier 2 - reaction: position opened after the public 08:00 revision, closed in the last hour.
    Variant("R1", "reaction", "net", 0.0),
    Variant("R2", "reaction", "net", 0.5, baseline=True),
    Variant("R3", "reaction", "net", 1.0),
    Variant("R4", "reaction", "wind", 0.0),
    Variant("R5", "reaction", "wind", 0.5),
    Variant("R6", "reaction", "wind", 1.0),
    Variant("R7", "reaction", "solar", 0.0),
    Variant("R8", "reaction", "solar", 0.5),
    Variant("R9", "reaction", "solar", 1.0),
    Variant("R10", "reaction", "drift", 0.0),
    Variant("R11", "reaction", "drift", 1.0),
    Variant("R12", "reaction", "drift", 2.0),
)
N_TRIALS = len(VARIANTS)


def ts(date: str) -> pd.Timestamp:
    """Local midnight of *date* as a UTC timestamp."""
    return pd.Timestamp(date, tz=TZ_LOCAL).tz_convert("UTC")
