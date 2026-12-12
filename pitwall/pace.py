"""Race pace: clean-lap filtering, fuel correction, tyre degradation, pace ranking.

Lap time = base pace + tyre wear effect + fuel effect + traffic + noise.
We can't separate fuel and tyre wear from lap times alone within one stint, because both
change by exactly one lap per lap (they are collinear). So fuel is corrected with a
physics assumption you can edit:

    fuel on board in lap n   F(n) = F0 * (1 - (n - 0.5) / N)       (burned evenly)
    fuel-corrected time      t_fc = t - k * F(n)                    (k = seconds per kg)

i.e. every lap is converted to "what it would have been with an empty tank". What remains
within a stint is mostly tyre degradation (plus track evolution, which is small in races).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class FuelModel:
    start_kg: float = 100.0     # race start fuel (2026 regs: allowance 70 kg; before: up to 110 kg)
    s_per_kg: float = 0.03      # lap time cost of 1 kg of fuel (typical estimate 0.03-0.035)
    total_laps: int = 50

    @classmethod
    def for_season(cls, year: int, total_laps: int) -> "FuelModel":
        return cls(start_kg=70.0 if year >= 2026 else 100.0, total_laps=total_laps)

    def fuel_kg(self, lap) -> np.ndarray:
        lap = np.asarray(lap, float)
        return np.clip(self.start_kg * (1 - (lap - 0.5) / self.total_laps), 0, None)

    def correction(self, lap) -> np.ndarray:
        return self.s_per_kg * self.fuel_kg(lap)

    @property
    def per_lap_effect(self) -> float:
        """How much faster the car gets each lap from burning fuel (s/lap)."""
        return self.s_per_kg * self.start_kg / self.total_laps


def mark_clean(laps: pd.DataFrame, slow_pct: float = 1.07, mad_k: float = 3.5) -> pd.DataFrame:
    """Flag laps that represent real racing pace. Each excluded lap gets a reason:
    lap 1, pit in/out laps, any lap touched by SC/VSC/red flag or a restart, missing time,
    slower than 107% of the driver's median green lap, or a statistical outlier within its
    stint (robust z-score from the median absolute deviation > 3.5)."""
    df = laps.copy()
    reason = pd.Series("", index=df.index, dtype=object)
    reason[df.lap_duration.isna()] = "no time"
    reason[(reason == "") & (df.lap_number == 1)] = "lap 1"
    reason[(reason == "") & df.pit_in] = "pit in"
    reason[(reason == "") & df.pit_out] = "pit out"
    reason[(reason == "") & (df.track_status != "GREEN")] = df.track_status.str.lower()
    ok = reason == ""
    med = df[ok].groupby("driver_number").lap_duration.median()
    slow = df.lap_duration > df.driver_number.map(med) * slow_pct
    reason[ok & slow] = "slow (>107%)"
    ok = reason == ""
    # robust outliers within each stint
    for _, g in df[ok].groupby(["driver_number", "stint"]):
        if len(g) < 5:
            continue
        x = g.lap_duration
        mad = (x - x.median()).abs().median()
        if mad == 0:
            continue
        z = 0.6745 * (x - x.median()) / mad
        reason[z[z.abs() > mad_k].index] = "outlier"
    df["clean"] = reason == ""
    df["excluded_reason"] = reason
    return df


def add_fuel_correction(laps: pd.DataFrame, fuel: FuelModel) -> pd.DataFrame:
    df = laps.copy()
    df["fuel_kg"] = fuel.fuel_kg(df.lap_number)
    df["lap_fc"] = df.lap_duration - fuel.correction(df.lap_number)
    return df


def degradation(laps: pd.DataFrame, min_laps: int = 5) -> pd.DataFrame:
    """Tyre degradation per stint: slope of fuel-corrected lap time vs tyre age.
    Theil-Sen estimator (median of all pairwise slopes): robust to the odd traffic lap.
    The 95% interval comes from the estimator itself."""
    rows = []
    clean = laps[laps.clean]
    for (drv, stint), g in clean.groupby(["driver_number", "stint"]):
        if len(g) < min_laps:
            continue
        slope, intercept, lo, hi = stats.theilslopes(g.lap_fc, g.tyre_age, alpha=0.95)
        rows.append({"driver_number": drv, "name_acronym": g.name_acronym.iloc[0], "team_name": g.team_name.iloc[0],
                     "team_colour": g.team_colour.iloc[0], "stint": int(stint), "compound": g.compound.iloc[0],
                     "laps": len(g), "first_lap": int(g.lap_number.min()), "last_lap": int(g.lap_number.max()),
                     "deg_s_per_lap": slope, "deg_lo": lo, "deg_hi": hi,
                     "pace_at_age1": intercept + slope * 1, "median_fc": g.lap_fc.median()})
    return pd.DataFrame(rows)


def race_pace(laps: pd.DataFrame) -> pd.DataFrame:
    """Race pace per driver = median fuel-corrected clean lap. The median ignores the odd
    traffic lap without hand-picking laps. Also the spread (IQR): small = consistent."""
    clean = laps[laps.clean]
    g = clean.groupby("driver_number")
    out = pd.DataFrame({
        "name_acronym": g.name_acronym.first(), "team_name": g.team_name.first(), "team_colour": g.team_colour.first(),
        "clean_laps": g.size(), "median_fc": g.lap_fc.median(),
        "iqr": g.lap_fc.quantile(0.75) - g.lap_fc.quantile(0.25),
        "best_lap": g.lap_duration.min(),
    }).reset_index()
    out = out[out.clean_laps >= 5].sort_values("median_fc").reset_index(drop=True)
    out["gap_to_best"] = out.median_fc - out.median_fc.min()
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def compound_summary(deg: pd.DataFrame) -> pd.DataFrame:
    if deg.empty:
        return deg
    return deg.groupby("compound").agg(stints=("deg_s_per_lap", "size"), median_deg=("deg_s_per_lap", "median"),
                                      median_pace=("pace_at_age1", "median")).reset_index()
