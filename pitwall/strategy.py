"""Pit stops: time lost, and what each stop did to track position."""
from __future__ import annotations

import numpy as np
import pandas as pd


def pit_stop_table(session, laps: pd.DataFrame) -> pd.DataFrame:
    """One row per stop.

    lane_s       time in the pit lane (entry line to exit line), from timing
    stop_s       stationary time, when available
    loss_s       race time lost = (in-lap + out-lap) - 2 x the driver's typical green lap
                 around the stop (median of clean laps within 5 laps either side).
                 This is the number strategists care about: it includes slowing for the
                 pit entry and the slow out-lap, not just the lane.
    pos_before / pos_after   position at the end of the lap before the in-lap / 2 laps after
    """
    pit = session.t("pit")
    if pit.empty:
        return pd.DataFrame()
    rows = []
    for _, p in pit.iterrows():
        d = laps[laps.driver_number == p.driver_number].set_index("lap_number")
        inlap, outlap = int(p.lap_number), int(p.lap_number) + 1
        if inlap not in d.index:
            continue
        around = d[(d.index >= inlap - 5) & (d.index <= outlap + 5) & d.get("clean", True)]
        ref = around.lap_duration.median() if len(around) >= 2 else np.nan
        t_in = d.lap_duration.get(inlap, np.nan)
        t_out = d.lap_duration.get(outlap, np.nan)
        before = d.position.get(inlap - 1, np.nan)
        after = d.position.get(outlap + 1, np.nan)
        rows.append({
            "driver_number": p.driver_number, "name_acronym": d.name_acronym.iloc[0],
            "team_colour": d.team_colour.iloc[0], "lap": inlap,
            "compound_before": d.compound.get(inlap, "?"), "compound_after": d.compound.get(outlap, "?"),
            "lane_s": p.get("lane_duration", p.get("pit_duration")), "stop_s": p.get("stop_duration"),
            "loss_s": (t_in + t_out - 2 * ref) if np.isfinite(ref) else np.nan,
            "pos_before": before, "pos_after": after,
            "neutralised": d.track_status.get(inlap, "GREEN") in ("SC", "VSC", "RED"),
        })
    return pd.DataFrame(rows).sort_values(["lap", "driver_number"]).reset_index(drop=True)


def typical_pit_loss(stops: pd.DataFrame) -> float:
    """Median loss of green-flag stops (SC/VSC stops are 'cheap' and would bias it)."""
    if stops.empty:
        return float("nan")
    green = stops[~stops.neutralised].loss_s.dropna()
    return float(green.median()) if len(green) else float(stops.loss_s.median())
