"""Load one session from OpenF1 and assemble tidy tables.

The central table is `RaceSession.laps_table()`: one row per driver-lap with timing, tyre,
stint, pit, track-status, position, weather and traffic information joined in.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .openf1 import OpenF1

SMALL_ENDPOINTS = ["drivers", "laps", "stints", "pit", "position", "intervals",
                   "race_control", "weather", "session_result", "overtakes"]
COMPOUND_COLOURS = {"SOFT": "#e8002d", "MEDIUM": "#ffd12e", "HARD": "#f0f0ec",
                    "INTERMEDIATE": "#43b02a", "WET": "#0067ad", "UNKNOWN": "#888888"}


def list_meetings(client: OpenF1, year: int) -> pd.DataFrame:
    m = client.df("meetings", year=year)
    if m.empty:
        return m
    return m.sort_values("date_start").reset_index(drop=True)


def list_sessions(client: OpenF1, meeting_key: int) -> pd.DataFrame:
    s = client.df("sessions", meeting_key=meeting_key)
    return s.sort_values("date_start").reset_index(drop=True) if not s.empty else s


def neutralisation_timeline(race_control: pd.DataFrame) -> pd.DataFrame:
    """Turn race-control messages into intervals [start, end) with status SC / VSC / RED.

    Rules (from how race control words its messages):
      'SAFETY CAR DEPLOYED' -> SC, 'VIRTUAL SAFETY CAR DEPLOYED' -> VSC, flag RED -> RED.
      The neutralisation lasts until the next track-wide CLEAR or GREEN flag.
    """
    if race_control.empty:
        return pd.DataFrame(columns=["start", "end", "status"])
    rc = race_control.sort_values("date")
    out, current, start = [], None, None
    for _, r in rc.iterrows():
        msg = (r.get("message") or "").upper()
        flag, scope = r.get("flag"), r.get("scope")
        new = None
        if r.get("category") == "SafetyCar" and "DEPLOYED" in msg:
            new = "VSC" if "VIRTUAL" in msg else "SC"
        elif flag == "RED" and scope == "Track":
            new = "RED"
        if new:
            if current and current != new:
                out.append((start, r["date"], current))
                start = r["date"]
            elif not current:
                start = r["date"]
            current = new
        elif current and scope == "Track" and flag in ("CLEAR", "GREEN"):
            out.append((start, r["date"], current))
            current, start = None, None
    if current:
        out.append((start, rc["date"].max(), current))
    return pd.DataFrame(out, columns=["start", "end", "status"])


@dataclass
class RaceSession:
    client: OpenF1
    session_key: int
    info: dict = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    car: dict[int, pd.DataFrame] = field(default_factory=dict)
    loc: dict[int, pd.DataFrame] = field(default_factory=dict)

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, client: OpenF1, session_key: int, telemetry: bool = True,
             drivers: list[int] | None = None,
             progress: Callable[[float, str], None] | None = None) -> "RaceSession":
        info_rows = client.get("sessions", session_key=session_key)
        if not info_rows:
            raise ValueError(f"No session with key {session_key}")
        info = info_rows[0]
        # Only cache sessions that are over (an ongoing session would freeze half-finished data)
        end = pd.Timestamp(info["date_end"])
        finished = pd.Timestamp.now(tz="UTC") > end + pd.Timedelta(hours=1)
        s = cls(client=client, session_key=session_key, info=info)
        steps = len(SMALL_ENDPOINTS) + (0 if not telemetry else 40)
        done = 0

        def tick(msg: str) -> None:
            nonlocal done
            done += 1
            if progress:
                progress(min(done / steps, 1.0), msg)

        for ep in SMALL_ENDPOINTS:
            s.tables[ep] = client.df(ep, cache=finished, session_key=session_key)
            tick(f"{ep}")
        if telemetry:
            numbers = drivers or sorted(s.tables["drivers"]["driver_number"].unique().tolist())
            steps = len(SMALL_ENDPOINTS) + 2 * len(numbers)
            for n in numbers:
                s.car[n] = _clean_car(client.df("car_data", cache=finished, session_key=session_key, driver_number=n))
                tick(f"car data #{n}")
                s.loc[n] = _clean_loc(client.df("location", cache=finished, session_key=session_key, driver_number=n))
                tick(f"positions #{n}")
        return s

    # ------------------------------------------------------------------ basics
    def t(self, name: str) -> pd.DataFrame:
        return self.tables.get(name, pd.DataFrame())

    @property
    def is_race(self) -> bool:
        return self.info.get("session_type") == "Race"

    @property
    def title(self) -> str:
        return f"{self.info.get('year')} {self.info.get('location', '')} - {self.info.get('session_name', '')}"

    def driver_info(self) -> pd.DataFrame:
        d = self.t("drivers").drop_duplicates("driver_number").copy()
        d["team_colour"] = "#" + d["team_colour"].fillna("888888").astype(str).str.lstrip("#")
        d["name_acronym"] = d["name_acronym"].fillna(d["driver_number"].astype(str))
        return d.set_index("driver_number")[["name_acronym", "full_name", "team_name", "team_colour"]]

    def colour(self, driver: int) -> str:
        di = self.driver_info()
        return di.loc[driver, "team_colour"] if driver in di.index else "#888888"

    def acronym(self, driver: int) -> str:
        di = self.driver_info()
        return di.loc[driver, "name_acronym"] if driver in di.index else str(driver)

    def neutralisations(self) -> pd.DataFrame:
        return neutralisation_timeline(self.t("race_control"))

    def results(self) -> pd.DataFrame:
        r = self.t("session_result")
        if r.empty:
            return r
        r = r.join(self.driver_info(), on="driver_number")
        return r.sort_values("position", na_position="last").reset_index(drop=True)

    # ------------------------------------------------------------------ laps table
    def invalidate(self) -> None:
        """Call after tables change (live mode) so derived tables are rebuilt."""
        self.__dict__.pop("_laps_cache", None)

    def laps_table(self) -> pd.DataFrame:
        cached = self.__dict__.get("_laps_cache")
        if cached is not None:
            return cached
        out = self._build_laps_table()
        self.__dict__["_laps_cache"] = out
        return out

    def _build_laps_table(self) -> pd.DataFrame:
        laps = self.t("laps").copy()
        if laps.empty:
            return laps
        laps = laps.sort_values(["driver_number", "lap_number"]).reset_index(drop=True)
        laps["date_start"] = laps["date_start"].dt.as_unit("ns")
        laps["date_end"] = (laps["date_start"] + pd.to_timedelta(laps["lap_duration"], unit="s")).dt.as_unit("ns")
        laps = laps.join(self.driver_info(), on="driver_number")

        # Tyres: each lap gets its stint, compound and tyre age (laps on that set, incl. this one)
        laps["stint"] = np.nan; laps["compound"] = "UNKNOWN"; laps["tyre_age"] = np.nan
        for _, st in self.t("stints").iterrows():
            m = (laps.driver_number == st.driver_number) & laps.lap_number.between(st.lap_start, st.lap_end)
            laps.loc[m, "stint"] = st.stint_number
            laps.loc[m, "compound"] = st.compound or "UNKNOWN"
            age0 = st.tyre_age_at_start if pd.notna(st.tyre_age_at_start) else 0
            laps.loc[m, "tyre_age"] = age0 + laps.loc[m, "lap_number"] - st.lap_start + 1

        # Pit laps: the pit record's lap is the IN-lap; the next lap is the OUT-lap
        laps["pit_in"] = False
        for _, p in self.t("pit").iterrows():
            laps.loc[(laps.driver_number == p.driver_number) & (laps.lap_number == p.lap_number), "pit_in"] = True
        laps["pit_out"] = laps["is_pit_out_lap"].fillna(False).astype(bool)

        # Track status: did the lap overlap a SC / VSC / red-flag period?
        laps["track_status"] = "GREEN"
        neut = self.neutralisations()
        for _, n in neut.iterrows():
            m = (laps.date_start < n.end) & (laps.date_end > n.start)
            laps.loc[m, "track_status"] = n.status
        # The lap after a neutralisation ends is a restart lap (bunched field, cold tyres)
        for _, n in neut.iterrows():
            m = (laps.date_start >= n.end) & (laps.date_start < n.end + pd.Timedelta(seconds=150)) & (laps.track_status == "GREEN")
            first = laps[m].groupby("driver_number").head(1).index
            laps.loc[first, "track_status"] = "RESTART"

        laps = _join_asof_by_driver(laps, self.t("position"), "position", "position")
        iv = self.t("intervals").copy()
        if not iv.empty:
            iv["interval_s"] = pd.to_numeric(iv["interval"], errors="coerce")
            iv["gap_to_leader_s"] = pd.to_numeric(iv["gap_to_leader"], errors="coerce")
            laps = _join_asof_by_driver(laps, iv, "interval_s", "gap_ahead_s")
            laps = _join_asof_by_driver(laps, iv, "gap_to_leader_s", "gap_to_leader_s")
        w = self.t("weather")
        if not w.empty:
            w = w.sort_values("date")
            # laps without a time (e.g. a car that retired mid-lap) use their start time
            key = laps["date_end"].fillna(laps["date_start"])
            laps = laps.assign(_wkey=key).dropna(subset=["_wkey"]).sort_values("_wkey")
            laps = pd.merge_asof(laps, w[["date", "track_temperature", "air_temperature", "rainfall"]],
                                 left_on="_wkey", right_on="date", direction="nearest").drop(columns=["date", "_wkey"])
        return laps.sort_values(["driver_number", "lap_number"]).reset_index(drop=True)

    # ------------------------------------------------------------------ race timing
    def race_time_table(self) -> pd.DataFrame:
        """Elapsed race time at the end of each lap, and the gap to the leader on that lap.

        Gap on lap n = (time driver finished lap n) - (time the leader finished lap n).
        Lap end times come straight from timing (lap start + lap duration), so the gaps are
        exact to the millisecond where the timing data is complete."""
        laps = self.laps_table()
        if laps.empty:
            return laps
        start = laps.loc[laps.lap_number == 1, "date_start"].min()
        laps = laps.dropna(subset=["date_end"]).copy()
        laps["race_time_s"] = (laps["date_end"] - start).dt.total_seconds()
        lead = laps.groupby("lap_number")["race_time_s"].min().rename("leader_time_s")
        laps = laps.join(lead, on="lap_number")
        laps["gap_computed_s"] = laps["race_time_s"] - laps["leader_time_s"]
        laps["order_on_lap"] = laps.groupby("lap_number")["race_time_s"].rank(method="first").astype(int)
        # Official gap: the timing update nearest the driver's line crossing (within 1.5 s).
        # (Matches the official classification exactly at the flag; the computed gap agrees
        # within about +/-0.1 s because lap start stamps are approximate.)
        laps["gap_s"] = laps["gap_computed_s"]
        iv = self.t("intervals")
        if not iv.empty:
            iv = iv[["date", "driver_number", "gap_to_leader"]].copy()
            iv["g"] = pd.to_numeric(iv["gap_to_leader"], errors="coerce")
            iv["date"] = iv["date"].dt.as_unit("ns")
            iv = iv.dropna(subset=["g"]).sort_values("date")
            l2 = laps.sort_values("date_end")
            m = pd.merge_asof(l2[["driver_number", "lap_number", "date_end"]], iv[["date", "driver_number", "g"]],
                              left_on="date_end", right_on="date", by="driver_number", direction="nearest",
                              tolerance=pd.Timedelta(seconds=1.5))
            official = m.set_index(["driver_number", "lap_number"])["g"]
            idx = pd.MultiIndex.from_frame(laps[["driver_number", "lap_number"]])
            vals = official.reindex(idx).to_numpy()
            laps["gap_official_s"] = vals
            laps["gap_s"] = np.where(np.isnan(vals), laps["gap_computed_s"], vals)
        return laps


# ---------------------------------------------------------------------- helpers
def _clean_car(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    keep = ["date", "speed", "throttle", "brake", "n_gear", "rpm", "drs"]
    df = df[[c for c in keep if c in df.columns]].sort_values("date").drop_duplicates("date")
    return df.reset_index(drop=True)


def _clean_loc(df: pd.DataFrame) -> pd.DataFrame:
    """Location is in decimetres; convert to metres and drop the (0,0,0) 'no fix' rows."""
    if df.empty:
        return df
    df = df[["date", "x", "y", "z"]].sort_values("date").drop_duplicates("date")
    df = df[~((df.x == 0) & (df.y == 0) & (df.z == 0))].copy()
    df[["x", "y", "z"]] = df[["x", "y", "z"]] / 10.0
    return df.reset_index(drop=True)


def _join_asof_by_driver(laps: pd.DataFrame, src: pd.DataFrame, col: str, new: str) -> pd.DataFrame:
    """Value of `col` in `src` at each lap's end (last update at or before date_end)."""
    if src.empty or col not in src.columns:
        laps[new] = np.nan
        return laps
    s = src[["date", "driver_number", col]].dropna(subset=["date"]).sort_values("date")
    s["date"] = s["date"].dt.as_unit("ns")
    laps = laps.sort_values("date_end")
    has_end = laps["date_end"].notna()
    merged = pd.merge_asof(laps[has_end], s.rename(columns={col: new}), left_on="date_end", right_on="date",
                           by="driver_number", direction="backward").drop(columns="date")
    rest = laps[~has_end].copy(); rest[new] = np.nan
    return pd.concat([merged, rest], ignore_index=True)
