"""Live mode: the same analysis, updating while a session runs.

Two sources share one interface (`snapshot()` returns a RaceSession holding only the data
known "so far", plus the latest car positions):

  ReplaySource       plays a finished session back as if it were live, at any speed.
                     Free, and the best way to test everything off-season.
  OpenF1LiveSource   polls OpenF1 during a real session. Real-time access needs a paid
                     OpenF1 account (username/password); without it OpenF1 refuses (401)
                     until the session is over.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import stats

from .openf1 import OpenF1
from .session import SMALL_ENDPOINTS, RaceSession

LIVE_ENDPOINTS = ["position", "intervals", "race_control", "pit", "weather"]


class ReplaySource:
    def __init__(self, session: RaceSession, speed: float = 20.0, start_lap: int = 1):
        self.full = session
        self.speed = speed
        laps = session.t("laps")
        lap_start = laps.loc[laps.lap_number == start_lap, "date_start"].min() if not laps.empty else pd.NaT
        self.t_start = (lap_start if pd.notna(lap_start) else pd.Timestamp(session.info["date_start"])) - pd.Timedelta(seconds=5)
        self.wall0 = time.monotonic()
        self.paused_at: float | None = None

    def now(self) -> pd.Timestamp:
        elapsed = (self.paused_at if self.paused_at is not None else time.monotonic()) - self.wall0
        return self.t_start + pd.Timedelta(seconds=elapsed * self.speed)

    def toggle_pause(self) -> None:
        if self.paused_at is None:
            self.paused_at = time.monotonic()
        else:
            self.wall0 += time.monotonic() - self.paused_at
            self.paused_at = None

    def snapshot(self) -> tuple[RaceSession, pd.DataFrame]:
        now = self.now()
        tables = {}
        for name, df in self.full.tables.items():
            if df.empty:
                tables[name] = df
            elif name == "laps":
                d = df[df.date_start <= now].copy()
                end = d.date_start + pd.to_timedelta(d.lap_duration, unit="s")
                d.loc[end > now, ["lap_duration", "duration_sector_1", "duration_sector_2", "duration_sector_3"]] = np.nan
                tables[name] = d
            elif name == "stints":
                continue                              # filtered below, once laps are known
            elif name in ("session_result", "overtakes"):
                tables[name] = df.iloc[0:0]          # not known until the end
            elif "date" in df.columns:
                tables[name] = df[df.date <= now]
            else:
                tables[name] = df
        # stints: only those started by now, cut at each driver's current lap
        if "stints" in self.full.tables:
            laps_now = tables["laps"]
            cur = laps_now.groupby("driver_number").lap_number.max()
            st = self.full.tables["stints"]
            st = st[[r.lap_start <= cur.get(r.driver_number, 0) for r in st.itertuples()]].copy()
            st["lap_end"] = [min(r.lap_end, cur.get(r.driver_number, r.lap_end)) for r in st.itertuples()]
            tables["stints"] = st
        snap = RaceSession(client=self.full.client, session_key=self.full.session_key, info=self.full.info, tables=tables)
        return snap, _latest_positions(self.full.loc, now, self.full)


class OpenF1LiveSource:
    def __init__(self, client: OpenF1, session_key: int | str = "latest"):
        self.client = client
        info = client.get("sessions", cache=False, session_key=session_key)
        if not info:
            raise ValueError("No such session")
        self.info = info[0]
        self.key = self.info["session_key"]
        self.tables: dict[str, pd.DataFrame] = {}
        self.last: dict[str, pd.Timestamp] = {}
        for ep in SMALL_ENDPOINTS:
            self.tables[ep] = client.df(ep, cache=False, session_key=self.key)
        self.loc_latest = pd.DataFrame()

    def snapshot(self) -> tuple[RaceSession, pd.DataFrame]:
        c = self.client
        for ep in LIVE_ENDPOINTS:                        # append only what's new
            df = self.tables.get(ep, pd.DataFrame())
            since = df.date.max() if not df.empty and "date" in df else None
            new = c.df(ep, cache=False, session_key=self.key, **({"date>": since} if since is not None else {}))
            if not new.empty:
                self.tables[ep] = pd.concat([df, new], ignore_index=True)
        laps = self.tables.get("laps", pd.DataFrame())
        from_lap = int(laps.lap_number.max()) - 1 if not laps.empty else 1
        recent = c.df("laps", cache=False, session_key=self.key, **{"lap_number>=": max(from_lap, 1)})
        if not recent.empty:
            keep = laps[laps.lap_number < max(from_lap, 1)] if not laps.empty else laps
            self.tables["laps"] = pd.concat([keep, recent], ignore_index=True)
        self.tables["stints"] = c.df("stints", cache=False, session_key=self.key)
        now = pd.Timestamp.now(tz="UTC")
        loc = c.df("location", cache=False, session_key=self.key, **{"date>": now - pd.Timedelta(seconds=6)})
        if not loc.empty:
            loc[["x", "y"]] = loc[["x", "y"]] / 10.0
            self.loc_latest = loc.sort_values("date").groupby("driver_number").tail(1)
        snap = RaceSession(client=c, session_key=self.key, info=self.info, tables=dict(self.tables))
        pos = self.loc_latest.join(snap.driver_info(), on="driver_number") if not self.loc_latest.empty else pd.DataFrame()
        return snap, pos


def _latest_positions(locs: dict, now: pd.Timestamp, session: RaceSession) -> pd.DataFrame:
    rows = []
    for n, loc in locs.items():
        if loc.empty:
            continue
        i = loc.date.searchsorted(now)
        if i == 0 or (now - loc.date.iloc[i - 1]).total_seconds() > 5:
            continue
        r = loc.iloc[i - 1]
        rows.append({"driver_number": n, "x": r.x, "y": r.y})
    df = pd.DataFrame(rows)
    return df.join(session.driver_info(), on="driver_number") if not df.empty else df


# ---------------------------------------------------------------------- live analysis
def leaderboard(snap: RaceSession) -> pd.DataFrame:
    laps = snap.laps_table()
    di = snap.driver_info()
    pos = snap.t("position").sort_values("date").groupby("driver_number").tail(1).set_index("driver_number").position
    iv = snap.t("intervals").sort_values("date").groupby("driver_number").tail(1).set_index("driver_number")
    rows = []
    for n in di.index:
        my = laps[laps.driver_number == n].sort_values("lap_number")
        done = my.dropna(subset=["lap_duration"])
        cur = my.tail(1)
        rows.append({
            "Pos": pos.get(n, np.nan), "Driver": di.loc[n, "name_acronym"], "colour": di.loc[n, "team_colour"],
            "Gap": iv.gap_to_leader.get(n) if n in iv.index else None,
            "Interval": iv.interval.get(n) if n in iv.index else None,
            "Lap": int(cur.lap_number.iloc[0]) if not cur.empty else 0,
            "Last lap": done.lap_duration.iloc[-1] if not done.empty else np.nan,
            "Best lap": done.lap_duration.min() if not done.empty else np.nan,
            "Tyre": cur.compound.iloc[0] if not cur.empty else "",
            "Age": int(cur.tyre_age.iloc[0]) if not cur.empty and pd.notna(cur.tyre_age.iloc[0]) else None,
            "Stops": int(my.pit_in.sum()) if not my.empty else 0,
        })
    return pd.DataFrame(rows).sort_values("Pos", na_position="last").reset_index(drop=True)


def live_insights(snap: RaceSession, fuel, window: int = 5) -> pd.DataFrame:
    """Per driver, from data known so far:
      pace        median fuel-corrected time of the last `window` clean laps
      deg         current-stint degradation (Theil-Sen, needs >= 4 clean laps)
      closing     how fast the gap to the car ahead is shrinking (s/lap, + = catching),
                  slope of the official interval at the last 4 lap ends
      laps_to_drs laps until within 1.0 s of the car ahead at that rate
    """
    from .pace import add_fuel_correction, mark_clean
    laps = snap.laps_table()
    if laps.empty:
        return pd.DataFrame()
    L = add_fuel_correction(mark_clean(laps), fuel)
    rows = []
    for n, g in L.groupby("driver_number"):
        g = g.sort_values("lap_number")
        c = g[g.clean]
        last = c.tail(window)
        cur_stint = g.stint.dropna().iloc[-1] if g.stint.notna().any() else None
        cs = c[c.stint == cur_stint] if cur_stint is not None else c.iloc[0:0]
        deg = stats.theilslopes(cs.lap_fc, cs.tyre_age)[0] if len(cs) >= 4 else np.nan
        gaps = g.dropna(subset=["gap_ahead_s"]).tail(4)
        closing = -np.polyfit(gaps.lap_number, gaps.gap_ahead_s, 1)[0] if len(gaps) >= 3 and gaps.gap_ahead_s.std() > 0 else np.nan
        gap_now = gaps.gap_ahead_s.iloc[-1] if len(gaps) else np.nan
        to_drs = (gap_now - 1.0) / closing if closing and closing > 0.02 and gap_now > 1.0 else np.nan
        rows.append({"driver_number": n, "Driver": g.name_acronym.iloc[0], "pace_s": last.lap_fc.median() if len(last) else np.nan,
                     "deg_s_per_lap": deg, "gap_ahead_s": gap_now, "closing_s_per_lap": closing, "laps_to_1s": to_drs})
    return pd.DataFrame(rows)
