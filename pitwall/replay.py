"""Race replay: every car on the track map, with the official running order and gaps.

Python prepares compact data (positions every 0.5 s, telemetry every 1 s, timing events);
a small self-contained HTML/JavaScript player animates it. The HTML works offline and can
be saved and shared as a single file.

Where each number comes from:
  car positions        OpenF1 location (x, y), linearly interpolated between samples
  running order        OpenF1 position feed (official, changes at timing lines)
  gaps / intervals     OpenF1 intervals feed (official)
  tyre + age           stints table, from the lap each driver is on
  PIT flag             the car is > 12 m off the racing line and below 130 km/h
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .session import COMPOUND_COLOURS

TEMPLATE = Path(__file__).with_name("replay_template.html")


def build_replay_data(session, track, frame_dt: float = 0.5, tel_dt: float = 1.0) -> dict:
    laps = session.laps_table()
    di = session.driver_info()
    if session.is_race and not laps.empty:
        t0 = laps.loc[laps.lap_number == 1, "date_start"].min() - pd.Timedelta(seconds=20)
    else:
        t0 = pd.Timestamp(session.info["date_start"])
    t_end = laps.date_end.max() + pd.Timedelta(seconds=40) if not laps.empty else pd.Timestamp(session.info["date_end"])
    n = int((t_end - t0).total_seconds() / frame_dt) + 1
    grid = np.arange(n) * frame_dt
    n_tel = int((t_end - t0).total_seconds() / tel_dt) + 1
    grid_tel = np.arange(n_tel) * tel_dt
    sec = lambda ts: (pd.to_datetime(ts) - t0).dt.total_seconds().to_numpy() if hasattr(ts, "dt") else (ts - t0).total_seconds()

    drivers, pit_windows, outs = [], [], {}
    results = session.results()
    dnf = set(results.loc[results.get("dnf", pd.Series(False, index=results.index)).fillna(False).astype(bool), "driver_number"]) if not results.empty else set()
    for num in sorted(session.loc):
        loc = session.loc[num]
        if loc.empty:
            continue
        tl = sec(loc.date)
        ok = (tl > -60) & (tl < grid[-1] + 60)
        tl, lx, ly = tl[ok], loc.x.to_numpy()[ok], loc.y.to_numpy()[ok]
        if len(tl) < 10:
            continue
        x = np.interp(grid, tl, lx); y = np.interp(grid, tl, ly)
        # hide where the nearest real sample is > 3 s away (no data)
        idx = np.clip(np.searchsorted(tl, grid), 1, len(tl) - 1)
        nearest = np.minimum(np.abs(grid - tl[idx - 1]), np.abs(grid - tl[idx]))
        hidden = nearest > 3.0
        if num in dnf:
            my = laps[laps.driver_number == num]
            last = my.date_end.max() if my.date_end.notna().any() else my.date_start.max()
            if pd.notna(last):
                outs[int(num)] = float(sec(last) + 60)
        car = session.car.get(num, pd.DataFrame())
        tel = {}
        if not car.empty:
            tc = sec(car.date)
            for col, key in [("speed", "v"), ("n_gear", "g"), ("throttle", "th"), ("brake", "br")]:
                if col in car:
                    tel[key] = np.round(np.interp(grid_tel, tc, car[col].to_numpy(float))).astype(int).tolist()
        # pit / off-line windows
        speed_f = np.interp(grid, sec(car.date), car.speed.to_numpy(float)) if not car.empty else np.zeros_like(grid)
        off = track.offset(x, y)
        pit = (off > 12) & (speed_f < 130) & ~hidden
        for a, b in _runs(pit):
            if (b - a) * frame_dt > 3:
                pit_windows.append([int(num), round(grid[a], 1), round(grid[min(b, n - 1)], 1)])
        xs = np.round(x * 10).astype(int).tolist(); ys = np.round(y * 10).astype(int).tolist()
        for i in np.where(hidden)[0]:
            xs[i] = None; ys[i] = None
        info = di.loc[num] if num in di.index else None
        drivers.append({"n": int(num), "code": info.name_acronym if info is not None else str(num),
                        "team": info.team_name if info is not None else "", "col": info.team_colour if info is not None else "#888",
                        "x": xs, "y": ys, **tel})

    # Official timing events
    pos = session.t("position")
    pos_ev = [[round(float(t), 2), int(d), int(p)] for t, d, p in zip(sec(pos.date), pos.driver_number, pos.position)] if not pos.empty else []
    iv = session.t("intervals")
    gap_ev = []
    race_start = 20.0 if session.is_race else 0.0
    if not iv.empty:
        for t, d, g, i in zip(sec(iv.date), iv.driver_number, iv.gap_to_leader, iv.interval):
            if t >= race_start:                  # pre-race values are formation-lap leftovers
                gap_ev.append([round(float(t), 2), int(d), _fmt_gap(g), _fmt_gap(i)])
    lap_ev = [[round(float(t), 2), int(d), int(l)] for t, d, l in zip(sec(laps.date_start), laps.driver_number, laps.lap_number)] if not laps.empty else []
    tyres = []
    for _, st in session.t("stints").iterrows():
        tyres.append([int(st.driver_number), int(st.lap_start), int(st.lap_end), st.compound or "UNKNOWN",
                      int(st.tyre_age_at_start or 0)])
    rc = session.t("race_control")
    msgs = [[round(float(t), 1), str(m)] for t, m in zip(sec(rc.date), rc.message)] if not rc.empty else []
    neut = session.neutralisations()
    flags = [[round(float(sec(r.start)), 1), round(float(sec(r.end)), 1), r.status] for r in neut.itertuples()]

    step = max(1, int(round(4 / (track.s[1] - track.s[0]))))       # outline every ~4 m
    outline = [[round(float(a), 1), round(float(b), 1)] for a, b in zip(track.x[::step], track.y[::step])]
    sx, sy = track.xy_at(np.array([0.0, 15.0]))
    corners = []
    for c in track.corners.itertuples():
        cx, cy = track.xy_at(np.array([c.s]))
        corners.append([int(c.corner), round(float(cx[0]), 1), round(float(cy[0]), 1)])
    return {
        "title": session.title, "frame_dt": frame_dt, "tel_dt": tel_dt, "n": n,
        "total_laps": int(laps.lap_number.max()) if not laps.empty else 0,
        "race_start": race_start,
        "outline": outline, "start": [[float(sx[0]), float(sy[0])], [float(sx[1]), float(sy[1])]],
        "corners": corners, "drivers": drivers, "pos": pos_ev, "gaps": gap_ev, "laps": lap_ev, "tyres": tyres,
        "pits": pit_windows, "outs": outs, "msgs": msgs, "flags": flags, "compound_colours": COMPOUND_COLOURS,
    }


def replay_html(data: dict, height: int = 720) -> str:
    html = TEMPLATE.read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return html.replace("/*__DATA__*/null", payload).replace("__HEIGHT__", str(height))


def _runs(mask: np.ndarray):
    if not mask.any():
        return []
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _fmt_gap(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (int, float, np.floating)):
        return round(float(v), 3)
    return str(v)
