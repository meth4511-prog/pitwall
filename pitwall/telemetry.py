"""Lap telemetry: distance, accelerations, lap comparison (delta time), corner metrics.

Data: car_data at ~3.7 Hz (speed km/h, throttle %, brake on/off, gear, rpm, DRS) and
location at ~3.7 Hz (x, y metres). Every number here is derived from those samples, and
the sampling rate sets the limits: features shorter than ~0.3 s (a quick lift, a gear
blip) can fall between samples.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

G = 9.80665
DRS_OPEN = {10, 12, 14}       # OpenF1 drs codes meaning the flap is open


def lap_telemetry(session, track, driver: int, lap: int) -> pd.DataFrame:
    """Telemetry for one lap on its own clock (t = 0 at the timing line, t = lap time at the end).

    Alignment (this is what makes lap comparisons trustworthy):
      * OpenF1 lap start stamps are only accurate to about +/-0.15 s. At 300 km/h that's
        ~13 m, and comparing two laps whose distance axes are shifted by 20 m makes fake
        delta spikes of up to a second at slow corners.
      * So distance is anchored to where the car physically is: speed is integrated over
        time (smooth), then shifted by the median difference to the car's measured position
        along the racing line (accurate on average). Distance 0 = the timing line.
      * The lap clock starts when that distance crosses 0 and is stretched (by ~0.1%) so
        the lap ends at exactly the official lap time.
    Diagnostics in .attrs: line_offset_s (how late/early the lap stamp was), clock_stretch.
    Without position data it falls back to integrating from the lap stamp.
    """
    laps = session.laps_table()
    row = laps[(laps.driver_number == driver) & (laps.lap_number == lap)]
    car = session.car.get(driver)
    if row.empty or car is None or car.empty or pd.isna(row.iloc[0].lap_duration):
        return pd.DataFrame()
    row = row.iloc[0]
    t0, T = row.date_start, float(row.lap_duration)
    pad = pd.Timedelta(seconds=3)
    c = car[(car.date >= t0 - pad) & (car.date <= row.date_end + pad)]
    if len(c) < 10:
        return pd.DataFrame()
    tc = (c.date - t0).dt.total_seconds().to_numpy()
    v_all = c.speed.to_numpy(float) / 3.6
    d_int = np.r_[0.0, np.cumsum(0.5 * (v_all[1:] + v_all[:-1]) * np.diff(tc))]
    d_int = d_int + 1e-6 * np.arange(len(d_int))                # strictly increasing for interp

    loc = session.loc.get(driver)
    aligned = False
    xs = ys = None
    if loc is not None and not loc.empty:
        l = loc[(loc.date >= t0 - pad) & (loc.date <= row.date_end + pad)]
        if len(l) > 20:
            tl = (l.date - t0).dt.total_seconds().to_numpy()
            xs, ys = np.interp(tc, tl, l.x.to_numpy()), np.interp(tc, tl, l.y.to_numpy())
            s_geo = track.project(xs, ys).astype(float)
            Ltr = track.length
            s_geo[(tc < T / 2) & (s_geo > Ltr / 2)] -= Ltr          # just before the line
            s_geo[(tc > T / 2) & (s_geo < Ltr / 2)] += Ltr          # just after the next crossing
            mid = (tc > 0.1 * T) & (tc < 0.9 * T) & (track.offset(xs, ys) < 15)
            if mid.sum() > 20:
                shift = float(np.median(s_geo[mid] - d_int[mid]))
                dist = d_int + shift
                if dist[0] < 0 < dist[-1] and dist[0] < Ltr < dist[-1]:
                    t_start = float(np.interp(0.0, dist, tc))
                    t_end = float(np.interp(Ltr, dist, tc))
                    stretch = (t_end - t_start) / T
                    t_lap = (tc - t_start) / stretch                     # lap clock
                    aligned = True
    if not aligned:                                               # fallback: lap stamp as t = 0
        t_lap, t_start, stretch = tc, 0.0, 1.0
        d0 = float(np.interp(0.0, tc, d_int)); d1 = float(np.interp(T, tc, d_int))
        dist = (d_int - d0) * track.length / (d1 - d0)

    inside = (t_lap > 0) & (t_lap < T)
    t = np.r_[0.0, t_lap[inside], T]
    def at(vals):
        vals = np.asarray(vals, float)
        return np.r_[np.interp(0.0, t_lap, vals), vals[inside], np.interp(T, t_lap, vals)]
    out = pd.DataFrame({"t": t, "distance": np.clip(at(dist), 0, track.length), "speed": at(c.speed)})
    out.loc[0, "distance"], out.loc[len(out) - 1, "distance"] = 0.0, track.length
    for col, name in [("throttle", "throttle"), ("brake", "brake"), ("n_gear", "gear"), ("rpm", "rpm"), ("drs", "drs")]:
        if col in c:
            vals = at(c[col])
            out[name] = np.round(vals) if name in ("gear", "drs") else vals
    out["brake"] = (out["brake"] > 0).astype(int)
    out["drs_open"] = out["drs"].isin(DRS_OPEN).astype(int) if "drs" in out else 0
    if xs is not None:
        out["x"], out["y"] = at(xs), at(ys)
    v = out.speed.to_numpy() / 3.6
    out.attrs.update(lap_time=T, aligned=aligned, line_offset_s=float(t_start), clock_stretch=float(stretch),
                     dist_scale=float(track.length / max(float(np.interp(T, t, np.r_[0.0, np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))])), 1e-9))
                     if len(t) > 1 else 1.0)

    out["g_long"] = longitudinal_g(out["t"].to_numpy(), v)
    # Lateral g = v^2 * curvature, curvature looked up where the car really is. An ESTIMATE
    # (about +/-20%): 3.7 Hz positions can't resolve the line through a corner precisely.
    s_geo_out = track.project(out["x"], out["y"]) if "x" in out else out["distance"].to_numpy()
    out["g_lat"] = (v ** 2) * track.curvature_at(s_geo_out) / G
    return out


def longitudinal_g(t: np.ndarray, v: np.ndarray) -> np.ndarray:
    """dv/dt / g. Speed is smoothed first (Savitzky-Golay, ~1.3 s window) because
    differentiating raw 1 km/h steps at 3.7 Hz would be pure noise."""
    if len(v) < 7:
        return np.gradient(v, t) / G
    vs = savgol_filter(v, window_length=5, polyorder=2)
    return np.gradient(vs, t) / G


# ------------------------------------------------------------------ comparison
def compare_laps(tel_a: pd.DataFrame, tel_b: pd.DataFrame, length: float, step: float = 2.0,
                 n_minisectors: int = 25) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Delta time of lap B relative to lap A along the track.

    At each distance s:  delta(s) = t_B(s) - t_A(s)  (positive = B is behind A).
    t(s) comes from interpolating each lap's time-vs-distance curve. At s = lap length this
    equals lap_time_B - lap_time_A exactly.
    """
    grid = np.arange(0.0, length + 1e-9, step)
    grid[-1] = min(grid[-1], length)
    ta = np.interp(grid, tel_a.distance, tel_a.t)
    tb = np.interp(grid, tel_b.distance, tel_b.t)
    df = pd.DataFrame({"distance": grid, "t_a": ta, "t_b": tb, "delta": tb - ta,
                       "speed_a": np.interp(grid, tel_a.distance, tel_a.speed),
                       "speed_b": np.interp(grid, tel_b.distance, tel_b.speed)})
    edges = np.linspace(0, length, n_minisectors + 1)
    rows = []
    for i in range(n_minisectors):
        a0, a1 = np.interp([edges[i], edges[i + 1]], grid, ta)
        b0, b1 = np.interp([edges[i], edges[i + 1]], grid, tb)
        rows.append({"minisector": i + 1, "s_start": edges[i], "s_end": edges[i + 1],
                     "time_a": a1 - a0, "time_b": b1 - b0, "faster": "A" if (a1 - a0) < (b1 - b0) else "B"})
    return df, pd.DataFrame(rows)


# ------------------------------------------------------------------ corners
def corner_metrics(tel: pd.DataFrame, corners: pd.DataFrame, length: float) -> pd.DataFrame:
    """Per corner: braking point, entry / minimum / exit speed, throttle pick-up.

    Window: from half-way to the previous corner to half-way to the next one.
      brake_point_m   metres before the speed minimum where the brake first goes on
      entry_kph       speed at the brake point (or window max if no brake was used)
      min_kph, apex_s minimum speed and where it happens
      exit_kph        speed 100 m after the minimum
      throttle_on_m   metres after the minimum where throttle first reaches 90 %
      time_s          time spent in the window
    """
    if tel.empty or corners.empty:
        return pd.DataFrame()
    cs = corners.s.to_numpy()
    rows = []
    for i, c in enumerate(cs):
        prev_c = cs[i - 1] - (length if i == 0 else 0)
        next_c = cs[(i + 1) % len(cs)] + (length if i == len(cs) - 1 else 0)
        lo, hi = (prev_c + c) / 2, (c + next_c) / 2
        d = tel.distance.to_numpy()
        m = (d >= max(lo, 0)) & (d <= min(hi, length))
        w = tel[m]
        if len(w) < 4:
            continue
        imin = w.speed.idxmin()
        apex_s, vmin = tel.loc[imin, "distance"], tel.loc[imin, "speed"]
        before = w[w.distance <= apex_s]
        braking = before[before.brake == 1]
        if not braking.empty:
            bp = braking.distance.iloc[0]
            entry = np.interp(bp, tel.distance, tel.speed)
        else:
            bp = before.loc[before.speed.idxmax(), "distance"] if not before.empty else apex_s
            entry = before.speed.max() if not before.empty else vmin
        after = w[w.distance >= apex_s]
        on = after[after.throttle >= 90] if "throttle" in after else after.iloc[0:0]
        rows.append({
            "corner": int(corners.corner.iloc[i]), "apex_s": apex_s,
            "brake_point_m": apex_s - bp, "entry_kph": entry, "min_kph": vmin,
            "exit_kph": float(np.interp(min(apex_s + 100, length), tel.distance, tel.speed)),
            "throttle_on_m": (on.distance.iloc[0] - apex_s) if not on.empty else np.nan,
            "time_s": float(np.interp(w.distance.iloc[-1], tel.distance, tel.t) - np.interp(w.distance.iloc[0], tel.distance, tel.t)),
        })
    return pd.DataFrame(rows)


def lap_summary(tel: pd.DataFrame) -> dict:
    """Headline numbers for a lap."""
    if tel.empty:
        return {}
    dt = np.diff(tel.t.to_numpy())
    mid = lambda col: (tel[col].to_numpy()[1:] + tel[col].to_numpy()[:-1]) / 2
    T = tel.t.iloc[-1]
    return {
        "lap_time_s": T,
        "top_speed_kph": float(tel.speed.max()),
        "avg_speed_kph": float(tel.distance.iloc[-1] / T * 3.6),
        "full_throttle_pct": float((dt * (mid("throttle") >= 98)).sum() / T * 100) if "throttle" in tel else np.nan,
        "braking_pct": float((dt * (mid("brake") > 0)).sum() / T * 100),
        "max_decel_g": float(-tel.g_long.min()),
        "max_lat_g": float(tel.g_lat.abs().max()),
        "gear_changes": int((tel.gear.diff().fillna(0) != 0).sum()) if "gear" in tel else 0,
        "dist_scale": tel.attrs.get("dist_scale", np.nan),
    }
