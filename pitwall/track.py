"""Track geometry: a smooth closed centreline built from real car positions.

Why: raw positions arrive ~4 times a second (a point every ~20-90 m at race speed). To
measure distance along the lap, curvature (for lateral g) and where every car is (for the
replay), we fit a periodic smoothing spline through one clean reference lap and sample it
every metre.

  s       distance along the line from the timing line (start/finish), metres
  kappa   signed curvature 1/R (1/m). Lateral acceleration = v^2 * kappa.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import splev, splprep
from scipy.signal import find_peaks
from scipy.spatial import cKDTree


@dataclass
class TrackModel:
    x: np.ndarray            # centreline, metres, one point per `step` metres
    y: np.ndarray
    s: np.ndarray            # distance from the timing line
    kappa: np.ndarray        # curvature (1/m), positive = left-hand bend
    length: float
    corners: pd.DataFrame    # columns: corner, s, min_speed_kph (from the reference lap)
    ref_driver: int | None = None
    ref_lap: int | None = None

    def __post_init__(self) -> None:
        self._tree = cKDTree(np.column_stack([self.x, self.y]))

    # ---------------------------------------------------------------- construction
    @classmethod
    def from_points(cls, px: np.ndarray, py: np.ndarray, step: float = 1.0,
                    smoothing: float | None = None) -> "TrackModel":
        """Fit a closed curve through ordered points of ONE lap (first point = timing line)."""
        px, py = np.asarray(px, float), np.asarray(py, float)
        keep = np.r_[True, np.hypot(np.diff(px), np.diff(py)) > 1e-3]    # drop repeated points
        px, py = px[keep], py[keep]
        if np.hypot(px[-1] - px[0], py[-1] - py[0]) < 1e-3:             # already closed
            px, py = px[:-1], py[:-1]
        n = len(px)
        if smoothing is None:
            smoothing = n * 1.0 ** 2          # ~1 m positional noise per point
        tck, _ = splprep([np.r_[px, px[0]], np.r_[py, py[0]]], s=smoothing, per=1, k=3)
        # Arc length by dense evaluation, then resample every `step` metres
        u_dense = np.linspace(0, 1, 20000, endpoint=False)
        xd, yd = splev(u_dense, tck)
        seg = np.hypot(np.diff(np.r_[xd, xd[0]]), np.diff(np.r_[yd, yd[0]]))
        s_dense = np.r_[0, np.cumsum(seg)[:-1]]
        length = float(seg.sum())
        s = np.arange(0, length, step)
        u = np.interp(s, s_dense, u_dense)
        x, y = splev(u, tck)
        dx, dy = splev(u, tck, der=1)
        ddx, ddy = splev(u, tck, der=2)
        kappa = (dx * ddy - dy * ddx) / np.power(dx * dx + dy * dy, 1.5)
        return cls(x=np.asarray(x), y=np.asarray(y), s=s, kappa=np.asarray(kappa), length=length,
                   corners=pd.DataFrame(columns=["corner", "s", "min_speed_kph"]))

    @classmethod
    def from_session(cls, session, driver: int | None = None, lap: int | None = None) -> "TrackModel":
        """Use a clean, fast, fully-sampled green-flag lap as the reference line."""
        laps = session.laps_table()
        cand = laps[(laps.track_status == "GREEN") & ~laps.pit_in & ~laps.pit_out & (laps.lap_number > 1)
                    & laps.lap_duration.notna() & laps.driver_number.isin(list(session.loc))]
        if driver is not None:
            cand = cand[cand.driver_number == driver]
        if lap is not None:
            cand = cand[cand.lap_number == lap]
        best = None
        for _, row in cand.sort_values("lap_duration").head(15).iterrows():
            pts = _lap_points(session, row)
            if pts is not None and len(pts) > 0.8 * row.lap_duration * 3.5:   # well sampled?
                best = (row, pts)
                break
        if best is None:
            raise ValueError("No well-sampled clean lap to build the track from.")
        row, pts = best
        tm0 = cls.from_points(pts.x.values, pts.y.values)
        tm = tm0.refine(session, cand) or tm0
        tm = tm.calibrate_line(session, cand)
        tm.ref_driver, tm.ref_lap = int(row.driver_number), int(row.lap_number)
        tm.corners = tm.detect_corners(session, row)
        return tm

    def refine(self, session, clean_laps: pd.DataFrame, max_laps: int = 400, bin_m: float = 5.0) -> "TrackModel | None":
        """Average line of many clean laps: project every position sample onto this line,
        take the median (x, y) in each 5 m bin, fit a new smooth closed curve through the
        bin medians. Hundreds of laps average out position noise far better than one lap."""
        laps = clean_laps.sample(min(len(clean_laps), max_laps), random_state=0) if len(clean_laps) > max_laps else clean_laps
        xs, ys = [], []
        for _, row in laps.iterrows():
            loc = session.loc.get(int(row.driver_number))
            if loc is None or loc.empty:
                continue
            m = (loc.date >= row.date_start) & (loc.date < row.date_end)
            xs.append(loc.x[m].to_numpy()); ys.append(loc.y[m].to_numpy())
        if not xs:
            return None
        X, Y = np.concatenate(xs), np.concatenate(ys)
        keep = self.offset(X, Y) < 15.0                  # drop pit lane / off-track samples
        X, Y = X[keep], Y[keep]
        S = self.project(X, Y)
        g = pd.DataFrame({"b": np.floor(S / bin_m).astype(int), "x": X, "y": Y}).groupby("b")
        med = g.median()[g.size() >= 5]
        if len(med) < 0.8 * self.length / bin_m:          # too many empty bins: keep the single lap
            return None
        return TrackModel.from_points(med.x.to_numpy(), med.y.to_numpy(), smoothing=float(len(med)))

    def calibrate_line(self, session, clean_laps: pd.DataFrame, max_laps: int = 300) -> "TrackModel":
        """Put s = 0 exactly where timing says laps start.

        For each clean lap, find where the car was (on this line) at the official lap-start
        instant, interpolating between the two position samples around it. The median of
        those signed distances is the offset of our origin from the real timing line; shift
        the line by it. (Raw offset is typically 10-30 m: the first sample of a lap comes
        after the line, and positions lag timing by a fraction of a second.)"""
        laps = clean_laps.sample(min(len(clean_laps), max_laps), random_state=1) if len(clean_laps) > max_laps else clean_laps
        offs = []
        L = self.length
        for d, g in laps.groupby("driver_number"):
            loc = session.loc.get(int(d))
            if loc is None or len(loc) < 10:
                continue
            tl = loc.date.astype("int64").to_numpy() / 1e9
            sg = self.project(loc.x.to_numpy(), loc.y.to_numpy())
            for ts in g.date_start:
                tq = ts.value / 1e9
                i = np.searchsorted(tl, tq)
                if i < 1 or i >= len(tl) or tl[i] - tl[i - 1] > 1.0:
                    continue
                s0, s1 = sg[i - 1], sg[i]
                if s1 < s0 - L / 2:
                    s1 += L                      # crossed our current origin between samples
                st = s0 + (s1 - s0) * (tq - tl[i - 1]) / (tl[i] - tl[i - 1])
                offs.append((st + L / 2) % L - L / 2)
        if len(offs) < 10:
            return self
        shift = float(np.median(offs))           # where the real line sits on our s axis
        step = self.s[1] - self.s[0]
        k = int(round(shift / step))
        x, y, kap = np.roll(self.x, -k), np.roll(self.y, -k), np.roll(self.kappa, -k)
        tm = TrackModel(x=x, y=y, s=self.s.copy(), kappa=kap, length=self.length, corners=self.corners)
        tm.line_shift_m = shift
        tm.line_shift_spread_m = float(np.subtract(*np.percentile(offs, [75, 25])))
        return tm

    # ---------------------------------------------------------------- queries
    def project(self, x, y) -> np.ndarray:
        """Distance along the track (m) of the nearest centreline point to each (x, y)."""
        _, idx = self._tree.query(np.column_stack([np.atleast_1d(x), np.atleast_1d(y)]))
        return self.s[idx]

    def offset(self, x, y) -> np.ndarray:
        """Distance (m) from the centreline: large values = pit lane or off track."""
        d, _ = self._tree.query(np.column_stack([np.atleast_1d(x), np.atleast_1d(y)]))
        return d

    def curvature_at(self, s) -> np.ndarray:
        return np.interp(np.mod(s, self.length), self.s, self.kappa, period=self.length)

    def xy_at(self, s):
        s = np.mod(s, self.length)
        return (np.interp(s, self.s, self.x, period=self.length),
                np.interp(s, self.s, self.y, period=self.length))

    def detect_corners(self, session, ref_row, min_drop_kph: float = 12, min_gap_m: float = 150) -> pd.DataFrame:
        """Corners = clear local speed minima on the reference lap (braking zones that matter).
        Numbered in lap order. They won't always match official turn numbers (a chicane is one
        corner here) - that's honest: it's where the car actually slows."""
        from .telemetry import lap_telemetry
        tel = lap_telemetry(session, self, int(ref_row.driver_number), int(ref_row.lap_number))
        if tel.empty:
            return pd.DataFrame(columns=["corner", "s", "min_speed_kph"])
        grid = np.arange(0, self.length, 2.0)
        v = np.interp(grid, tel.distance, tel.speed)
        peaks, _ = find_peaks(-v, prominence=min_drop_kph, distance=int(min_gap_m / 2))
        return pd.DataFrame({"corner": np.arange(1, len(peaks) + 1), "s": grid[peaks], "min_speed_kph": v[peaks]})


def _lap_points(session, row) -> pd.DataFrame | None:
    loc = session.loc.get(int(row.driver_number))
    if loc is None or loc.empty:
        return None
    m = (loc.date >= row.date_start) & (loc.date < row.date_end)
    pts = loc.loc[m, ["date", "x", "y"]]
    return pts if len(pts) > 20 else None
