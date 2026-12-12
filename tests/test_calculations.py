"""Every calculation tested against data where the right answer is known exactly.

Run:  python -m pytest -q
"""
import time

import numpy as np
import pandas as pd
import pytest

from pitwall.ml import PhysicsModel, Stint, actual_plan, simulate_race
from pitwall.openf1 import RateLimiter, build_query
from pitwall.pace import FuelModel, add_fuel_correction, degradation, mark_clean
from pitwall.session import RaceSession, neutralisation_timeline
from pitwall.telemetry import compare_laps, lap_telemetry, longitudinal_g
from pitwall.track import TrackModel

G = 9.80665
T0 = pd.Timestamp("2025-01-01 12:00:00", tz="UTC")


# ------------------------------------------------------------------ API helpers
def test_query_keeps_operators_unencoded():
    q = build_query({"session_key": 9590, "date>": "2024-09-01T14:15:00", "lap_number>=": 50})
    assert q == "session_key=9590&date>2024-09-01T14:15:00&lap_number>=50"


def test_rate_limiter_spaces_calls():
    rl = RateLimiter([(0.2, 2)])
    t = time.monotonic()
    for _ in range(5):
        rl.wait()
    assert time.monotonic() - t >= 0.38          # 5 calls at 2 per 0.2 s need >= 0.4 s


# ------------------------------------------------------------------ track geometry
def circle(r=100.0, n=400, phase=0.0):
    a = phase + np.linspace(0, 2 * np.pi, n, endpoint=False)
    return r * np.cos(a), r * np.sin(a)


def test_track_length_and_curvature_of_a_circle():
    x, y = circle(100.0)
    tm = TrackModel.from_points(x, y, smoothing=0.0)
    assert tm.length == pytest.approx(2 * np.pi * 100, rel=1e-3)
    assert np.median(np.abs(tm.kappa)) == pytest.approx(0.01, rel=1e-3)     # 1 / radius
    s = tm.project(np.array([0.0]), np.array([100.0]))                       # a quarter turn on
    assert s[0] == pytest.approx(2 * np.pi * 100 / 4, abs=1.5)


# ------------------------------------------------------------------ track status
def test_neutralisation_intervals():
    rc = pd.DataFrame({
        "date": T0 + pd.to_timedelta([0, 60, 100, 200, 300, 400], unit="s"),
        "category": ["SafetyCar", "SafetyCar", "Flag", "SafetyCar", "Flag", "Flag"],
        "flag": [None, None, "CLEAR", None, "RED", "CLEAR"],
        "scope": [None, None, "Track", None, "Track", "Track"],
        "message": ["VIRTUAL SAFETY CAR DEPLOYED", "VIRTUAL SAFETY CAR ENDING", "TRACK CLEAR",
                    "SAFETY CAR DEPLOYED", "RED FLAG", "TRACK CLEAR"],
    })
    out = neutralisation_timeline(rc)
    assert out.status.tolist() == ["VSC", "SC", "RED"]
    assert (out.end - out.start).dt.total_seconds().tolist() == [100, 100, 100]


# ------------------------------------------------------------------ fuel and degradation
def fake_laps(deg=0.08, fuel=FuelModel(100, 0.03, 40), base=90.0, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for drv, pit in ((1, 18), (2, 22)):
        for lap in range(1, 41):
            stint = 1 if lap <= pit else 2
            age = lap if stint == 1 else lap - pit
            t = base + (drv - 1) * 0.3 + deg * age + fuel.correction(lap) + rng.normal(0, noise)
            rows.append({"driver_number": drv, "name_acronym": f"D{drv}", "team_name": "T", "team_colour": "#fff",
                         "lap_number": lap, "lap_duration": t, "stint": stint, "compound": "HARD" if stint == 2 else "MEDIUM",
                         "tyre_age": age, "pit_in": lap == pit, "pit_out": lap == pit + 1, "track_status": "GREEN",
                         "gap_ahead_s": 5.0, "track_temperature": 40.0})
    return pd.DataFrame(rows)


def test_fuel_model():
    f = FuelModel(start_kg=100, s_per_kg=0.03, total_laps=50)
    assert f.fuel_kg(1) == pytest.approx(99.0)              # mid-lap 1: 0.5 lap burned
    assert f.per_lap_effect == pytest.approx(0.06)


def test_degradation_recovered_after_fuel_correction():
    fuel = FuelModel(100, 0.03, 40)
    L = add_fuel_correction(mark_clean(fake_laps(deg=0.08, fuel=fuel)), fuel)
    assert set(L[~L.clean].excluded_reason) == {"lap 1", "pit in", "pit out"}
    d = degradation(L)
    assert d.deg_s_per_lap.to_numpy() == pytest.approx(0.08, abs=0.01)


def synthetic_race(pit_laps, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for (d, base), pit in zip((("AAA", 80.0), ("BBB", 80.5), ("CCC", 81.0), ("DDD", 81.2)), pit_laps):
        lap = 1
        for comp, n, off, deg in (("MEDIUM", pit, 0.0, 0.10), ("HARD", 45 - pit, 0.4, 0.05)):
            for age in range(1, n + 1):
                t = base + off + deg * age - 0.06 * lap + rng.normal(0, 0.05)
                if rng.random() < 0.05:
                    t += 3.0                                   # traffic outliers
                rows.append(dict(name_acronym=d, compound=comp, tyre_age=age, lap_number=lap, gap_ahead_s=5.0, lap_duration=t))
                lap += 1
    return pd.DataFrame(rows)


def test_physics_model_learns_fuel_and_wear_when_pit_laps_vary():
    # Different pit laps make fuel and tyre wear separable: the data must beat a WRONG prior.
    ex = PhysicsModel(lap_effect_prior=-0.02).fit(synthetic_race([14, 19, 24, 29])).explain()
    assert ex["lap_effect_s_per_lap"] == pytest.approx(-0.06, abs=0.01)
    assert ex["deg_s_per_lap"]["MEDIUM"] == pytest.approx(0.10, abs=0.015)
    assert ex["deg_s_per_lap"]["HARD"] == pytest.approx(0.05, abs=0.015)


def test_physics_model_stays_sane_when_unidentifiable():
    # Everyone pits on lap 20: fuel and wear can't be separated, so the prior decides.
    ex = PhysicsModel(lap_effect_prior=-0.06).fit(synthetic_race([20, 20, 20, 20])).explain()
    assert ex["lap_effect_s_per_lap"] == pytest.approx(-0.06, abs=0.01)
    assert ex["deg_s_per_lap"]["MEDIUM"] == pytest.approx(0.10, abs=0.02)


def test_strategy_simulation_is_consistent():
    fuel = FuelModel(100, 0.03, 40)
    L = add_fuel_correction(mark_clean(fake_laps(fuel=fuel)), fuel)
    L["clean"] = True
    m = PhysicsModel(-fuel.per_lap_effect).fit(L[L.lap_number > 1])
    plan = actual_plan(L, "D1")
    a = simulate_race(m, "D1", plan, L, pit_loss_s=22.0)
    b = simulate_race(m, "D1", plan, L, pit_loss_s=22.0)
    assert a.cum_time_s.iloc[-1] == b.cum_time_s.iloc[-1]                     # same plan, same time
    n2 = plan[-1].laps
    one_more = simulate_race(m, "D1", plan[:-1] + [Stint(plan[-1].compound, 10), Stint(plan[-1].compound, n2 - 10)], L, 22.0)
    # An extra stop after 10 laps of the last stint: +22 s pit loss, minus the gain of tyres
    # 10 laps younger for the remaining (n2 - 10) laps at 0.08 s/lap of wear.
    expected = 22.0 - 0.08 * 10 * (n2 - 10)
    assert one_more.cum_time_s.iloc[-1] - a.cum_time_s.iloc[-1] == pytest.approx(expected, abs=1.0)


# ------------------------------------------------------------------ telemetry maths
def test_delta_time_ends_at_lap_time_difference():
    def tel(v):
        t = np.linspace(0, 1000 / v, 300)
        return pd.DataFrame({"t": t, "distance": v * t, "speed": np.full_like(t, v * 3.6)})
    d, ms = compare_laps(tel(50.0), tel(49.0), 1000.0)
    assert d.delta.iloc[-1] == pytest.approx(1000 / 49 - 1000 / 50, abs=1e-9)
    assert (ms.faster == "A").all()


def test_longitudinal_g_of_constant_acceleration():
    t = np.linspace(0, 5, 20)
    v = 10 + 2 * G * t                                         # 2 g
    assert np.median(longitudinal_g(t, v)) == pytest.approx(2.0, rel=1e-3)


def fake_session(stamp_error_s=0.2, r=100.0, v=30.0, laps=4, hz=3.7):
    """One car lapping a circle at constant speed; lap stamps deliberately late by stamp_error_s."""
    period = 2 * np.pi * r / v
    t = np.arange(0, laps * period + 5, 1 / hz)
    ang = v * t / r
    times = T0 + pd.to_timedelta(t, unit="s")
    loc = pd.DataFrame({"date": times, "x": r * np.cos(ang), "y": r * np.sin(ang), "z": 0.0})
    car = pd.DataFrame({"date": times, "speed": v * 3.6, "throttle": 60.0, "brake": 0, "n_gear": 5, "rpm": 9000, "drs": 0})
    lap_rows = [{"driver_number": 1, "lap_number": n + 1, "lap_duration": period, "is_pit_out_lap": False,
                 "date_start": T0 + pd.Timedelta(seconds=n * period + stamp_error_s)} for n in range(laps)]
    tables = {
        "laps": pd.DataFrame(lap_rows),
        "drivers": pd.DataFrame({"driver_number": [1], "name_acronym": ["TST"], "full_name": ["Test"], "team_name": ["T"], "team_colour": ["ffffff"]}),
        "stints": pd.DataFrame({"driver_number": [1], "stint_number": [1], "lap_start": [1], "lap_end": [laps], "compound": ["MEDIUM"], "tyre_age_at_start": [0]}),
        "pit": pd.DataFrame(), "race_control": pd.DataFrame(), "position": pd.DataFrame(),
        "intervals": pd.DataFrame(), "weather": pd.DataFrame(),
    }
    s = RaceSession(client=None, session_key=0, info={"session_type": "Race"}, tables=tables, car={1: car}, loc={1: loc})
    return s, period


def test_lap_alignment_recovers_late_lap_stamps_and_lateral_g():
    s, period = fake_session(stamp_error_s=0.2)
    x, y = circle(100.0, 2000)
    tm = TrackModel.from_points(x, y, smoothing=0.0)              # s = 0 at angle 0 = true line
    tel = lap_telemetry(s, tm, 1, 2)
    assert tel.attrs["aligned"]
    assert tel.attrs["line_offset_s"] == pytest.approx(-0.2, abs=0.02)    # found the 0.2 s stamp error
    assert tel.t.iloc[-1] == pytest.approx(period, abs=1e-9)             # lap time kept exactly
    assert tel.distance.iloc[-1] == pytest.approx(tm.length)
    assert tel.g_lat.abs().median() == pytest.approx(30.0 ** 2 / 100 / G, rel=0.01)   # v^2/r
    # distance at a known time: a quarter lap after the true crossing
    assert np.interp(period / 4, tel.t, tel.distance) == pytest.approx(tm.length / 4, abs=2.0)


def test_line_calibration_finds_a_shifted_origin():
    s, period = fake_session(stamp_error_s=0.0, laps=15)
    x, y = circle(100.0, 2000, phase=0.3)                       # line origin 30 m off the timing line
    tm = TrackModel.from_points(x, y, smoothing=0.0)
    cal = tm.calibrate_line(s, s.laps_table())
    assert getattr(cal, "line_shift_m", 0) == pytest.approx(-30.0, abs=1.5)
    sx, sy = cal.xy_at(np.array([0.0]))
    assert sx[0] == pytest.approx(100.0, abs=0.5) and sy[0] == pytest.approx(0.0, abs=1.5)
