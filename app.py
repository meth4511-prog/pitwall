"""Pit Wall Lab: run with   streamlit run app.py"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from pitwall import viz
from pitwall.ml import Stint, actual_plan, evaluate, simulate_race
from pitwall.openf1 import OpenF1
from pitwall.pace import FuelModel, add_fuel_correction, compound_summary, degradation, mark_clean, race_pace
from pitwall.replay import build_replay_data, replay_html
from pitwall.session import RaceSession, list_meetings, list_sessions
from pitwall.strategy import pit_stop_table, typical_pit_loss
from pitwall.style import corner_table, style_map
from pitwall.telemetry import compare_laps, corner_metrics, lap_summary, lap_telemetry
from pitwall.track import TrackModel

st.set_page_config(page_title="Pit Wall Lab", page_icon="🏁", layout="wide")
st.markdown("""<style>
div[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
.block-container { padding-top: 1.2rem; }
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- cached loaders
@st.cache_resource
def client() -> OpenF1:
    return OpenF1()


@st.cache_data(ttl=3600, show_spinner=False)
def meetings(year: int) -> pd.DataFrame:
    return list_meetings(client(), year)


@st.cache_data(ttl=600, show_spinner=False)
def sessions(meeting_key: int) -> pd.DataFrame:
    return list_sessions(client(), meeting_key)


@st.cache_resource(show_spinner=False, max_entries=4)
def load_session(session_key: int) -> RaceSession:
    bar = st.progress(0.0, text="Downloading session data (first time only, then cached)…")
    s = RaceSession.load(client(), session_key, telemetry=True,
                         progress=lambda f, m: bar.progress(f, text=f"Downloading: {m}"))
    bar.empty()
    return s


@st.cache_resource(show_spinner="Building the track model…", max_entries=4)
def load_track(session_key: int) -> TrackModel:
    return TrackModel.from_session(load_session(session_key))


@st.cache_data(show_spinner=False, max_entries=8)
def analysed_laps(session_key: int, start_kg: float, s_per_kg: float) -> pd.DataFrame:
    s = load_session(session_key)
    laps = s.laps_table()
    fuel = FuelModel(start_kg=start_kg, s_per_kg=s_per_kg, total_laps=int(laps.lap_number.max()))
    return add_fuel_correction(mark_clean(laps), fuel)


@st.cache_resource(show_spinner="Training and cross-validating the models…", max_entries=4)
def ml_report(session_key: int, start_kg: float, s_per_kg: float):
    L_ = analysed_laps(session_key, start_kg, s_per_kg)
    prior = -FuelModel(start_kg, s_per_kg, int(L_.lap_number.max())).per_lap_effect
    return evaluate(L_, lap_effect_prior=prior)


@st.cache_data(show_spinner="Measuring every corner for every driver…", max_entries=4)
def style_tables(session_key: int, start_kg: float, s_per_kg: float):
    s, tm = load_session(session_key), load_track(session_key)
    ct = corner_table(s, tm, analysed_laps(session_key, start_kg, s_per_kg))
    if ct.empty:
        return ct, None, None, None
    mp, z, info = style_map(ct)
    return ct, mp, z, info


@st.cache_data(show_spinner="Preparing the replay…", max_entries=4)
def replay_page(session_key: int) -> str:
    return replay_html(build_replay_data(load_session(session_key), load_track(session_key)), height=700)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🏁 Pit Wall Lab")
    st.caption("Unofficial fan analysis tool. Data: OpenF1 (free for 2023 onwards, after each session).")
    this_year = dt.date.today().year
    year = st.selectbox("Season", list(range(this_year, 2022, -1)), index=0 if dt.date.today().month >= 3 else 1)
    mt = meetings(year)
    if mt.empty:
        st.warning("No events found for this season yet.")
        st.stop()
    now = pd.Timestamp.now(tz="UTC")
    past = mt[pd.to_datetime(mt.date_start, utc=True) < now]
    options = past if not past.empty else mt
    labels = [f"{r.meeting_name} ({pd.Timestamp(r.date_start).date()})" for r in options.itertuples()]
    pick = st.selectbox("Event", range(len(options)), index=len(options) - 1, format_func=lambda i: labels[i])
    ss = sessions(int(options.iloc[pick].meeting_key))
    if ss.empty:
        st.stop()
    names = ss.session_name.tolist()
    default = names.index("Race") if "Race" in names else len(names) - 1
    sname = st.selectbox("Session", names, index=default)
    session_key = int(ss.loc[ss.session_name == sname, "session_key"].iloc[0])
    go = st.button("Load session", type="primary", width="stretch")
    if go:
        st.session_state["key"] = session_key

if "key" not in st.session_state and "session_key" in st.query_params:
    st.session_state["key"] = int(st.query_params["session_key"])      # shareable links: ?session_key=9590
key = st.session_state.get("key")
if key is not None:
    st.query_params["session_key"] = str(key)
if key is None:
    st.header("Pit Wall Lab")
    st.write("Pick a season, event and session on the left, then **Load session**. The first load downloads "
             "about 50 files from OpenF1 (1-2 minutes, rate-limited to stay within the free tier); after that it's instant.")
    st.info("Tip: start with a race. Every tab works for races; Replay and Telemetry also work for qualifying and practice.")
    st.stop()

S = load_session(key)
laps = S.laps_table()
if laps.empty:
    st.error("OpenF1 has no lap data for this session (yet).")
    st.stop()
TM = load_track(key)
with st.sidebar:
    st.success(f"Loaded: {S.title}")
    st.divider()
    st.subheader("Fuel assumption")
    st.caption("Fuel and tyre wear can't be separated from lap times alone, so fuel is corrected with physics. Edit if you know better.")
    if st.session_state.get("fuel_for") != key:                     # new session: season default
        st.session_state["fuel_kg"] = 70.0 if int(S.info.get("year", 2024)) >= 2026 else 100.0
        st.session_state["fuel_for"] = key
    st_kg = st.number_input("Start fuel (kg)", 10.0, 110.0, step=5.0, key="fuel_kg")
    s_kg = st.number_input("Lap time cost (s per kg)", 0.0, 0.1, 0.03, 0.005, format="%.3f")
L = analysed_laps(key, st_kg, s_kg)
fuel = FuelModel(st_kg, s_kg, int(laps.lap_number.max()))
di = S.driver_info()
res = S.results()

st.header(S.title)
tabs = st.tabs(["Overview", "Replay", "Telemetry", "Pace & tyres", "Strategy", "ML lab", "Live", "How it's calculated"])

# ---------------------------------------------------------------- Overview
with tabs[0]:
    if not res.empty:
        top = res.head(3)
        cols = st.columns(4)
        for c, r in zip(cols, top.itertuples()):
            c.metric(f"P{int(r.position)}", r.name_acronym, r.team_name, delta_color="off")
        cols[3].metric("Laps", int(laps.lap_number.max()), f"track {TM.length/1000:.3f} km (measured line)", delta_color="off")
        show = res[["position", "name_acronym", "full_name", "team_name", "number_of_laps", "gap_to_leader", "points", "dnf"]].copy()
        show.columns = ["Pos", "Code", "Driver", "Team", "Laps", "Gap", "Points", "DNF"]
        show["Gap"] = show["Gap"].map(lambda g: "" if g is None or (isinstance(g, float) and np.isnan(g)) else (f"+{g:.3f}" if isinstance(g, (int, float)) and g else str(g)))
        with st.expander("Classification (official)", expanded=False):
            st.dataframe(show, hide_index=True, width="stretch")
        if S.is_race:
            rt0 = S.race_time_table()
            fin = rt0.sort_values("lap_number").groupby("driver_number").tail(1).set_index("driver_number").gap_official_s
            cls = pd.to_numeric(res.set_index("driver_number").gap_to_leader, errors="coerce")
            diff = (cls - fin).dropna()
            pen = diff[diff.abs() >= 0.5]
            if len(pen):
                st.info("Classified gap differs from the on-track gap (time penalties applied after the line): " +
                        ", ".join(f"{di.loc[d, 'name_acronym']} {v:+.1f} s" for d, v in pen.items() if d in di.index) +
                        ". Charts use on-track timing.")
    if S.is_race:
        rt = S.race_time_table()
        c1, c2 = st.columns(2)
        c1.plotly_chart(viz.position_chart(rt), width="stretch")
        c2.plotly_chart(viz.gap_chart(rt), width="stretch")
        order = res.driver_number.tolist() if not res.empty else sorted(laps.driver_number.unique())
        st.plotly_chart(viz.strategy_chart(laps, order), width="stretch")
        neut = S.neutralisations()
        if not neut.empty:
            st.caption("Neutralisations: " + ", ".join(f"{r.status} {r.start:%H:%M:%S}-{r.end:%H:%M:%S} UTC" for r in neut.itertuples()))
    else:
        best = laps.dropna(subset=["lap_duration"]).sort_values("lap_duration").groupby("driver_number").head(1)
        best = best[["name_acronym", "team_name", "lap_number", "lap_duration", "compound"]].reset_index(drop=True)
        best.index += 1
        best["gap"] = best.lap_duration - best.lap_duration.min()
        st.subheader("Best laps")
        st.dataframe(best, width="stretch")

# ---------------------------------------------------------------- Replay
with tabs[1]:
    st.caption("Space = play/pause · click a driver for live telemetry · click 'Gap' to switch to intervals. "
               "Positions: OpenF1 location. Order and gaps: official timing feed.")
    html = replay_page(key)
    components.html(html, height=720, scrolling=False)
    st.download_button("Download this replay as a standalone HTML file", html, file_name=f"replay_{key}.html", mime="text/html")

# ---------------------------------------------------------------- Telemetry
with tabs[2]:
    green = L[(L.track_status == "GREEN") & L.lap_duration.notna() & ~L.pit_out & ~L.pit_in]
    fastest = green.sort_values("lap_duration").groupby("driver_number").head(1).sort_values("lap_duration")
    codes = fastest.name_acronym.tolist()
    if len(codes) < 2:
        st.info("Not enough laps to compare.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        a = c1.selectbox("Driver A", codes, index=0)
        b = c3.selectbox("Driver B", codes, index=1)
        laps_a = green[green.name_acronym == a].sort_values("lap_number")
        laps_b = green[green.name_acronym == b].sort_values("lap_number")
        fa = int(fastest.loc[fastest.name_acronym == a, "lap_number"].iloc[0])
        fb = int(fastest.loc[fastest.name_acronym == b, "lap_number"].iloc[0])
        la = c2.selectbox(f"{a} lap", laps_a.lap_number.tolist(), index=laps_a.lap_number.tolist().index(fa),
                          format_func=lambda n: f"Lap {n}  ({laps_a.set_index('lap_number').lap_duration[n]:.3f})")
        lb = c4.selectbox(f"{b} lap", laps_b.lap_number.tolist(), index=laps_b.lap_number.tolist().index(fb),
                          format_func=lambda n: f"Lap {n}  ({laps_b.set_index('lap_number').lap_duration[n]:.3f})")
        na, nb = int(laps_a.driver_number.iloc[0]), int(laps_b.driver_number.iloc[0])
        ta, tb = lap_telemetry(S, TM, na, la), lap_telemetry(S, TM, nb, lb)
        if ta.empty or tb.empty:
            st.warning("Telemetry missing for one of these laps.")
        else:
            col_a, col_b = S.colour(na), S.colour(nb)
            if col_a.lower() == col_b.lower():
                col_b = "#ffffff"                      # team-mates: keep them distinguishable
            delta, ms = compare_laps(ta, tb, TM.length)
            sa, sb = lap_summary(ta), lap_summary(tb)
            m = st.columns(6)
            m[0].metric(f"{a} lap", f"{sa['lap_time_s']:.3f}s")
            m[1].metric(f"{b} lap", f"{sb['lap_time_s']:.3f}s", f"{sb['lap_time_s'] - sa['lap_time_s']:+.3f}s", delta_color="inverse")
            m[2].metric("Top speed", f"{sa['top_speed_kph']:.0f} / {sb['top_speed_kph']:.0f}")
            m[3].metric("Full throttle %", f"{sa['full_throttle_pct']:.0f} / {sb['full_throttle_pct']:.0f}")
            m[4].metric("Max braking g", f"{sa['max_decel_g']:.1f} / {sb['max_decel_g']:.1f}")
            m[5].metric("Minisectors won", f"{(ms.faster == 'A').sum()} / {(ms.faster == 'B').sum()}")
            st.plotly_chart(viz.telemetry_compare(ta, tb, delta, (a, b), (col_a, col_b), TM.corners), width="stretch")
            c1, c2 = st.columns(2)
            c1.plotly_chart(viz.dominance_map(TM, ms, (a, b), (col_a, col_b)), width="stretch")
            if "x" in ta:
                c2.plotly_chart(viz.track_map(TM, color="speed", title=f"{a} speed around the lap", cbar_title="km/h", tel=ta), width="stretch")
            cm_a, cm_b = corner_metrics(ta, TM.corners, TM.length), corner_metrics(tb, TM.corners, TM.length)
            if not cm_a.empty and not cm_b.empty:
                cm = cm_a.merge(cm_b, on="corner", suffixes=(f" {a}", f" {b}"))
                cm["time diff (s)"] = cm[f"time_s {b}"] - cm[f"time_s {a}"]
                keep = ["corner"] + [f"{m_} {d}" for m_ in ("brake_point_m", "entry_kph", "min_kph", "exit_kph", "throttle_on_m") for d in (a, b)] + ["time diff (s)"]
                st.subheader("Corner by corner")
                st.caption("brake_point_m: metres before the slowest point where braking starts. throttle_on_m: metres after it where throttle reaches 90%. "
                           "Corners = clear speed minima on the reference lap (a chicane counts once).")
                st.dataframe(cm[keep].round(1), hide_index=True, width="stretch")
            c1, c2 = st.columns(2)
            c1.plotly_chart(viz.gg_diagram(ta, a, col_a), width="stretch")
            c2.plotly_chart(viz.gg_diagram(tb, b, col_b), width="stretch")

# ---------------------------------------------------------------- Pace & tyres
with tabs[3]:
    if not S.is_race:
        st.info("Race pace analysis needs a race (or sprint) session.")
    else:
        rp = race_pace(L)
        deg = degradation(L)
        st.caption(f"Clean laps: {int(L.clean.sum())} of {len(L)}. Excluded: " +
                   ", ".join(f"{k} {v}" for k, v in L[~L.clean].excluded_reason.value_counts().items()) +
                   f". Fuel correction: {fuel.start_kg:.0f} kg at {fuel.s_per_kg:.3f} s/kg = {fuel.per_lap_effect:.3f} s/lap.")
        c1, c2 = st.columns([3, 2])
        c1.plotly_chart(viz.pace_box(L, rp), width="stretch")
        show = rp[["rank", "name_acronym", "team_name", "median_fc", "gap_to_best", "iqr", "clean_laps"]].copy()
        show.columns = ["#", "Driver", "Team", "Median pace (s)", "Gap (s)", "Spread IQR (s)", "Clean laps"]
        c2.dataframe(show.round(3), hide_index=True, width="stretch", height=460)
        default = rp.driver_number.head(3).tolist()
        pickd = st.multiselect("Drivers", di.index.tolist(), default=default, format_func=lambda n: di.loc[n, "name_acronym"])
        st.plotly_chart(viz.lap_times_chart(L, pickd), width="stretch")
        c1, c2 = st.columns([3, 2])
        c1.plotly_chart(viz.deg_chart(L, deg, pickd), width="stretch")
        with c2:
            st.subheader("Degradation by compound")
            st.dataframe(compound_summary(deg).round(3), hide_index=True, width="stretch")
            st.caption("Median of the per-stint slopes. Includes track evolution (rubber going down), which makes "
                       "real tyre wear look slightly smaller. Negative values = the track improved faster than the tyres wore.")
            d2 = deg[["name_acronym", "stint", "compound", "laps", "deg_s_per_lap", "deg_lo", "deg_hi"]].copy()
            d2.columns = ["Driver", "Stint", "Tyre", "Laps", "Deg (s/lap)", "95% low", "95% high"]
            st.dataframe(d2.round(3), hide_index=True, width="stretch", height=300)

# ---------------------------------------------------------------- Strategy
with tabs[4]:
    if not S.is_race:
        st.info("Strategy analysis needs a race (or sprint) session.")
    else:
        stops = pit_stop_table(S, L)
        pl = typical_pit_loss(stops)
        c1, c2 = st.columns([2, 1])
        with c1:
            st.subheader("Pit stops")
            if stops.empty:
                st.write("No pit stops recorded.")
            else:
                stops["stop_s"] = pd.to_numeric(stops["stop_s"], errors="coerce")
                sh = stops[["lap", "name_acronym", "compound_before", "compound_after", "lane_s", "stop_s", "loss_s", "pos_before", "pos_after", "neutralised"]]
                sh.columns = ["Lap", "Driver", "From", "To", "Pit lane (s)", "Stationary (s)", "Race time lost (s)", "Pos before", "Pos after", "Under SC/VSC"]
                st.dataframe(sh.round(2), hide_index=True, width="stretch", height=380)
        with c2:
            st.metric("Typical green-flag pit loss", f"{pl:.1f} s")
            st.caption("Race time lost = (in-lap + out-lap) − 2 × the driver's normal lap around the stop. "
                       "Stops under SC/VSC cost much less, which is why teams pit then.")
        st.subheader("What if? Simulate a different tyre plan")
        rep = ml_report(key, st_kg, s_kg)
        codes = sorted(L.name_acronym.dropna().unique())
        drv = st.selectbox("Driver", codes, index=codes.index(res.name_acronym.iloc[0]) if not res.empty and res.name_acronym.iloc[0] in codes else 0)
        actual = actual_plan(L, drv)
        st.caption("Actual plan: " + " → ".join(f"{s_.compound} ×{s_.laps}" for s_ in actual))
        total = int(L.lap_number.max())
        comps = sorted(L[L.clean].compound.unique())
        n_st = st.radio("Number of stints in your plan", [1, 2, 3, 4], index=min(len(actual), 4) - 1, horizontal=True)
        cols = st.columns(n_st)
        plan, used = [], 0
        for i in range(n_st):
            with cols[i]:
                dflt = actual[i].compound if i < len(actual) and actual[i].compound in comps else comps[0]
                comp = st.selectbox(f"Stint {i+1} tyre", comps, index=comps.index(dflt), key=f"c{i}")
                if i < n_st - 1:
                    dl = actual[i].laps if i < len(actual) else max(1, (total - used) // (n_st - i))
                    nl = st.number_input(f"Stint {i+1} laps", 1, total - used - (n_st - i - 1), min(dl, total - used - (n_st - i - 1)), key=f"l{i}")
                else:
                    nl = total - used
                    st.write(f"Stint {i+1}: {nl} laps")
                plan.append(Stint(comp, int(nl), actual[0].start_age if i == 0 and actual else 0))
                used += int(nl)
        model_name = st.radio("Model", [rep.physics.name, rep.boosted.name], horizontal=True)
        model = rep.physics if model_name == rep.physics.name else rep.boosted
        base = simulate_race(model, drv, actual, L, pl)
        alt = simulate_race(model, drv, plan, L, pl)
        diff = alt.cum_time_s.iloc[-1] - base.cum_time_s.iloc[-1]
        other = rep.boosted if model is rep.physics else rep.physics
        diff_other = simulate_race(other, drv, plan, L, pl).cum_time_s.iloc[-1] - simulate_race(other, drv, actual, L, pl).cum_time_s.iloc[-1]
        c1, c2 = st.columns([1, 2])
        c1.metric("Your plan vs the real one", f"{diff:+.1f} s", "faster" if diff < 0 else "slower", delta_color="inverse" if diff > 0 else "normal")
        c1.caption(f"The other model says {diff_other:+.1f} s. When they disagree, the honest answer is 'too close to call'. "
                   f"Assumes clean air and a {pl:.1f} s pit loss; SC/VSC laps keep their real times.")
        c2.plotly_chart(viz.whatif_chart({"Real plan": base, "Your plan": alt}), width="stretch")

# ---------------------------------------------------------------- ML lab
with tabs[5]:
    if not S.is_race:
        st.info("The lap-time models need a race (or sprint) session.")
    else:
        rep = ml_report(key, st_kg, s_kg)
        st.subheader("Predicting lap times")
        st.caption("Tested on whole stints the model never saw (grouped cross-validation), so the error is honest.")
        c1, c2 = st.columns([1, 1])
        c1.dataframe(rep.cv.round(3), hide_index=True, width="stretch")
        c1.plotly_chart(viz.importance_chart(rep.importance), width="stretch")
        best_col = "physics" if rep.cv.MAE_s.iloc[1] <= rep.cv.MAE_s.iloc[2] else "boosted"
        c2.plotly_chart(viz.pred_vs_actual(rep.oof, best_col), width="stretch")
        ex = rep.physics.explain()
        st.subheader("What the physics-informed model learned")
        m = st.columns(4)
        m[0].metric("Lap-on-lap gain (fuel + track)", f"{ex['lap_effect_s_per_lap']:+.3f} s/lap",
                    f"fuel physics alone: {-fuel.per_lap_effect:+.3f}", delta_color="off")
        m[1].metric("Dirty air", f"{ex['dirty_air_s_per_s']:+.3f} s", "per second inside 2 s of the car ahead", delta_color="off")
        for i, (cmp_, v) in enumerate(list(ex["deg_s_per_lap"].items())[:2]):
            m[2 + i].metric(f"{cmp_} degradation", f"{v:+.3f} s/lap", f"offset {ex['compound_offset_s'].get(cmp_, 0):+.2f} s vs {ex['reference_compound']}", delta_color="off")
        resid = rep.oof.assign(res=rep.oof.lap_duration - rep.oof[best_col]).groupby("name_acronym").res.median().sort_values()
        st.subheader("Who beat the model?")
        st.caption("Median of (real − predicted) on unseen stints. Negative = faster than the model expected from their own other stints: a strong stint.")
        st.bar_chart(resid.rename("seconds vs model"))
        st.subheader("Driving-style map")
        ct, mp, z, info = style_tables(key, st_kg, s_kg)
        if mp is None:
            st.info("Not enough telemetry for the style map.")
        else:
            c1, c2 = st.columns([3, 2])
            c1.plotly_chart(viz.style_chart(mp, info), width="stretch")
            with c2:
                st.write(f"**{info['k']} style groups** (silhouette {info['silhouette']:.2f}: under 0.25 means the groups overlap a lot).")
                st.write("Axis 1 is driven most by: " + ", ".join(info["top_pc1"]))
                st.write("Axis 2 is driven most by: " + ", ".join(info["top_pc2"]))
                st.caption("Each driver's overall corner-speed level is removed first, so faster cars don't simply cluster together. "
                           "With ~20 drivers this is descriptive, not proof.")
            st.dataframe(z.set_index("name_acronym").drop(columns=["driver_number", "team_colour"]).round(2)
                         .style.background_gradient(cmap="RdBu_r", vmin=-2, vmax=2), width="stretch")

# ---------------------------------------------------------------- Live
with tabs[6]:
    from pitwall.live import OpenF1LiveSource, ReplaySource, leaderboard, live_insights
    st.write("**Replay as live** plays this session back with only the data known at each moment, so you can test "
             "live analysis any time. **OpenF1 live** follows a real session as it happens (needs a paid OpenF1 account, "
             "set `OPENF1_USERNAME` and `OPENF1_PASSWORD` before starting the app).")
    mode = st.radio("Source", ["Replay as live", "OpenF1 live"], horizontal=True)
    c1, c2, c3 = st.columns(3)
    if mode == "Replay as live":
        sp = c1.select_slider("Speed", [1, 5, 10, 20, 50, 100], value=20)
        lap0 = c2.number_input("Start at lap", 1, int(laps.lap_number.max()), 1)
        if c3.button("Start / restart"):
            st.session_state["live_src"] = ReplaySource(S, speed=sp, start_lap=int(lap0))
    else:
        if c3.button("Connect"):
            try:
                st.session_state["live_src"] = OpenF1LiveSource(OpenF1(cache_dir=None), "latest")
            except Exception as e:
                st.error(f"Could not connect: {e}")

    @st.fragment(run_every=2.0)
    def live_panel():
        src = st.session_state.get("live_src")
        if src is None:
            st.info("Press Start (replay) or Connect (live).")
            return
        try:
            snap, pos = src.snapshot()
        except PermissionError as e:
            st.error(str(e)); return
        now = src.now() if hasattr(src, "now") else pd.Timestamp.now(tz="UTC")
        lb = leaderboard(snap)
        ins = live_insights(snap, fuel)
        lap_now = int(lb.Lap.max()) if not lb.empty else 0
        st.markdown(f"**Session time** {now:%H:%M:%S} UTC · **Leader lap** {lap_now}")
        c1, c2 = st.columns([3, 2])
        c1.plotly_chart(viz.live_track(TM, pos), width="stretch", key="live_map")
        cols = ["Driver", "pace_s", "deg_s_per_lap", "closing_s_per_lap", "laps_to_1s"]
        show = lb.merge(ins[cols], on="Driver", how="left") if not ins.empty else lb.assign(**{c: np.nan for c in cols[1:]})
        show = show.drop(columns=["colour"]).rename(columns={"pace_s": "Pace (5-lap)", "deg_s_per_lap": "Deg s/lap",
                                                             "closing_s_per_lap": "Closing s/lap", "laps_to_1s": "Laps to <1s"})
        c2.dataframe(show.round(3), hide_index=True, width="stretch", height=520)
        rc = snap.t("race_control")
        if not rc.empty:
            st.caption("Race control: " + " · ".join(rc.sort_values("date").tail(3).message.astype(str)))

    live_panel()

# ---------------------------------------------------------------- Methods
with tabs[7]:
    st.markdown((Path(__file__).parent / "METHODS.md").read_text(encoding="utf-8"))
