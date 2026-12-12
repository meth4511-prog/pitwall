"""Plotly figures for the dashboard (dark theme)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .session import COMPOUND_COLOURS

TEMPLATE = "plotly_dark"
BG = "#0e1117"


def _layout(fig, title=None, height=450, **kw):
    fig.update_layout(template=TEMPLATE, paper_bgcolor=BG, plot_bgcolor=BG, height=height,
                      margin=dict(l=50, r=20, t=50 if title else 20, b=40), title=title,
                      legend=dict(orientation="h", y=-0.15), **kw)
    return fig


def _shade_neutral(fig, laps, row=None, col=None):
    """Grey bands over laps run under SC / VSC / red flag."""
    if laps.empty or "track_status" not in laps:
        return
    neut = laps[laps.track_status.isin(["SC", "VSC", "RED"])].groupby("lap_number").track_status.first()
    for lap, st in neut.items():
        kw = dict(row=row, col=col) if row else {}
        fig.add_vrect(x0=lap - 0.5, x1=lap + 0.5, fillcolor="#ffd12e" if st != "RED" else "#e10600",
                      opacity=0.12, line_width=0, **kw)


def position_chart(rt: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for drv, g in rt.groupby("driver_number"):
        g = g.sort_values("lap_number")
        fig.add_trace(go.Scatter(x=g.lap_number, y=g.position, mode="lines", name=g.name_acronym.iloc[0],
                                 line=dict(color=g.team_colour.iloc[0], width=2),
                                 hovertemplate="%{fullData.name} lap %{x}: P%{y}<extra></extra>"))
        last = g.dropna(subset=["position"]).tail(1)
        if not last.empty:
            fig.add_annotation(x=last.lap_number.iloc[0], y=last.position.iloc[0], text=g.name_acronym.iloc[0],
                               showarrow=False, xanchor="left", xshift=6, font=dict(size=10, color=g.team_colour.iloc[0]))
    _shade_neutral(fig, rt)
    fig.update_yaxes(autorange="reversed", dtick=1, title="Position")
    fig.update_xaxes(title="Lap")
    return _layout(fig, "Position by lap (official, at each lap end)", height=520, showlegend=False)


def gap_chart(rt: pd.DataFrame, top: int = 10) -> go.Figure:
    final = rt.sort_values("lap_number").groupby("driver_number").tail(1).sort_values(["lap_number", "gap_s"], ascending=[False, True])
    keep = final.driver_number.head(top).tolist()
    fig = go.Figure()
    for drv in keep:
        g = rt[rt.driver_number == drv].sort_values("lap_number")
        fig.add_trace(go.Scatter(x=g.lap_number, y=g.gap_s, mode="lines", name=g.name_acronym.iloc[0],
                                 line=dict(color=g.team_colour.iloc[0], width=2),
                                 hovertemplate="%{fullData.name} lap %{x}: +%{y:.3f}s<extra></extra>"))
    _shade_neutral(fig, rt)
    fig.update_yaxes(autorange="reversed", title="Gap to leader (s)")
    fig.update_xaxes(title="Lap")
    return _layout(fig, f"Gap to the leader, top {top}", height=480)


def strategy_chart(laps: pd.DataFrame, order: list[int]) -> go.Figure:
    st = laps.dropna(subset=["stint"]).groupby(["driver_number", "stint"]).agg(
        name=("name_acronym", "first"), compound=("compound", "first"),
        first=("lap_number", "min"), last=("lap_number", "max"), age0=("tyre_age", "min")).reset_index()
    names = {d: laps.loc[laps.driver_number == d, "name_acronym"].iloc[0] for d in order if (laps.driver_number == d).any()}
    fig = go.Figure()
    seen = set()
    for r in st.itertuples():
        if r.driver_number not in names:
            continue
        fig.add_trace(go.Bar(y=[names[r.driver_number]], x=[r.last - r.first + 1], base=[r.first - 1], orientation="h",
                             marker=dict(color=COMPOUND_COLOURS.get(r.compound, "#888"), line=dict(color=BG, width=2)),
                             name=r.compound, showlegend=r.compound not in seen,
                             hovertemplate=f"{r.name}: {r.compound} laps {r.first}-{r.last} (age at start {int(r.age0)})<extra></extra>"))
        seen.add(r.compound)
    fig.update_yaxes(categoryorder="array", categoryarray=list(names.values())[::-1])
    fig.update_xaxes(title="Lap")
    return _layout(fig, "Tyre strategy", height=max(380, 24 * len(names) + 80), barmode="overlay")


def lap_times_chart(L: pd.DataFrame, drivers: list[int], fuel_corrected: bool = True) -> go.Figure:
    y = "lap_fc" if fuel_corrected else "lap_duration"
    fig = go.Figure()
    for d in drivers:
        g = L[L.driver_number == d].sort_values("lap_number")
        c = g[g.clean]; x = g[~g.clean]
        name = g.name_acronym.iloc[0]
        fig.add_trace(go.Scatter(x=c.lap_number, y=c[y], mode="lines+markers", name=name,
                                 line=dict(color=g.team_colour.iloc[0], width=1.5), marker=dict(size=5),
                                 customdata=np.stack([c.compound, c.tyre_age], axis=1),
                                 hovertemplate=name + " lap %{x}: %{y:.3f}s (%{customdata[0]}, age %{customdata[1]})<extra></extra>"))
        fig.add_trace(go.Scatter(x=x.lap_number, y=x[y], mode="markers", name=f"{name} excluded", showlegend=False,
                                 marker=dict(color=g.team_colour.iloc[0], symbol="x", size=6, opacity=0.4),
                                 customdata=x.excluded_reason, hovertemplate=name + " lap %{x}: excluded (%{customdata})<extra></extra>"))
    _shade_neutral(fig, L)
    clean = L[L.clean & L.driver_number.isin(drivers)][y]
    if len(clean):
        fig.update_yaxes(range=[clean.quantile(0.01) - 0.5, clean.quantile(0.99) + 1.0])
    fig.update_yaxes(title="Fuel-corrected lap time (s)" if fuel_corrected else "Lap time (s)")
    fig.update_xaxes(title="Lap")
    return _layout(fig, "Lap times (x = excluded from pace analysis)", height=460)


def pace_box(L: pd.DataFrame, rp: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for r in rp.itertuples():
        g = L[(L.driver_number == r.driver_number) & L.clean]
        fig.add_trace(go.Box(y=g.lap_fc, name=r.name_acronym, marker_color=r.team_colour, boxpoints="outliers",
                             line=dict(width=1.5)))
    fig.update_yaxes(title="Fuel-corrected clean lap time (s)")
    return _layout(fig, "Race pace distribution (sorted by median)", height=460, showlegend=False)


def deg_chart(L: pd.DataFrame, deg: pd.DataFrame, drivers: list[int]) -> go.Figure:
    fig = go.Figure()
    for d in drivers:
        for r in deg[deg.driver_number == d].itertuples():
            g = L[(L.driver_number == d) & (L.stint == r.stint) & L.clean]
            col = COMPOUND_COLOURS.get(r.compound, "#888")
            fig.add_trace(go.Scatter(x=g.tyre_age, y=g.lap_fc, mode="markers", name=f"{r.name_acronym} stint {r.stint} ({r.compound})",
                                     marker=dict(color=r.team_colour, size=7, line=dict(color=col, width=2))))
            xs = np.array([g.tyre_age.min(), g.tyre_age.max()])
            fig.add_trace(go.Scatter(x=xs, y=r.pace_at_age1 + r.deg_s_per_lap * (xs - 1), mode="lines", showlegend=False,
                                     line=dict(color=r.team_colour, dash="dash"),
                                     hovertemplate=f"{r.name_acronym} stint {r.stint}: {r.deg_s_per_lap:+.3f} s/lap<extra></extra>"))
    fig.update_xaxes(title="Tyre age (laps)"); fig.update_yaxes(title="Fuel-corrected lap time (s)")
    return _layout(fig, "Tyre degradation (robust Theil-Sen fit per stint)", height=460)


def telemetry_compare(ta, tb, delta, names, colours, corners=None) -> go.Figure:
    fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.34, 0.16, 0.1, 0.14, 0.26],
                        subplot_titles=("Speed (km/h)", "Throttle (%)", "Brake", "Gear", f"Delta: {names[1]} vs {names[0]} (s, + = {names[1]} behind)"))
    for tel, n, c in ((ta, names[0], colours[0]), (tb, names[1], colours[1])):
        for row, col in ((1, "speed"), (2, "throttle"), (3, "brake"), (4, "gear")):
            if col in tel:
                fig.add_trace(go.Scatter(x=tel.distance, y=tel[col], mode="lines", name=n, legendgroup=n,
                                         showlegend=row == 1, line=dict(color=c, width=1.6, shape="hv" if col in ("brake", "gear") else "linear")),
                              row=row, col=1)
    fig.add_trace(go.Scatter(x=delta.distance, y=delta.delta, mode="lines", line=dict(color="#e6e9ef", width=1.8),
                             fill="tozeroy", fillcolor="rgba(230,233,239,0.08)", name="delta", showlegend=False), row=5, col=1)
    if corners is not None:
        for c in corners.itertuples():
            fig.add_vline(x=c.s, line=dict(color="#39414f", width=1, dash="dot"))
            fig.add_annotation(x=c.s, y=1.0, yref="paper", text=f"C{c.corner}", showarrow=False, font=dict(size=10, color="#8a93a6"))
    fig.update_xaxes(title="Distance (m)", row=5, col=1)
    return _layout(fig, None, height=820)


def track_map(track, color=None, colorscale="Turbo", title=None, cbar_title="", tel=None) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=track.x, y=track.y, mode="lines", line=dict(color="#2b3342", width=14), hoverinfo="skip", showlegend=False))
    if tel is not None and color is not None:
        fig.add_trace(go.Scatter(x=tel.x, y=tel.y, mode="markers", marker=dict(color=tel[color], colorscale=colorscale, size=7,
                                 colorbar=dict(title=cbar_title)), customdata=np.stack([tel.distance, tel[color]], axis=1),
                                 hovertemplate="%{customdata[0]:.0f} m: %{customdata[1]:.1f}<extra></extra>", showlegend=False))
    for c in track.corners.itertuples():
        cx, cy = track.xy_at(np.array([c.s]))
        fig.add_annotation(x=cx[0], y=cy[0], text=f"C{c.corner}", showarrow=False, font=dict(color="#8a93a6", size=11), xshift=14, yshift=10)
    sx, sy = track.xy_at(np.array([0.0]))
    fig.add_trace(go.Scatter(x=sx, y=sy, mode="markers", marker=dict(symbol="square", color="white", size=10),
                             name="Start/finish", hoverinfo="name", showlegend=False))
    fig.update_yaxes(scaleanchor="x", scaleratio=1, visible=False); fig.update_xaxes(visible=False)
    return _layout(fig, title, height=520)


def dominance_map(track, ms: pd.DataFrame, names, colours) -> go.Figure:
    fig = go.Figure()
    for r in ms.itertuples():
        ss = np.linspace(r.s_start, r.s_end, 40)
        x, y = track.xy_at(ss)
        who = 0 if r.faster == "A" else 1
        diff = abs(r.time_a - r.time_b)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=colours[who], width=9), showlegend=False,
                                 hovertemplate=f"Minisector {r.minisector}: {names[who]} faster by {diff:.3f}s<extra></extra>"))
    for i in (0, 1):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=colours[i], width=6), name=names[i]))
    sx, sy = track.xy_at(np.array([0.0]))
    fig.add_trace(go.Scatter(x=sx, y=sy, mode="markers", marker=dict(symbol="square", color="white", size=10), showlegend=False, hoverinfo="skip"))
    fig.update_yaxes(scaleanchor="x", scaleratio=1, visible=False); fig.update_xaxes(visible=False)
    return _layout(fig, "Who was faster where (25 minisectors)", height=520)


def gg_diagram(tel, name, colour) -> go.Figure:
    fig = go.Figure(go.Scatter(x=tel.g_lat, y=tel.g_long, mode="markers",
                               marker=dict(color=tel.speed, colorscale="Turbo", size=6, colorbar=dict(title="km/h")),
                               hovertemplate="lat %{x:.2f} g, long %{y:.2f} g<extra></extra>"))
    fig.update_xaxes(title="Lateral g (estimate, about ±20%)", zeroline=True, zerolinecolor="#39414f")
    fig.update_yaxes(title="Longitudinal g (+ accel, - braking)", zeroline=True, zerolinecolor="#39414f", scaleanchor="x", scaleratio=1)
    return _layout(fig, f"g-g diagram: {name}", height=480)


def pred_vs_actual(oof: pd.DataFrame, model_col: str) -> go.Figure:
    lo, hi = oof.lap_duration.quantile(0.005), oof.lap_duration.quantile(0.995)
    fig = go.Figure(go.Scattergl(x=oof.lap_duration, y=oof[model_col], mode="markers", marker=dict(size=4, opacity=0.5, color="#00d1b2"),
                                 customdata=np.stack([oof.name_acronym, oof.lap_number], axis=1),
                                 hovertemplate="%{customdata[0]} lap %{customdata[1]}: real %{x:.3f}, predicted %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="#8a93a6", dash="dash"), showlegend=False))
    fig.update_xaxes(title="Real lap time (s)", range=[lo, hi]); fig.update_yaxes(title="Predicted (never saw this stint)", range=[lo, hi])
    return _layout(fig, "Predicted vs real (out-of-fold)", height=440, showlegend=False)


def importance_chart(imp: pd.DataFrame) -> go.Figure:
    labels = {"lap_number": "Lap number (fuel + track)", "name_acronym": "Driver", "tyre_age": "Tyre age",
              "track_temperature": "Track temperature", "compound": "Compound", "gap_ahead_s": "Gap to car ahead"}
    d = imp.sort_values("MAE_increase_s")
    fig = go.Figure(go.Bar(x=d.MAE_increase_s, y=d.feature.map(labels).fillna(d.feature), orientation="h", marker_color="#00d1b2"))
    fig.update_xaxes(title="Error increase when shuffled (s): bigger = more important")
    return _layout(fig, "What the boosted model relies on (permutation importance)", height=360)


def whatif_chart(plans: dict[str, pd.DataFrame]) -> go.Figure:
    names = list(plans)
    base = plans[names[0]].set_index("lap_number").cum_time_s
    fig = go.Figure()
    for n in names[1:]:
        p = plans[n].set_index("lap_number").cum_time_s
        d = (p - base).dropna()
        fig.add_trace(go.Scatter(x=d.index, y=d.values, mode="lines", name=n))
    fig.add_hline(y=0, line=dict(color="#8a93a6", dash="dash"))
    fig.update_yaxes(title=f"Time vs '{names[0]}' (s, + = slower)"); fig.update_xaxes(title="Lap")
    return _layout(fig, "Strategy what-if: cumulative difference", height=420)


def style_chart(mp: pd.DataFrame, info: dict) -> go.Figure:
    fig = go.Figure()
    symbols = ["circle", "diamond", "square", "triangle-up"]
    for r in mp.itertuples():
        fig.add_trace(go.Scatter(x=[r.PC1], y=[r.PC2], mode="markers+text", text=[r.name_acronym], textposition="top center",
                                 marker=dict(color=r.team_colour, size=14, symbol=symbols[(r.style_group - 1) % 4], line=dict(color="white", width=1)),
                                 showlegend=False, hovertemplate=f"{r.name_acronym}: style group {r.style_group}<extra></extra>"))
    ev = info["explained"]
    fig.update_xaxes(title=f"Style axis 1 ({ev[0]*100:.0f}% of variation)", zeroline=True, zerolinecolor="#39414f")
    fig.update_yaxes(title=f"Style axis 2 ({ev[1]*100:.0f}%)", zeroline=True, zerolinecolor="#39414f")
    return _layout(fig, "Driving-style map (marker shape = style group)", height=500)


def live_track(track, positions: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=track.x, y=track.y, mode="lines", line=dict(color="#2b3342", width=12), hoverinfo="skip", showlegend=False))
    if not positions.empty:
        fig.add_trace(go.Scatter(x=positions.x, y=positions.y, mode="markers+text", text=positions.name_acronym,
                                 textposition="middle right", textfont=dict(size=10, color="#e6e9ef"),
                                 marker=dict(color=positions.team_colour, size=12, line=dict(color="#0b0e14", width=1.5)),
                                 hoverinfo="text", showlegend=False))
    fig.update_yaxes(scaleanchor="x", scaleratio=1, visible=False); fig.update_xaxes(visible=False)
    return _layout(fig, None, height=520)
