"""Driving style: how each driver takes each corner, compared across the field.

For every driver: corner metrics (braking point, entry / minimum / exit speed, throttle
pick-up) from their 3 fastest clean laps, median per corner. Each metric is turned into a
z-score across drivers (0 = field average). PCA squeezes the many corner metrics into 2
axes for a map; k-means groups drivers whose styles look alike (k picked by silhouette).

With ~20 drivers this is DESCRIPTIVE: it shows patterns, it doesn't prove anything.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from .telemetry import corner_metrics, lap_telemetry

METRICS = ["brake_point_m", "entry_kph", "min_kph", "exit_kph", "throttle_on_m"]


def corner_table(session, track, laps: pd.DataFrame, n_best: int = 3) -> pd.DataFrame:
    rows = []
    clean = laps[laps.clean]
    enough = clean.groupby("driver_number").size()
    clean = clean[clean.driver_number.isin(enough[enough >= 10].index)]     # skip early retirements
    for drv, g in clean.groupby("driver_number"):
        for _, lap in g.nsmallest(n_best, "lap_duration").iterrows():
            tel = lap_telemetry(session, track, int(drv), int(lap.lap_number))
            cm = corner_metrics(tel, track.corners, track.length)
            if cm.empty:
                continue
            cm["driver_number"] = drv
            cm["name_acronym"] = lap.name_acronym
            cm["team_colour"] = lap.team_colour
            rows.append(cm)
    if not rows:
        return pd.DataFrame()
    allc = pd.concat(rows)
    return allc.groupby(["driver_number", "name_acronym", "team_colour", "corner"])[METRICS + ["time_s"]].median().reset_index()


def style_map(ct: pd.DataFrame, k_range=(2, 3, 4), remove_car_pace: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (driver map with PC1/PC2/cluster, z-score matrix, info)."""
    wide = ct.pivot_table(index=["driver_number", "name_acronym", "team_colour"], columns="corner", values=METRICS)
    wide.columns = [f"C{c}_{m}" for m, c in wide.columns]
    wide = wide.dropna(axis=1, thresh=int(0.8 * len(wide)))
    wide = wide.fillna(wide.median())
    if remove_car_pace:
        # Faster cars carry more speed everywhere; that's the car, not the driver's style.
        # Subtract each driver's own average for each speed metric across corners, so what's
        # left is WHERE they are relatively quick or slow.
        for m in ("entry_kph", "min_kph", "exit_kph"):
            cols = [c for c in wide.columns if c.endswith(m)]
            if cols:
                wide[cols] = wide[cols].sub(wide[cols].mean(axis=1), axis=0)
    z = (wide - wide.mean()) / wide.std(ddof=0).replace(0, 1)
    pca = PCA(n_components=2, random_state=0).fit(z)
    pcs = pca.transform(z)
    best_k, best_s, labels = 1, -1.0, np.zeros(len(z), int)
    for k in k_range:
        if k >= len(z):
            continue
        lab = KMeans(n_clusters=k, n_init=20, random_state=0).fit_predict(z)
        s = silhouette_score(z, lab)
        if s > best_s:
            best_k, best_s, labels = k, s, lab
    out = z.index.to_frame(index=False)
    out["PC1"], out["PC2"], out["style_group"] = pcs[:, 0], pcs[:, 1], labels + 1
    loadings = pd.DataFrame(pca.components_.T, index=z.columns, columns=["PC1", "PC2"])
    info = {"explained": pca.explained_variance_ratio_, "k": best_k, "silhouette": best_s,
            "top_pc1": loadings.PC1.abs().nlargest(4).index.tolist(),
            "top_pc2": loadings.PC2.abs().nlargest(4).index.tolist()}
    return out, z.reset_index(), info
