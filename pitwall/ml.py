"""Machine learning on lap times: two models, honest evaluation, and a strategy simulator.

1. Physics-informed linear model (robust Huber regression), every coefficient means something:
     lap time = driver base pace + compound offset + compound deg (s/lap) x tyre age
                + fuel/track evolution (s/lap) x lap number + dirty-air penalty
2. Gradient-boosted trees (HistGradientBoosting) with monotonic constraints from physics:
     older tyres can't make a lap faster; later laps (less fuel) can't make it slower.

Evaluation: grouped cross-validation, leaving out WHOLE STINTS. A random split would put
neighbouring laps of the same stint in train and test and look far better than reality.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold

NUM = ["tyre_age", "lap_number", "track_temperature", "gap_ahead_s"]
CAT = ["compound", "name_acronym"]


def prepare(laps: pd.DataFrame) -> pd.DataFrame:
    """Model table from the clean laps. Missing gap = clean air (5 s); gaps capped at 5 s."""
    df = laps[laps.clean].copy()
    df["gap_ahead_s"] = pd.to_numeric(df.get("gap_ahead_s"), errors="coerce").fillna(5.0).clip(0, 5)
    if "track_temperature" not in df or df.track_temperature.isna().all():
        df["track_temperature"] = 30.0
    df["track_temperature"] = df.track_temperature.fillna(df.track_temperature.median())
    df["group"] = df.driver_number.astype(str) + "-" + df.stint.astype(int).astype(str)
    return df.dropna(subset=["lap_duration", "tyre_age", "stint"]).reset_index(drop=True)


class PhysicsModel:
    """Robust linear model fitted by iteratively re-weighted least squares (Huber weights):
    laps far from the fit (traffic, a mistake) get less weight, so they can't drag the
    coefficients. Every coefficient has a physical meaning (see explain())."""
    name = "Physics-informed linear"
    MIN_COMPOUND_LAPS = 15            # fewer laps than this: use the field-average deg slope

    def _design(self, df: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        for d in self.drivers_:
            X[f"drv_{d}"] = (df.name_acronym == d).astype(float)
        for c in self.compounds_[1:]:
            X[f"cmp_{c}"] = (df.compound == c).astype(float)
        X["deg"] = df.tyre_age.astype(float)                         # shared slope ...
        for c in self.compounds_[1:]:
            X[f"deg_{c}"] = (df.compound == c) * df.tyre_age         # ... + per-compound difference
        X["lap"] = df.lap_number.astype(float)
        X["dirty_air"] = np.clip(2.0 - df.gap_ahead_s, 0, None)      # seconds inside 2 s of the car ahead
        return X.astype(float)

    def __init__(self, lap_effect_prior: float | None = None, prior_strength: float = 5.0):
        """lap_effect_prior: expected lap-on-lap gain (s/lap, negative), e.g. from fuel physics.
        A weak prior on it keeps the model identifiable when the data can't separate fuel
        from tyre wear (e.g. everyone pitting on the same lap). It is deliberately weak: in
        tests, pit-lap variation of just a few laps lets the data override a wrong prior."""
        self.lap_effect_prior = lap_effect_prior
        self.prior_strength = prior_strength

    def fit(self, df: pd.DataFrame, delta: float = 0.5, iters: int = 50) -> "PhysicsModel":
        counts = df.compound.value_counts()
        self.drivers_ = sorted(df.name_acronym.unique())
        # rare compounds share the base compound's columns (not enough laps to estimate their own)
        self.compounds_ = [c for c in counts.index if counts[c] >= self.MIN_COMPOUND_LAPS] or [counts.index[0]]
        self.compounds_ = sorted(self.compounds_, key=lambda c: -counts[c])   # most-used first = reference
        cols = self._design(df.head(1)).columns
        X = self._design(df).to_numpy()
        y = df.lap_duration.to_numpy(float)
        ridge = 1e-6 * np.eye(X.shape[1])
        prior_rhs = np.zeros(X.shape[1])
        if self.lap_effect_prior is not None:
            j = list(cols).index("lap")
            ridge[j, j] += self.prior_strength
            prior_rhs[j] = self.prior_strength * self.lap_effect_prior
        # per-compound deg differences are shrunk gently toward the shared slope
        for j, c in enumerate(cols):
            if c.startswith("deg_"):
                ridge[j, j] += 50.0
        w = np.ones(len(y))
        for _ in range(iters):
            W = X * w[:, None]
            beta = np.linalg.solve(X.T @ W + ridge, W.T @ y + prior_rhs)
            r = y - X @ beta
            scale = 1.4826 * np.median(np.abs(r - np.median(r))) or 1.0
            u = np.abs(r) / (delta * scale / 0.5)       # Huber threshold ~ delta in robust-sigma units
            w_new = np.where(u <= 1, 1.0, 1.0 / u)
            if np.max(np.abs(w_new - w)) < 1e-6:
                break
            w = w_new
        self.coef_ = pd.Series(beta, index=cols)
        self.weights_ = w
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = self._design(df)
        pred = X.to_numpy() @ self.coef_.reindex(X.columns).fillna(0).to_numpy()
        # A driver unseen in training gets the average driver base pace
        unseen = ~df.name_acronym.isin(self.drivers_).to_numpy()
        if unseen.any():
            pred[unseen] += np.mean([self.coef_[f"drv_{d}"] for d in self.drivers_])
        return pred

    def explain(self) -> dict:
        c = self.coef_
        base_c = self.compounds_[0]
        deg = {base_c: c["deg"], **{k[4:]: c["deg"] + v for k, v in c.items() if k.startswith("deg_")}}
        return {
            "deg_s_per_lap": deg,
            "compound_offset_s": {base_c: 0.0, **{k[4:]: v for k, v in c.items() if k.startswith("cmp_")}},
            "lap_effect_s_per_lap": c.get("lap", np.nan),
            "dirty_air_s_per_s": c.get("dirty_air", np.nan),
            "driver_base_s": {k[4:]: v for k, v in c.items() if k.startswith("drv_")},
            "reference_compound": base_c,
        }


class BoostedModel:
    name = "Gradient-boosted trees"

    def _X(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[NUM + CAT].copy()
        for c in CAT:
            X[c] = pd.Categorical(X[c], categories=self.cats_[c])
        return X

    def fit(self, df: pd.DataFrame) -> "BoostedModel":
        self.cats_ = {c: sorted(df[c].unique()) for c in CAT}
        mono = [1 if f == "tyre_age" else (-1 if f == "lap_number" else 0) for f in NUM] + [0] * len(CAT)
        self.model_ = HistGradientBoostingRegressor(
            loss="absolute_error", learning_rate=0.05, max_iter=400, max_leaf_nodes=15,
            min_samples_leaf=10, l2_regularization=1.0, categorical_features="from_dtype",
            monotonic_cst=mono, random_state=0).fit(self._X(df), df.lap_duration)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(self._X(df))


@dataclass
class ModelReport:
    cv: pd.DataFrame                    # per model: MAE overall and per fold
    oof: pd.DataFrame                   # out-of-fold predictions for every lap
    importance: pd.DataFrame            # permutation importance (boosted model)
    physics: PhysicsModel
    boosted: BoostedModel
    data: pd.DataFrame = field(repr=False, default=None)


def evaluate(laps: pd.DataFrame, n_splits: int = 5, lap_effect_prior: float | None = None) -> ModelReport:
    df = prepare(laps)
    groups = df.group.to_numpy()
    k = min(n_splits, len(np.unique(groups)))
    oof = pd.DataFrame(index=df.index, columns=["baseline", "physics", "boosted"], dtype=float)
    imps = []
    for tr, te in GroupKFold(n_splits=k).split(df, groups=groups):
        a, b = df.iloc[tr], df.iloc[te]
        base = a.groupby("name_acronym").lap_duration.median()
        oof.loc[b.index, "baseline"] = b.name_acronym.map(base).fillna(a.lap_duration.median()).to_numpy()
        oof.loc[b.index, "physics"] = PhysicsModel(lap_effect_prior).fit(a).predict(b)
        bm = BoostedModel().fit(a)
        oof.loc[b.index, "boosted"] = bm.predict(b)
        pi = permutation_importance(bm.model_, bm._X(b), b.lap_duration, n_repeats=5, random_state=0,
                                    scoring="neg_mean_absolute_error")
        imps.append(pd.Series(pi.importances_mean, index=NUM + CAT))
    rows = []
    for m in oof.columns:
        rows.append({"model": {"baseline": "Driver median (baseline)", "physics": PhysicsModel.name,
                               "boosted": BoostedModel.name}[m],
                     "MAE_s": mean_absolute_error(df.lap_duration, oof[m]),
                     "median_abs_err_s": float(np.median(np.abs(df.lap_duration - oof[m])))})
    oof = pd.concat([df[["driver_number", "name_acronym", "lap_number", "compound", "tyre_age", "lap_duration"]], oof], axis=1)
    imp = pd.concat(imps, axis=1).mean(axis=1).sort_values(ascending=False).rename("MAE_increase_s").reset_index()
    imp.columns = ["feature", "MAE_increase_s"]
    return ModelReport(cv=pd.DataFrame(rows), oof=oof, importance=imp,
                       physics=PhysicsModel(lap_effect_prior).fit(df), boosted=BoostedModel().fit(df), data=df)


# ---------------------------------------------------------------------- strategy what-if
@dataclass
class Stint:
    compound: str
    laps: int
    start_age: int = 0          # 0 = new set


def simulate_race(model, driver: str, stints: list[Stint], laps_all: pd.DataFrame,
                  pit_loss_s: float) -> pd.DataFrame:
    """Predicted lap-by-lap race time for one driver on a given tyre plan.

    Green-flag laps come from the model; lap 1 and laps run under SC/VSC/red keep their
    real times (nobody's strategy changes those), so both plans see the same race.
    Every stop adds `pit_loss_s`. Assumes clean air (gap ahead 5 s).
    """
    me = laps_all[laps_all.name_acronym == driver].set_index("lap_number")
    total_laps = int(laps_all.lap_number.max())
    temps = laps_all.groupby("lap_number").track_temperature.median()
    rows, lap = [], 1
    for i, st in enumerate(stints):
        for k in range(st.laps):
            if lap > total_laps:
                break
            rows.append({"lap_number": lap, "compound": st.compound, "tyre_age": st.start_age + k + 1,
                         "stint": i + 1, "pit_in": (k == st.laps - 1 and i < len(stints) - 1)})
            lap += 1
    plan = pd.DataFrame(rows)
    plan["name_acronym"] = driver
    plan["track_temperature"] = plan.lap_number.map(temps).fillna(temps.median() if len(temps) else 30)
    plan["gap_ahead_s"] = 5.0
    pred = model.predict(plan)
    status = plan.lap_number.map(me.track_status) if "track_status" in me else pd.Series("GREEN", index=plan.index)
    real = plan.lap_number.map(me.lap_duration)
    keep_real = (plan.lap_number == 1) | status.isin(["SC", "VSC", "RED"])
    plan["lap_time_s"] = np.where(keep_real & real.notna(), real, pred)
    plan["pit_loss_s"] = np.where(plan.pit_in, pit_loss_s, 0.0)
    plan["cum_time_s"] = (plan.lap_time_s + plan.pit_loss_s).cumsum()
    return plan


def actual_plan(laps_all: pd.DataFrame, driver: str) -> list[Stint]:
    me = laps_all[laps_all.name_acronym == driver].sort_values("lap_number")
    out = []
    for stint, g in me.groupby("stint", sort=True):
        out.append(Stint(compound=g.compound.iloc[0], laps=len(g), start_age=int(max(g.tyre_age.iloc[0] - 1, 0))))
    return out
