"""Strictly causal calendar-day uptime dataset, Stage-1 hurdle model & booked oil decomposition."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from volve.config import PipelineConfig
from volve.features import _causal_cyclic_arrays

SM3_TO_BBL = 6.28981077

UPTIME_FEATURE_COLS: List[str] = [
    "uptime_mean_7d",
    "uptime_mean_14d",
    "uptime_mean_30d",
    "uptime_mean_60d",
    "uptime_mean_90d",
    "active_frac_7d",
    "active_frac_30d",
    "active_frac_60d",
    "active_frac_90d",
    "uptime_trend_30_90",
    "is_active_at_end",
    "on_hrs_at_end",
    "days_since_restart",
    "prev_shutin_len",
    "cur_shutin_streak",
    "n_shutins_90d",
    "whp_last",
    "wht_last",
    "choke_last",
    "pdg_last",
    "pdg_miss",
    "anchor_oil_ff",
    "anchor_wc_ff",
    "age_days",
    "cum_oil_mm3",
    "field_wi_30d",
    "well_id",
]

UPTIME_MODES: Tuple[str, ...] = (
    "naive_trailing_30d",
    "naive_trailing_60d",
    "hurdle_cls_cond",
    "direct_hgb_reg",
)


@dataclass
class CalendarUptimeDataset:
    """Strictly causal all-calendar-day uptime dataset across modeled producers."""

    X: pd.DataFrame
    meta: pd.DataFrame
    feature_cols: List[str]
    horizon_days: int
    well_names: List[str]


def _causal_shutin_streak(is_act_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return strictly causal (cur_shutin_streak, shutin_start_flag)."""
    n = len(is_act_arr)
    streak = np.zeros(n, dtype=np.float64)
    starts = np.zeros(n, dtype=np.float64)
    cur_off = 0
    for k in range(n):
        if is_act_arr[k] == 1.0:
            cur_off = 0
        else:
            if k > 0 and is_act_arr[k - 1] == 1.0:
                starts[k] = 1.0
            cur_off += 1
        streak[k] = float(cur_off)
    return streak, starts


def build_calendar_uptime_dataset(
    prod_all: pd.DataFrame,
    field_wi_df: pd.DataFrame,
    horizon_days: int = 30,
    seq_len: int = 30,
    min_on_stream_hrs: float = 6.0,
    min_well_samples: int = 100,
    excluded_producers: Tuple[str, ...] = ("15/9-F-5",),
) -> CalendarUptimeDataset:
    """Build strictly causal calendar-day uptime dataset covering ALL days (including shut-ins).

    Enforces:
      - `win_end_date == target_date - horizon_days` (zero peek past `t - H`).
      - `excluded_producers` (e.g. `15/9-F-5`) are never modeled as producers.
      - Targets: `uptime_frac = clip(ON_STREAM_HRS / 24.0, 0.0, 1.0)` and `is_active_target`.
    """
    feat_rows: List[List[float]] = []
    meta_rows: List[Dict[str, object]] = []

    prod_filtered = prod_all[~prod_all["NPD_WELL_BORE_NAME"].isin(excluded_producers)]

    for name, grp in prod_filtered.groupby("NPD_WELL_BORE_NAME", sort=True):
        active_dates = grp.loc[grp["BORE_OIL_VOL"] > 0, "DATEPRD"]
        if len(active_dates) < min_well_samples:
            continue

        first_oil = active_dates.min()
        idx = pd.date_range(first_oil, grp["DATEPRD"].max(), freq="D")
        g = grp.drop_duplicates("DATEPRD").set_index("DATEPRD").reindex(idx)

        on_hrs = g["ON_STREAM_HRS"].fillna(0.0).clip(0.0, 24.0)
        booked_oil = g["BORE_OIL_VOL"].fillna(0.0).clip(lower=0.0)
        uptime_frac = (on_hrs / 24.0).clip(0.0, 1.0)
        is_active = ((on_hrs >= min_on_stream_hrs) & (booked_oil > 0)).astype(float)

        oil_raw = pd.Series(
            np.where(is_active == 1.0, (booked_oil / np.maximum(on_hrs, 1e-6)) * 24.0, np.nan),
            index=idx,
        )
        wat_pos = g["BORE_WAT_VOL"].fillna(0.0).clip(lower=0.0)
        wat_valid = g["BORE_WAT_VOL"].notna()
        wat_raw = pd.Series(
            np.where((is_active == 1.0) & wat_valid, (wat_pos / np.maximum(on_hrs, 1e-6)) * 24.0, np.nan),
            index=idx,
        )
        wc_raw = wat_raw / (oil_raw + wat_raw)

        oil_7d_ff = oil_raw.dropna().rolling(7, min_periods=1).median().reindex(idx).ffill()
        wc_7d_ff = wc_raw.dropna().rolling(7, min_periods=1).median().reindex(idx).ffill()

        pdg_ff = g["AVG_DOWNHOLE_PRESSURE"].where(g["AVG_DOWNHOLE_PRESSURE"] > 0).ffill(limit=30)
        pdg_miss = pdg_ff.isna().astype(float)
        whp_ff = g["AVG_WHP_P"].ffill(limit=30)
        wht_ff = g["AVG_WHT_P"].ffill(limit=30)
        chk_ff = g["AVG_CHOKE_SIZE_P"].ffill(limit=30)

        u_7 = uptime_frac.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float64)
        u_14 = uptime_frac.rolling(14, min_periods=1).mean().to_numpy(dtype=np.float64)
        u_30 = uptime_frac.rolling(30, min_periods=1).mean().to_numpy(dtype=np.float64)
        u_60 = uptime_frac.rolling(60, min_periods=1).mean().to_numpy(dtype=np.float64)
        u_90 = uptime_frac.rolling(90, min_periods=1).mean().to_numpy(dtype=np.float64)

        a_7 = is_active.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float64)
        a_30 = is_active.rolling(30, min_periods=1).mean().to_numpy(dtype=np.float64)
        a_60 = is_active.rolling(60, min_periods=1).mean().to_numpy(dtype=np.float64)
        a_90 = is_active.rolling(90, min_periods=1).mean().to_numpy(dtype=np.float64)

        is_act_arr = is_active.to_numpy(dtype=np.float64)
        on_hrs_arr = on_hrs.to_numpy(dtype=np.float64)
        booked_arr = booked_oil.to_numpy(dtype=np.float64)
        uptime_arr = uptime_frac.to_numpy(dtype=np.float64)
        dsr, psl = _causal_cyclic_arrays(is_act_arr)
        cur_streak, shutin_starts = _causal_shutin_streak(is_act_arr)
        n_shutins_90d = pd.Series(shutin_starts, index=idx).rolling(90, min_periods=1).sum().to_numpy(dtype=np.float64)

        whp_arr = whp_ff.to_numpy(dtype=np.float64)
        wht_arr = wht_ff.to_numpy(dtype=np.float64)
        chk_arr = chk_ff.to_numpy(dtype=np.float64)
        pdg_arr = pdg_ff.to_numpy(dtype=np.float64)
        pdg_miss_arr = pdg_miss.to_numpy(dtype=np.float64)
        oil_7d_arr = oil_7d_ff.to_numpy(dtype=np.float64)
        wc_7d_arr = wc_7d_ff.to_numpy(dtype=np.float64)

        age_days = (idx - first_oil).days.astype(np.float64).to_numpy()
        cum_oil_mm3 = (booked_oil.cumsum() / 1e6).to_numpy(dtype=np.float64)
        wi_30_arr = field_wi_df.reindex(idx)["field_wi_30d"].fillna(0.0).to_numpy(dtype=np.float64)

        w_feats: List[List[float]] = []
        w_meta: List[Dict[str, object]] = []
        start_pos = horizon_days + seq_len - 1
        for pos in range(start_pos, len(idx)):
            w_end = pos - horizon_days
            u_t = float(uptime_arr[pos])
            b_t = float(booked_arr[pos])
            raw_zero_hr_vol = b_t if (u_t <= 0.0 and b_t > 0.0) else 0.0
            booked_actual = 0.0 if raw_zero_hr_vol > 0.0 else b_t
            oil_24h_eff = (booked_actual / u_t) if u_t > 0.0 else 0.0

            w_feats.append(
                [
                    float(u_7[w_end]),
                    float(u_14[w_end]),
                    float(u_30[w_end]),
                    float(u_60[w_end]),
                    float(u_90[w_end]),
                    float(a_7[w_end]),
                    float(a_30[w_end]),
                    float(a_60[w_end]),
                    float(a_90[w_end]),
                    float(u_30[w_end] - u_90[w_end]),
                    float(is_act_arr[w_end]),
                    float(on_hrs_arr[w_end]),
                    float(dsr[w_end]),
                    float(psl[w_end]),
                    float(cur_streak[w_end]),
                    float(n_shutins_90d[w_end]),
                    float(whp_arr[w_end]),
                    float(wht_arr[w_end]),
                    float(chk_arr[w_end]),
                    float(pdg_arr[w_end]),
                    float(pdg_miss_arr[w_end]),
                    float(oil_7d_arr[w_end]),
                    float(wc_7d_arr[w_end]),
                    float(age_days[w_end]),
                    float(cum_oil_mm3[w_end]),
                    float(wi_30_arr[w_end]),
                    0.0,  # placeholder for well_id assigned below
                ]
            )
            w_meta.append(
                {
                    "well": str(name),
                    "target_date": idx[pos],
                    "win_end_date": idx[w_end],
                    "uptime_frac": u_t,
                    "on_stream_hrs": float(on_hrs_arr[pos]),
                    "is_active_target": int(is_act_arr[pos]),
                    "booked_oil_actual": booked_actual,
                    "raw_zero_hr_oil_vol": raw_zero_hr_vol,
                    "oil_24h_eff": float(oil_24h_eff),
                    "trailing_uptime_30d": float(u_30[w_end]),
                    "trailing_uptime_60d": float(u_60[w_end]),
                    "anchor_oil_ff": float(oil_7d_arr[w_end]) if np.isfinite(oil_7d_arr[w_end]) else 0.0,
                }
            )

        if len(w_meta) >= min_well_samples:
            feat_rows.extend(w_feats)
            meta_rows.extend(w_meta)

    if not meta_rows:
        raise ValueError(f"No calendar uptime samples constructed for horizon={horizon_days}d.")

    X = pd.DataFrame(feat_rows, columns=UPTIME_FEATURE_COLS)
    meta = pd.DataFrame(meta_rows)

    q_mask = meta["raw_zero_hr_oil_vol"] > 0.0
    if bool(q_mask.any()):
        n_q = int(q_mask.sum())
        vol_q = float(meta.loc[q_mask, "raw_zero_hr_oil_vol"].sum())
        warnings.warn(
            f"Quarantined {n_q} row(s) with ON_STREAM_HRS <= 0.0 and BORE_OIL_VOL > 0.0 "
            f"(total {vol_q:.2f} Sm3 preserved in meta['raw_zero_hr_oil_vol']; "
            f"booked_oil_actual zeroed to preserve exact calendar-oil identity).",
            UserWarning,
            stacklevel=2,
        )

    expected_win_end = meta["target_date"] - pd.Timedelta(days=horizon_days)
    assert (meta["win_end_date"] == expected_win_end).all(), "LEAK: uptime win_end_date != target_date - H!"
    assert not meta["well"].isin(excluded_producers).any(), "LEAK: excluded producer in uptime dataset!"
    assert meta["uptime_frac"].between(0.0, 1.0).all(), "uptime_frac out of [0, 1]!"

    well_names = sorted(meta["well"].unique().tolist())
    well_to_idx = {w: i for i, w in enumerate(well_names)}
    X["well_id"] = meta["well"].map(well_to_idx).astype(int).to_numpy()

    return CalendarUptimeDataset(
        X=X,
        meta=meta,
        feature_cols=list(UPTIME_FEATURE_COLS),
        horizon_days=horizon_days,
        well_names=well_names,
    )


class Stage1UptimePredictor:
    """Strictly causal Stage-1 uptime predictor comparing rolling naive baselines vs. HGB hurdle/regression."""

    def __init__(
        self,
        mode: str = "hurdle_cls_cond",
        random_state: int = 42,
        max_depth: int = 3,
        learning_rate: float = 0.05,
        max_iter: int = 150,
        min_samples_leaf: int = 30,
        l2_regularization: float = 1.0,
    ) -> None:
        if mode not in UPTIME_MODES:
            raise ValueError(f"Unsupported uptime mode: {mode!r}. Expected one of {UPTIME_MODES}.")
        self.mode = mode
        self.random_state = random_state
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.feature_cols: List[str] = []
        self.cls_model: Optional[HistGradientBoostingClassifier] = None
        self.reg_model: Optional[HistGradientBoostingRegressor] = None
        self.const_prob: Optional[float] = None
        self.cond_uptime_by_well: Dict[str, float] = {}
        self.global_cond_uptime: float = 0.95
        self.fit_max_date: str = ""

    def fit(
        self,
        X: pd.DataFrame,
        meta: pd.DataFrame,
        cutoff_date: Optional[str] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "Stage1UptimePredictor":
        td = pd.to_datetime(meta["target_date"])
        max_td = td.max()
        if cutoff_date is not None:
            cutoff_ts = pd.Timestamp(cutoff_date)
            if max_td >= cutoff_ts:
                raise ValueError(
                    f"Uptime Stage-1 leakage: fit max target_date ({max_td}) >= cutoff ({cutoff_ts})."
                )
        self.fit_max_date = max_td.strftime("%Y-%m-%d")
        self.feature_cols = list(X.columns)

        if self.mode in {"naive_trailing_30d", "naive_trailing_60d"}:
            return self

        cat_cols = ["well_id"] if "well_id" in self.feature_cols else None
        if self.mode == "hurdle_cls_cond":
            y_bin = meta["is_active_target"].to_numpy(dtype=np.int64)
            u_arr = meta["uptime_frac"].to_numpy(dtype=np.float64)
            act_mask = y_bin == 1
            if act_mask.any():
                self.global_cond_uptime = float(np.clip(np.mean(u_arr[act_mask]), 0.25, 1.0))
                df_tmp = pd.DataFrame({"well": meta["well"].to_numpy()[act_mask], "u": u_arr[act_mask]})
                self.cond_uptime_by_well = {
                    str(w): float(np.clip(v, 0.25, 1.0))
                    for w, v in df_tmp.groupby("well")["u"].mean().items()
                }
            else:
                self.global_cond_uptime = 0.95
                self.cond_uptime_by_well = {}

            if len(np.unique(y_bin)) < 2:
                self.cls_model = None
                self.const_prob = float(np.clip(y_bin.mean(), 0.0, 1.0))
            else:
                self.const_prob = None
                self.cls_model = HistGradientBoostingClassifier(
                    max_depth=self.max_depth,
                    learning_rate=self.learning_rate,
                    max_iter=self.max_iter,
                    min_samples_leaf=self.min_samples_leaf,
                    l2_regularization=self.l2_regularization,
                    categorical_features=cat_cols,
                    random_state=self.random_state,
                )
                self.cls_model.fit(X[self.feature_cols], y_bin, sample_weight=sample_weight)
        elif self.mode == "direct_hgb_reg":
            y_u = np.clip(meta["uptime_frac"].to_numpy(dtype=np.float64), 0.0, 1.0)
            self.reg_model = HistGradientBoostingRegressor(
                loss="squared_error",
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                max_iter=self.max_iter,
                min_samples_leaf=self.min_samples_leaf,
                l2_regularization=self.l2_regularization,
                categorical_features=cat_cols,
                random_state=self.random_state,
            )
            self.reg_model.fit(X[self.feature_cols], y_u, sample_weight=sample_weight)
        return self

    def predict_active_prob(
        self,
        X: pd.DataFrame,
        meta: Optional[pd.DataFrame] = None,
    ) -> np.ndarray:
        if self.mode == "naive_trailing_30d":
            col = "uptime_mean_30d" if "uptime_mean_30d" in X.columns else "trailing_uptime_30d"
            return np.clip(X[col].to_numpy(dtype=np.float64), 0.0, 1.0)
        if self.mode == "naive_trailing_60d":
            col = "uptime_mean_60d" if "uptime_mean_60d" in X.columns else "trailing_uptime_60d"
            return np.clip(X[col].to_numpy(dtype=np.float64), 0.0, 1.0)
        if self.mode == "hurdle_cls_cond":
            if self.cls_model is None:
                return np.full(len(X), float(self.const_prob or 0.0), dtype=np.float64)
            return np.clip(self.cls_model.predict_proba(X[self.feature_cols])[:, 1], 0.0, 1.0)
        assert self.reg_model is not None, "Stage1UptimePredictor must be fitted before predict()."
        return np.clip(self.reg_model.predict(X[self.feature_cols]), 0.0, 1.0)

    def predict(
        self,
        X: pd.DataFrame,
        meta: Optional[pd.DataFrame] = None,
    ) -> np.ndarray:
        if self.mode == "naive_trailing_30d":
            return self.predict_active_prob(X, meta)
        if self.mode == "naive_trailing_60d":
            return self.predict_active_prob(X, meta)
        if self.mode == "hurdle_cls_cond":
            p_act = self.predict_active_prob(X, meta)
            if meta is not None and "well" in meta.columns:
                cond = np.array(
                    [self.cond_uptime_by_well.get(str(w), self.global_cond_uptime) for w in meta["well"]],
                    dtype=np.float64,
                )
            else:
                cond = np.full(len(X), self.global_cond_uptime, dtype=np.float64)
            return np.clip(p_act * cond, 0.0, 1.0)
        assert self.reg_model is not None, "Stage1UptimePredictor must be fitted before predict()."
        return np.clip(self.reg_model.predict(X[self.feature_cols]), 0.0, 1.0)

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
        joblib.dump(self, tmp)
        os.replace(tmp, p)

    @staticmethod
    def load(path: Path | str) -> "Stage1UptimePredictor":
        return joblib.load(Path(path))


def run_uptime_pre_cutoff_cv(
    uptime_ds: CalendarUptimeDataset,
    cfg: PipelineConfig,
) -> Tuple[pd.DataFrame, str, str, str]:
    """Evaluate all 4 Stage-1 uptime predictors on expanding pre-cutoff CV (< test_cutoff).

    Returns `(cv_df, selected_mode, best_ml_mode, best_naive_mode)`.
    """
    meta = uptime_ds.meta
    td = pd.to_datetime(meta["target_date"])
    tc = pd.Timestamp(cfg.splits.test_cutoff)

    folds = []
    for fi, vs_str in enumerate(cfg.splits.cv_val_starts, start=1):
        vs = pd.Timestamp(vs_str)
        ve = vs + pd.DateOffset(months=cfg.splits.val_window_months)
        tr_m = (td < vs).to_numpy()
        va_m = ((td >= vs) & (td < ve)).to_numpy()
        if tr_m.sum() == 0 or va_m.sum() == 0:
            continue
        assert meta.loc[tr_m, "target_date"].max() < vs
        assert meta.loc[va_m, "target_date"].max() < tc
        folds.append((fi, vs_str, tr_m, va_m))

    rows = []
    for mode in UPTIME_MODES:
        oof_parts = []
        for fi, vs_str, tr_m, va_m in folds:
            mdl = Stage1UptimePredictor(mode=mode, random_state=42)
            mdl.fit(uptime_ds.X.loc[tr_m], meta.loc[tr_m], cutoff_date=vs_str)
            u_hat = mdl.predict(uptime_ds.X.loc[va_m], meta.loc[va_m])
            p_act = mdl.predict_active_prob(uptime_ds.X.loc[va_m], meta.loc[va_m])
            part = meta.loc[va_m, ["well", "target_date", "uptime_frac", "is_active_target"]].copy()
            part["fold"] = fi
            part["u_hat"] = u_hat
            part["p_act"] = p_act
            oof_parts.append(part)

        oof = pd.concat(oof_parts, ignore_index=True)
        rmses, maes, briers = [], [], []
        f1c_mae = f15d_mae = np.nan
        for w, g in oof.groupby("well"):
            u = g["uptime_frac"].to_numpy(dtype=np.float64)
            uh = g["u_hat"].to_numpy(dtype=np.float64)
            yb = g["is_active_target"].to_numpy(dtype=np.float64)
            pa = g["p_act"].to_numpy(dtype=np.float64)
            rmses.append(float(np.sqrt(np.mean((uh - u) ** 2)) * 100.0))
            mae_w = float(np.mean(np.abs(uh - u)) * 100.0)
            maes.append(mae_w)
            briers.append(float(np.mean((pa - yb) ** 2)))
            if w == "15/9-F-1 C":
                f1c_mae = mae_w
            elif w == "15/9-F-15 D":
                f15d_mae = mae_w

        u_sum = float(oof["uptime_frac"].sum())
        uh_sum = float(oof["u_hat"].sum())
        bias_pct = (uh_sum - u_sum) / max(u_sum, 1e-6) * 100.0
        rows.append(
            {
                "mode": mode,
                "family": "Naive" if mode.startswith("naive_") else "ML",
                "oof_rows": int(len(oof)),
                "uptime_rmse_pts": float(np.mean(rmses)),
                "uptime_mae_pts": float(np.mean(maes)),
                "active_brier": float(np.mean(briers)),
                "cum_uptime_bias_pct": bias_pct,
                "f1c_uptime_mae_pts": f1c_mae,
                "f15d_uptime_mae_pts": f15d_mae,
            }
        )

    cv_df = pd.DataFrame(rows).sort_values("uptime_rmse_pts").reset_index(drop=True)
    ml_df = cv_df[cv_df["family"] == "ML"].sort_values("uptime_rmse_pts")
    naive_df = cv_df[cv_df["family"] == "Naive"].sort_values("uptime_rmse_pts")
    best_ml_mode = str(ml_df.iloc[0]["mode"])
    best_naive_mode = str(naive_df.iloc[0]["mode"])
    if float(ml_df.iloc[0]["uptime_rmse_pts"]) < float(naive_df.iloc[0]["uptime_rmse_pts"]):
        selected_mode = best_ml_mode
    else:
        selected_mode = best_naive_mode
    return cv_df, selected_mode, best_ml_mode, best_naive_mode


def build_booked_calendar_oil_table(
    cal_df: pd.DataFrame,
    sm3_to_bbl: float = SM3_TO_BBL,
    selected_uptime_label: str = "naive_trailing_60d",
    ml_uptime_label: str = "hurdle_cls_cond",
) -> pd.DataFrame:
    """Compare Naive, CV-Selected 2-Stage (primary), and ML Hurdle Challenger booked calendar oil.

    Exact algebraic identity per day and aggregated across wells for the CV-Selected 2-Stage forecast:
        (u_sel * r_hat - u * r) == (u_sel - u) * r_hat + u * (r_hat - r)
                                   [Shut-In / Uptime Err]  [Active-Day Rate Err]
    """
    df = cal_df.copy()
    u = df["uptime_frac"].to_numpy(dtype=np.float64)
    u_nai = np.clip(df["naive_uptime_hat"].to_numpy(dtype=np.float64), 0.0, 1.0)
    u_ml = np.clip(df["hurdle_uptime_hat"].to_numpy(dtype=np.float64), 0.0, 1.0)
    if "selected_uptime_hat" in df.columns:
        u_sel = np.clip(df["selected_uptime_hat"].to_numpy(dtype=np.float64), 0.0, 1.0)
    else:
        u_sel = u_ml.copy()
    r_eff = df["oil_24h_eff"].to_numpy(dtype=np.float64)
    r_anc = np.clip(df["anchor_oil_ff"].to_numpy(dtype=np.float64), 0.0, None)
    r_hat = np.clip(df["stage2_oil_24h_hat"].to_numpy(dtype=np.float64), 0.0, None)

    booked_act = df["booked_oil_actual"].to_numpy(dtype=np.float64)
    naive_booked = u_nai * r_anc
    sel_booked = u_sel * r_hat
    ml_booked = u_ml * r_hat
    shutin_err = (u_sel - u) * r_hat
    rate_err = u * (r_hat - r_eff)
    assert np.allclose(shutin_err + rate_err, sel_booked - booked_act, atol=1e-5), (
        "Booked-oil error decomposition identity violated!"
    )

    df["_u_sel"] = u_sel
    df["_naive_booked"] = naive_booked
    df["_sel_booked"] = sel_booked
    df["_ml_booked"] = ml_booked
    df["_shutin_err"] = shutin_err
    df["_rate_err"] = rate_err

    order = (
        df.groupby("well")["booked_oil_actual"]
        .sum()
        .sort_values(ascending=False)
        .index.tolist()
    )
    rows = []
    for w in order:
        g = df[df["well"] == w]
        reg = str(g["regime"].iloc[0]) if "regime" in g.columns else "Continuous"
        act_k = float(g["booked_oil_actual"].sum() / 1e3)
        nai_k = float(g["_naive_booked"].sum() / 1e3)
        sel_k = float(g["_sel_booked"].sum() / 1e3)
        ml_k = float(g["_ml_booked"].sum() / 1e3)
        sh_k = float(g["_shutin_err"].sum() / 1e3)
        rt_k = float(g["_rate_err"].sum() / 1e3)
        denom = max(abs(sh_k) + abs(rt_k), 1e-12)
        rows.append(
            {
                "Well": w,
                "Regime": reg,
                "Calendar Days": int(len(g)),
                "Active Days": int(g["is_active_target"].sum()),
                "Actual Uptime (%)": float(g["uptime_frac"].mean() * 100.0),
                "CV-Selected Uptime (%)": float(g["_u_sel"].mean() * 100.0),
                "ML Hurdle Uptime (%)": float(g["hurdle_uptime_hat"].mean() * 100.0),
                "Actual Booked (kSm3)": act_k,
                "Actual Booked (kbbl)": act_k * sm3_to_bbl,
                "Naive Booked (kSm3)": nai_k,
                "Naive Err (%)": (nai_k - act_k) / max(act_k, 1e-9) * 100.0,
                "CV-Selected 2-Stage (kSm3)": sel_k,
                "CV-Selected 2-Stage (kbbl)": sel_k * sm3_to_bbl,
                "CV-Selected Err (%)": (sel_k - act_k) / max(act_k, 1e-9) * 100.0,
                "Shut-In / Uptime Err (kSm3)": sh_k,
                "Shut-In / Uptime Err (%)": sh_k / max(act_k, 1e-9) * 100.0,
                "Rate Err (kSm3)": rt_k,
                "Rate Err (%)": rt_k / max(act_k, 1e-9) * 100.0,
                "Shut-In Err Share (%)": abs(sh_k) / denom * 100.0,
                "ML Hurdle Challenger (kSm3)": ml_k,
                "ML Hurdle Err (%)": (ml_k - act_k) / max(act_k, 1e-9) * 100.0,
                "Selected_Stage1_Mode": selected_uptime_label,
                "ML_Challenger_Mode": ml_uptime_label,
            }
        )

    out_df = pd.DataFrame(rows)
    tot_act = float(out_df["Actual Booked (kSm3)"].sum())
    tot_nai = float(out_df["Naive Booked (kSm3)"].sum())
    tot_sel = float(out_df["CV-Selected 2-Stage (kSm3)"].sum())
    tot_ml = float(out_df["ML Hurdle Challenger (kSm3)"].sum())
    tot_sh = float(out_df["Shut-In / Uptime Err (kSm3)"].sum())
    tot_rt = float(out_df["Rate Err (kSm3)"].sum())
    tot_denom = max(abs(tot_sh) + abs(tot_rt), 1e-12)
    tot_row = {
        "Well": f"FIELD TOTAL ({len(order)} wells)",
        "Regime": "All",
        "Calendar Days": int(out_df["Calendar Days"].sum()),
        "Active Days": int(out_df["Active Days"].sum()),
        "Actual Uptime (%)": float(df["uptime_frac"].mean() * 100.0),
        "CV-Selected Uptime (%)": float(df["_u_sel"].mean() * 100.0),
        "ML Hurdle Uptime (%)": float(df["hurdle_uptime_hat"].mean() * 100.0),
        "Actual Booked (kSm3)": tot_act,
        "Actual Booked (kbbl)": tot_act * sm3_to_bbl,
        "Naive Booked (kSm3)": tot_nai,
        "Naive Err (%)": (tot_nai - tot_act) / max(tot_act, 1e-9) * 100.0,
        "CV-Selected 2-Stage (kSm3)": tot_sel,
        "CV-Selected 2-Stage (kbbl)": tot_sel * sm3_to_bbl,
        "CV-Selected Err (%)": (tot_sel - tot_act) / max(tot_act, 1e-9) * 100.0,
        "Shut-In / Uptime Err (kSm3)": tot_sh,
        "Shut-In / Uptime Err (%)": tot_sh / max(tot_act, 1e-9) * 100.0,
        "Rate Err (kSm3)": tot_rt,
        "Rate Err (%)": tot_rt / max(tot_act, 1e-9) * 100.0,
        "Shut-In Err Share (%)": abs(tot_sh) / tot_denom * 100.0,
        "ML Hurdle Challenger (kSm3)": tot_ml,
        "ML Hurdle Err (%)": (tot_ml - tot_act) / max(tot_act, 1e-9) * 100.0,
        "Selected_Stage1_Mode": selected_uptime_label,
        "ML_Challenger_Mode": ml_uptime_label,
    }
    macro_abs_row = {
        "Well": f"MEAN |Well Err| ({len(order)} wells)",
        "Regime": "Macro Abs",
        "Calendar Days": np.nan,
        "Active Days": np.nan,
        "Actual Uptime (%)": np.nan,
        "CV-Selected Uptime (%)": np.nan,
        "ML Hurdle Uptime (%)": np.nan,
        "Actual Booked (kSm3)": np.nan,
        "Actual Booked (kbbl)": np.nan,
        "Naive Booked (kSm3)": np.nan,
        "Naive Err (%)": float(out_df["Naive Err (%)"].abs().mean()),
        "CV-Selected 2-Stage (kSm3)": np.nan,
        "CV-Selected 2-Stage (kbbl)": np.nan,
        "CV-Selected Err (%)": float(out_df["CV-Selected Err (%)"].abs().mean()),
        "Shut-In / Uptime Err (kSm3)": np.nan,
        "Shut-In / Uptime Err (%)": float(out_df["Shut-In / Uptime Err (%)"].abs().mean()),
        "Rate Err (kSm3)": np.nan,
        "Rate Err (%)": float(out_df["Rate Err (%)"].abs().mean()),
        "Shut-In Err Share (%)": float(out_df["Shut-In Err Share (%)"].mean()),
        "ML Hurdle Challenger (kSm3)": np.nan,
        "ML Hurdle Err (%)": float(out_df["ML Hurdle Err (%)"].abs().mean()),
        "Selected_Stage1_Mode": selected_uptime_label,
        "ML_Challenger_Mode": ml_uptime_label,
    }
    return pd.concat([out_df, pd.DataFrame([tot_row, macro_abs_row])], ignore_index=True)
