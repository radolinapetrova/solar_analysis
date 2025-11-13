# save as: predictions_new.py
from __future__ import annotations

from glob import glob
from pathlib import Path
from typing import Iterable, List, Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

# ---- Configuration ----
COL_TIME = "time_utc"
COL_ENERGY = "MSG_hourly_Whm2"
COL_PIXEL = "pixel_id"
EPS = 1.0  # Wh/m² threshold for “sunlit” hour


# ------------------------------ Utilities ------------------------------ #
def get_active_hours(df: pd.DataFrame, energy_col: str, yday_str: str | None = None) -> list[int]:
    """Identify daylight hours to predict."""
    if yday_str is not None:
        h_yday = df.loc[(df["date"] == yday_str) & (df[energy_col] > EPS), "hour_utc"].unique()
        if h_yday.size:
            return sorted(int(h) for h in h_yday)

    days = df["date"].nunique()
    counts = (
        df[df[energy_col] > EPS]
        .groupby("hour_utc")["date"]
        .nunique()
        .sort_index()
    )
    common = counts[counts >= max(1, 0.30 * days)].index.tolist()
    if common:
        return sorted(int(h) for h in common)
    return list(range(5, 20))  # fallback


def _read_hourly(paths: Iterable[str]) -> pd.DataFrame:
    """Read and normalize hourly CSV files."""
    files: list[str] = []
    for pat in paths:
        files.extend(glob(pat))
    if not files:
        raise SystemExit("No files matched --hourly-files")

    dfs = []
    for f in sorted(files):
        df = pd.read_csv(f)
        need = {COL_TIME, COL_ENERGY, COL_PIXEL, "lat", "lon"}
        miss = need - set(df.columns)
        if miss:
            raise SystemExit(f"{f} missing columns: {miss}")

        df[COL_TIME] = pd.to_datetime(df[COL_TIME], utc=True)
        df[COL_PIXEL] = df[COL_PIXEL].astype(int)
        df[COL_ENERGY] = df[COL_ENERGY].astype(float)
        df["lat"] = df["lat"].astype(float)
        df["lon"] = df["lon"].astype(float)

        df["date"] = df[COL_TIME].dt.strftime("%Y-%m-%d")
        df["hour_utc"] = df[COL_TIME].dt.hour.astype(int)

        dfs.append(df[[COL_TIME, "date", "hour_utc", COL_PIXEL, COL_ENERGY, "lat", "lon"]])

    return pd.concat(dfs, ignore_index=True)


def _fit_models(X: pd.DataFrame, y: np.ndarray) -> Dict[str, object]:
    """Fit tree-based models (RF and XGB)."""
    models: Dict[str, object] = {}

    rf = RandomForestRegressor(
        n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=42
    )
    rf.fit(X, y)
    models["RF"] = rf

    xgb = XGBRegressor(
        n_estimators=800, learning_rate=0.05, max_depth=6,
        subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
        n_jobs=-1, random_state=42, tree_method="hist"
    )
    xgb.fit(X, y)
    models["XGB"] = xgb

    return models


# ------------------------------ Main routine ------------------------------ #
def run_dayahead_from_hourly(
    hourly_files: List[str],
    target_date: str,
    out_dir: str | None = None,
):
    df = _read_hourly(hourly_files)
    if df.empty:
        raise SystemExit("No data after filtering exclude_ids.")

    # yesterday key
    df["date_prev"] = (df[COL_TIME] - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")

    # --- Lags (yesterday same hour, -1h, +1h) --- #
    prev0 = df[["date", "hour_utc", COL_PIXEL, COL_ENERGY]].rename(
        columns={"date": "date_prev", COL_ENERGY: "y_y0"}
    )
    prevm1 = (
        df.assign(hour_utc=df["hour_utc"] + 1)[["date", "hour_utc", COL_PIXEL, COL_ENERGY]]
        .rename(columns={"date": "date_prev", COL_ENERGY: "y_ym1"})
    )
    prevm1 = prevm1[(prevm1["hour_utc"] >= 0) & (prevm1["hour_utc"] <= 23)]
    prevp1 = (
        df.assign(hour_utc=df["hour_utc"] - 1)[["date", "hour_utc", COL_PIXEL, COL_ENERGY]]
        .rename(columns={"date": "date_prev", COL_ENERGY: "y_yp1"})
    )
    prevp1 = prevp1[(prevp1["hour_utc"] >= 0) & (prevp1["hour_utc"] <= 23)]

    m = (
        df.merge(prev0, on=["date_prev", "hour_utc", COL_PIXEL], how="left")
          .merge(prevm1, on=["date_prev", "hour_utc", COL_PIXEL], how="left")
          .merge(prevp1, on=["date_prev", "hour_utc", COL_PIXEL], how="left")
    )

    # Handle first/last hours per day
    bounds = (
        df.loc[df[COL_ENERGY] > EPS, ["date", "hour_utc"]]
        .groupby("date")["hour_utc"]
        .agg(["min", "max"])
        .rename(columns={"min": "first", "max": "last"})
    )
    m["first"] = m["date"].map(bounds["first"])
    m["last"] = m["date"].map(bounds["last"])
    m.loc[m["hour_utc"] == m["first"], "y_ym1"] = 0.0
    m.loc[m["hour_utc"] == m["last"], "y_yp1"] = 0.0
    m = m.drop(columns=["first", "last"])

    # Train models
    FEATS = ["y_ym1", "y_y0", "y_yp1", "lat", "lon", COL_PIXEL]
    X_df = m[FEATS].copy().fillna(0.0)
    y = m[COL_ENERGY].astype(float).to_numpy()
    models = _fit_models(X_df, y)

    # Output directory
    out_path = Path(out_dir) if out_dir else (Path.cwd() / "dayahead_out")
    out_path.mkdir(parents=True, exist_ok=True)

    # Target day feature frame
    tgt = pd.Timestamp(target_date, tz="UTC")
    yday_str = (tgt - pd.Timedelta(days=1)).date().strftime("%Y-%m-%d")
    pixels = sorted(df[COL_PIXEL].unique().tolist())
    hours_to_predict = get_active_hours(df, energy_col=COL_ENERGY, yday_str=yday_str)
    h_first, h_last = min(hours_to_predict), max(hours_to_predict)

    def ymap(h: int) -> dict[int, float]:
        sel = (df["date"] == yday_str) & (df["hour_utc"] == h)
        return df.loc[sel, [COL_PIXEL, COL_ENERGY]].set_index(COL_PIXEL)[COL_ENERGY].to_dict()

    lat_map = df.drop_duplicates(COL_PIXEL).set_index(COL_PIXEL)["lat"].to_dict()
    lon_map = df.drop_duplicates(COL_PIXEL).set_index(COL_PIXEL)["lon"].to_dict()

    rows = []
    for h in hours_to_predict:
        map_y0 = ymap(h)
        map_ym1 = ymap(h - 1) if h - 1 >= 0 else {}
        map_yp1 = ymap(h + 1) if h + 1 <= 23 else {}
        for pid in pixels:
            y0 = map_y0.get(pid, np.nan)
            ym1 = map_ym1.get(pid, np.nan)
            yp1 = map_yp1.get(pid, np.nan)
            if h == h_first:
                ym1 = 0.0
            if h == h_last:
                yp1 = 0.0
            rows.append({
                "date": str(tgt.date()),
                "hour_utc": h,
                COL_PIXEL: pid,
                "y_ym1": ym1, "y_y0": y0, "y_yp1": yp1,
                "lat": float(lat_map[pid]), "lon": float(lon_map[pid]),
            })

    tgt_df = pd.DataFrame(rows, columns=["date","hour_utc",COL_PIXEL,"y_ym1","y_y0","y_yp1","lat","lon"])
    X_tgt_df = tgt_df[FEATS].copy().fillna(0.0)

    # Predict for each model
    for name, model in models.items():
        yhat = model.predict(X_tgt_df).astype(float)

        out = tgt_df.copy()
        dt_utc = pd.to_datetime(out["date"]) + pd.to_timedelta(out["hour_utc"], unit="h")
        dt_utc = dt_utc.dt.tz_localize("UTC")
        out["time_utc"] = dt_utc.astype(str)

        pred_col = f"{name}_hourly_Whm2"
        out[pred_col] = yhat
        hourly_cols = ["time_utc", pred_col, COL_PIXEL, "lat", "lon"]
        out = out[hourly_cols].sort_values([COL_PIXEL, "time_utc"]).reset_index(drop=True)
        out.to_csv(out_path / f"hourly_{name}.csv", index=False)

        # Daily totals
        tmp = tgt_df[["date", COL_PIXEL, "lat", "lon"]].copy()
        tmp[pred_col] = yhat
        daily = (
            tmp.groupby(["date", COL_PIXEL], as_index=False)[pred_col].sum()
            .merge(tmp.drop_duplicates([COL_PIXEL])[[COL_PIXEL, "lat", "lon"]],
                   on=COL_PIXEL, how="left")
            .sort_values([COL_PIXEL, "date"])
        )
        daily.to_csv(out_path / f"daily_{name}.csv", index=False)

    return {"ok": True, "out_dir": str(out_path), "models": list(models.keys())}


# ------------------------------ Run directly ------------------------------ #
if __name__ == "__main__":
    paths = [
        # paths to the files for the previous 7 days
    ]

    result = run_dayahead_from_hourly(
        hourly_files=paths,
        target_date="2025-05-18",
        out_dir=r"", # path to where the predictions will be saved
    )

    print(result)
