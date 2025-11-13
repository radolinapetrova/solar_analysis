import pandas as pd
import numpy as np
from pyproj import Transformer, CRS
from math import exp
from pathlib import Path
import re

def detect_column(df_hourly):
    cols = [c for c in df_hourly.columns if re.fullmatch(r".+_hourly_Whm2", c)]
    col = cols[0]
    name = col.split("_")[0]
    return name

station_lat, station_lon = 51.451, 5.377
sigmas_km = [0.5, 1.0, 2.0, 3.0, 5.0]

# df_hourly = pd.read_csv(r"R:\dev\data\Eindhoven\predictions\hourly_XGB.csv", parse_dates=["time_utc"])

    
def gaussian_weights(dist_m, sigma_m):
    w = np.exp(-0.5 * (dist_m / sigma_m)**2)
    s = w.sum()
    return w / s if s > 0 else w

def build_smoothed_series_at_station_all(df_hourly, station_lat, station_lon,
                                     sigma_km=1.0, proj="EPSG:28992"):
    # unique centroids per pixel
    pix = (df_hourly
           .drop_duplicates(subset=["pixel_id"])
           .loc[:, ["pixel_id","lat","lon"]]
           .sort_values("pixel_id"))
    tf = Transformer.from_crs("EPSG:4326", CRS.from_user_input(proj), always_xy=True)
    px, py = tf.transform(pix["lon"].values, pix["lat"].values)
    sx, sy = tf.transform(station_lon, station_lat)

    dist_m = np.hypot(px - sx, py - sy)
    weights = pd.Series(gaussian_weights(dist_m, sigma_km*1000.0))
    weights_df = pd.DataFrame({"pixel_id": pix["pixel_id"].values, "w": weights})

    name = detect_column(df_hourly)
    tmp = df_hourly.merge(weights_df, on="pixel_id", how="left")
    smoothed = (tmp.assign(weighted=lambda d: d["w"] * d[f"{name}_hourly_Whm2"])
                  .groupby("time_utc", as_index=False)["weighted"].sum()
                  .rename(columns={"weighted":f"{name}_smoothed_Whm2"}))
    return smoothed


def safe_norm(x, denom):
    """Return x/denom, or np.nan if denom==0."""
    return np.nan if denom == 0 else (x / denom)

def smape(y_true, y_pred):
    """Symmetric MAPE (%) robust to zeros."""
    denom = (np.abs(y_true) + np.abs(y_pred))
    m = denom > 0
    if not np.any(m): 
        return np.nan
    return 200.0 * np.mean(np.abs(y_pred[m] - y_true[m]) / denom[m])

ind = 1
while ind < 32:
    if ind < 10:
        df_hourly = pd.read_csv(rf"hourly_2025-05-0{ind}.csv", parse_dates=["time_utc"])
    else:
        df_hourly = pd.read_csv(rf"hourly_2025-05-{ind}.csv", parse_dates=["time_utc"])
    df_hourly["time_utc"] = pd.to_datetime(df_hourly["time_utc"], utc=True)
    date = df_hourly["time_utc"][0].strftime("%Y-%m-%d")
    knmi = pd.read_csv(rf"knmi_370_eindhoven_{date}_hourly_whm2.csv", parse_dates=["time_utc"])
    knmi["time_utc"] = pd.to_datetime(knmi["time_utc"], utc=True)
    knmi = knmi[["time_utc", "KNMI_Whm2"]]
    ind += 1

    name = detect_column(df_hourly)
    if "MSG" == name:
        out_dir = Path(rf"")
    else:
        out_dir = Path(rf"")
    out_dir.mkdir(parents=True, exist_ok=True)

    for sigma in sigmas_km:
        sm = build_smoothed_series_at_station_all(df_hourly, station_lat, station_lon, sigma_km=sigma)
        val = (knmi.merge(sm, on="time_utc", how="inner")
                .dropna(subset=["KNMI_Whm2",f"{name}_smoothed_Whm2"])
                .sort_values("time_utc")
                .reset_index(drop=True))

        # 2) Metrics
        diff = val[f"{name}_smoothed_Whm2"] - val["KNMI_Whm2"]
        mbe  = float(diff.mean())                                   # Wh/m²
        rmse = float(np.sqrt((diff**2).mean()))                     # Wh/m²
        mae  = float(np.mean(np.abs(diff)))                         # Wh/m²
        r    = float(val[["KNMI_Whm2",f"{name}_smoothed_Whm2"]].corr().iloc[0,1])
        r2   = float(r**2)

        n = int(len(val))
        mean_knmi = float(val["KNMI_Whm2"].mean())
        mean_msg  = float(val[f"{name}_smoothed_Whm2"].mean())
        sum_knmi  = float(val["KNMI_Whm2"].sum())                   # daily Wh/m² over overlap
        sum_msg   = float(val[f"{name}_smoothed_Whm2"].sum())

        # normalized errors (% of KNMI mean); guard for zero-mean
        nMBE  = safe_norm(mbe, mean_knmi) * 100.0 if mean_knmi != 0 else np.nan
        nRMSE = safe_norm(rmse, mean_knmi) * 100.0 if mean_knmi != 0 else np.nan
        sMAPE = float(smape(val["KNMI_Whm2"].values, val[f"{name}_smoothed_Whm2"].values))  # %

        if n >= 2:
            b, a = np.polyfit(val["KNMI_Whm2"].values, val[f"{name}_smoothed_Whm2"].values, 1)
            slope = float(b)
            intercept = float(a)
        else:
            slope = np.nan
            intercept = np.nan

        # 3) Print summary
        print(f"σ={sigma:>4.1f} km | N={n:3d}  MBE={mbe:7.1f} Wh/m²  RMSE={rmse:7.1f}  "
            f"MAE={mae:7.1f}  r={r:0.3f}  R²={r2:0.3f}  nMBE={nMBE if not np.isnan(nMBE) else np.nan:.2f}%  "
            f"nRMSE={nRMSE if not np.isnan(nRMSE) else np.nan:.2f}%  sMAPE={sMAPE:.2f}%")

        # 4) Save paired hourly values with sigma in filename
        base = f"validation_knmi370_{name}_smoothed_{date}_sigma-{sigma:.1f}km"
        hourly_path  = out_dir / f"{base}.csv"
        metrics_path = out_dir / f"{base}_metrics.csv"

        val[["time_utc","KNMI_Whm2",f"{name}_smoothed_Whm2"]].to_csv(hourly_path, index=False)


        metrics_row = {
            "sigma_km": sigma,
            "samples": n,
            "MBE_Whm2": round(mbe, 3),
            "RMSE_Whm2": round(rmse, 3),
            "MAE_Whm2": round(mae, 3),
            "r": round(r, 6),
            "R2": round(r2, 6),
            "mean_KNMI_Whm2": round(mean_knmi, 3),
            f"mean_{name}_Whm2": round(mean_msg, 3),
            "sum_KNMI_Whm2": round(sum_knmi, 3),
            f"sum_{name}_Whm2": round(sum_msg, 3),
            "nMBE_percent": None if np.isnan(nMBE) else round(nMBE, 3),
            "nRMSE_percent": None if np.isnan(nRMSE) else round(nRMSE, 3),
            "sMAPE_percent": round(sMAPE, 3),
            f"slope_{name}_vs_KNMI": None if np.isnan(slope) else round(slope, 6),
            f"intercept_{name}_vs_KNMI": None if np.isnan(intercept) else round(intercept, 6),
        }
        pd.DataFrame([metrics_row]).to_csv(metrics_path, index=False)


import pandas as pd
from pathlib import Path

metrics_dir = Path(r"")

# Read and combine all metrics CSVs
df_all = pd.concat(
    (pd.read_csv(f).assign(file=f.name) for f in metrics_dir.glob("*_metrics.csv")),
    ignore_index=True
)

print("Loaded metrics files:", len(df_all))
df_all.head()

# Average stats per sigma
summary = (
    df_all.groupby("sigma_km", as_index=False)
    .agg({
        "samples": "mean",
        "MBE_Whm2": ["mean", "std"],
        "RMSE_Whm2": ["mean", "std"],
        "MAE_Whm2": ["mean", "std"],
        "r": ["mean", "std"],
        "R2": ["mean"],
        "nMBE_percent": ["mean"],
        "nRMSE_percent": ["mean"],
        "sMAPE_percent": ["mean"]
    })
)

summary.to_csv(r"sen_average_monthly.csv")















