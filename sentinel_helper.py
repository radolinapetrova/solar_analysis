from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import rioxarray as rxr
import xarray as xr
from shapely.geometry import Point
import geopandas as gpd
import os, json, glob
from datetime import datetime
from typing import Optional
import numpy as np
from rasterio.enums import Resampling

# Config (tweak if you like)
CLEAR_S2 = (4, 5, 6)     # vegetation, bare, water (safe "clear")
SCALE    = 1/10000.0     # L2A SR scale
ROI_CRS  = "EPSG:4326"   # build ROI in WGS84 and reproject rasters as needed

def _gather_by_timestamp(s2_root: str) -> dict[str, list[dict]]:
    """
    Walks s2_root/*/* and returns { ts: [ {'b03':path, 'b04':..., 'b08':..., 'scl':..., 'aot':...}, ... ] }
    where each list element corresponds to one TILE (e.g., 31UFS, 31UFT) for that timestamp.
    """
    by_ts: dict[str, list[dict]] = {}
    for tile_dir in glob.glob(os.path.join(s2_root, "*")):
        if not os.path.isdir(tile_dir):
            continue
        for time_dir in glob.glob(os.path.join(tile_dir, "*")):
            ts = os.path.basename(time_dir)  # e.g., 20250501T124041
            rec = {
                "b03": _first(time_dir, "*_B03.tif"),
                "b04": _first(time_dir, "*_B04.tif"),
                "b08": _first(time_dir, "*_B08.tif"),
                "scl": _first(time_dir, "*_SCL.tif"),
                "aot": _first(time_dir, "*_AOT.tif"),
            }
            # require at least B03, B08, SCL for NDVI + mask. B04 helps NDVI robustness but is optional.
            if rec["b03"] and rec["b08"] and rec["scl"]:
                by_ts.setdefault(ts, []).append(rec)
    return by_ts

def _first(folder: str, pattern: str) -> Optional[str]:
    g = glob.glob(os.path.join(folder, pattern))
    return g[0] if g else None

def _roi_polygon(lat: float, lon: float, buffer_km: float, crs: str = ROI_CRS):
    # small circle buffer around point
    gdf = gpd.GeoDataFrame(geometry=[Point(float(lon), float(lat))], crs="EPSG:4326")
    # project to local equal-area for a good metric buffer
    local = gdf.to_crs("EPSG:3857")  # ok for small buffers
    roi = local.buffer(buffer_km * 1000.0).to_crs(crs)
    return gpd.GeoDataFrame(geometry=roi, crs=crs)

def _open_masked(band_path: str, scl_path: str, roi_gdf: gpd.GeoDataFrame) -> xr.DataArray:
    """Open S2 band, SCL; reproject SCL to band CRS, clip both to ROI, mask by SCL clear codes, scale to [0..1]."""
    b = rxr.open_rasterio(band_path, masked=True).squeeze()
    s = rxr.open_rasterio(scl_path,  masked=True).squeeze()

    s = s.rio.reproject_match(b, resampling=Resampling.nearest)

    # reproject SCL to band CRS, then clip both to ROI (reprojected to band CRS)
    roi_band = roi_gdf.to_crs(b.rio.crs)
    b = b.rio.clip(roi_band.geometry, roi_band.crs, drop=True)
    s = s.rio.clip(roi_band.geometry, roi_band.crs, drop=True).fillna(0).astype("uint16")

    # mask by clear classes on S2 grid
    clear = np.isin(s.values, CLEAR_S2)
    b_ref = (b * SCALE).clip(0, 1).where(clear)
    return b_ref

def _mosaic_median(arrs: list[xr.DataArray]) -> xr.DataArray:
    """Median mosaic across multiple tiles already in the same CRS/grid, after xr.align."""
    if len(arrs) == 1:
        return arrs[0]
    # align on union, then median
    arrs_aligned = xr.align(*arrs, join="outer")
    return xr.concat(arrs_aligned, dim="stack").median("stack", skipna=True)

def summarize_s2_month(
    s2_root: str,
    lat: float, lon: float,
    buffer_km: float,
    year: int,
    month: int,
    out_csv: str,
    out_json: str,
) -> None:
    """
    Scans Sentinel-2 L2A in a two-level folder structure:
      s2_root/<TILE>/<YYYYMMDDThhmmss>/..._B03.tif etc.
    Groups by timestamp across tiles, clips to ROI, mosaics, and writes per-pass CSV + monthly prior JSON.
    """
    by_ts = _gather_by_timestamp(s2_root)
    if not by_ts:
        raise RuntimeError("No S2 scenes found under root.")

    # keep requested month
    def _in_month(ts: str) -> bool:
        dt = datetime.strptime(ts, "%Y%m%dT%H%M%S")
        return (dt.year == year) and (dt.month == month)
    times = sorted([ts for ts in by_ts if _in_month(ts)])
    if not times:
        raise RuntimeError(f"No S2 scenes for {year}-{month:02d} under {s2_root}.")

    roi = _roi_polygon(lat, lon, buffer_km)  # WGS84 by default

    rows = []
    for ts in times:
        tiles = by_ts[ts]  # list of dicts for this timestamp across tiles
        # try:
        # build B03/B08 (and optional B04) masked, then mosaic
        b03_list, b08_list = [], []
        for rec in tiles:
            b03_list.append(_open_masked(rec["b03"], rec["scl"], roi))
            b08_list.append(_open_masked(rec["b08"], rec["scl"], roi))

        b03 = _mosaic_median(b03_list)
        b08 = _mosaic_median(b08_list)

        # NDVI & summary stats (on ROI)
        ndvi = (b08 - b03) / (b08 + b03 + 1e-6)
        ndvi = ndvi.clip(-1, 1)
        ndvi_p05 = float(ndvi.quantile(0.05, skipna=True).compute())
        ndvi_p50 = float(ndvi.quantile(0.50, skipna=True).compute())
        ndvi_p95 = float(ndvi.quantile(0.95, skipna=True).compute())

        # crude class fractions from SCL (we’ll estimate via band footprints after masking)
        # use proportion of finite pixels as "clear coverage"
        total_px = int(np.isfinite(b03).sum().compute())
        # snow/water proxies if B04 present (optional)
        water_frac = float((b03 < 0.05).sum().compute()) / max(total_px, 1)
        snow_frac  = 0.0  # hard to do properly without SCL=11/12 here; keep 0 unless you wire SCL stats

        # pick a surface class & rho caps (simple heuristic)
        if ndvi_p50 > 0.35:
            surface = "veg";  rho_lo, rho_hi = 0.02, 0.06
        elif water_frac > 0.4:
            surface = "water"; rho_lo, rho_hi = 0.015, 0.05
        else:
            surface = "soil_or_urban"; rho_lo, rho_hi = 0.025, 0.07

        # optional AOT median if present (take median across tiles)
        aot_vals = []
        for rec in tiles:
            if rec["aot"]:
                a = rxr.open_rasterio(rec["aot"], masked=True).squeeze() * 0.001  # ← scale to unitless AOT
                a = a.rio.reproject_match(b03, resampling=Resampling.bilinear)
                a = a.rio.clip(roi.to_crs(a.rio.crs).geometry, a.rio.crs, drop=True)
                aot_vals.append(float(np.nanmedian(a.values)))
        aot_med = float(np.nanmedian(aot_vals)) if aot_vals else np.nan

        rows.append({
            "time_utc": pd.to_datetime(ts).tz_localize("UTC"),
            "ndvi_p05": ndvi_p05,
            "ndvi_p50": ndvi_p50,
            "ndvi_p95": ndvi_p95,
            "surface_class": surface,
            "rho_cs_cap_lo": rho_lo,
            "rho_cs_cap_hi": rho_hi,
            "water_frac": water_frac,
            "snow_frac": snow_frac,
            "aot_median": aot_med,
        })
        # except Exception as e:
        #     print(f"[WARN] Skipping {ts} due to: {e}")

    if not rows:
        raise RuntimeError("No valid S2 rows after processing; check inputs.")

    df = pd.DataFrame(rows).sort_values("time_utc")

    # Monthly prior (mode/median from df)
    def _mode(series: pd.Series, default):
        return series.mode().iat[0] if not series.mode().empty else default
    monthly_prior = {
        "surface_class_prior": _mode(df["surface_class"], "soil_or_urban"),
        "rho_cs_cap_lo_prior": float(df["rho_cs_cap_lo"].median()),
        "rho_cs_cap_hi_prior": float(df["rho_cs_cap_hi"].median()),
        "aot_median": float(df["aot_median"].median()) if df["aot_median"].notna().any() else np.nan,
        "ndvi_p50_median": float(df["ndvi_p50"].median()),
    }

    # Save and return nothing (per your design)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    with open(out_json, "w") as f:
        json.dump(monthly_prior, f, indent=2)
    print(f"[S2] Saved per-pass CSV → {out_csv}")
    print(f"[S2] Saved monthly prior JSON → {out_json}")


def s2_day_priors(
    csv_path: str,
    json_path: str,
    day_utc: pd.Timestamp,
    max_age_days: int = 7,
) -> dict:

    # --- load monthly prior (JSON) ---
    with open(json_path, "r") as f:
        monthly_prior = json.load(f)

    # --- load per-pass table (CSV) ---
    # Expect a 'time_utc' column
    df_s2 = pd.read_csv(csv_path)
    if "time_utc" in df_s2.columns:
        df_s2["time_utc"] = pd.to_datetime(df_s2["time_utc"], utc=True, errors="coerce")
    else:
        df_s2["time_utc"] = pd.NaT

    # normalize the target day (use noon as representative time)
    ts = pd.Timestamp(day_utc)
    ts = ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")
    day_noon = ts.normalize() + pd.Timedelta(hours=12)

    # hard fallback if table is empty or all times invalid
    if df_s2.empty or df_s2["time_utc"].isna().all():
        return {
            "rho_lo": monthly_prior["rho_cs_cap_lo_prior"],
            "rho_hi": monthly_prior["rho_cs_cap_hi_prior"],
            "surface_class": monthly_prior["surface_class_prior"],
            "snow_frac": np.nan,
            "water_frac": np.nan,
            "aot": monthly_prior.get("aot_median", np.nan),
            "source": "monthly_prior",
        }

    diffs = (df_s2["time_utc"] - day_noon).abs()
    i = int(diffs.values.argmin())
    dt_days = diffs.iloc[i] / np.timedelta64(1, "D")

    if dt_days <= max_age_days:
        row = df_s2.iloc[i]
        return {
            "rho_lo": float(row.get("rho_cs_cap_lo", monthly_prior["rho_cs_cap_lo_prior"])),
            "rho_hi": float(row.get("rho_cs_cap_hi", monthly_prior["rho_cs_cap_hi_prior"])),
            "surface_class": str(row.get("surface_class", monthly_prior["surface_class_prior"])),
            "snow_frac": float(row.get("snow_frac", np.nan)),
            "water_frac": float(row.get("water_frac", np.nan)),
            "aot": float(row.get("aot_median", monthly_prior.get("aot_median", np.nan))),
            "source": "day_pass",
            "time_utc": row["time_utc"],
        }
    else:
        return {
            "rho_lo": monthly_prior["rho_cs_cap_lo_prior"],
            "rho_hi": monthly_prior["rho_cs_cap_hi_prior"],
            "surface_class": monthly_prior["surface_class_prior"],
            "snow_frac": np.nan,
            "water_frac": np.nan,
            "aot": monthly_prior.get("aot_median", np.nan),
            "source": "monthly_prior",
        }
