import re
from pathlib import Path
import numpy as np
import pandas as pd
from zoneinfo import ZoneInfo
from satpy import Scene

from four_bands_sen import get_mean_ghi
from sen2 import build_fraction_mask


def _hour_integral_with_edges(x: pd.Series) -> float:
    if x.empty:
        return np.nan
    bin_end = x.index[0].ceil("h")
    bin_start = bin_end - pd.Timedelta(hours=1)
    xx = x.sort_index()

    def _value_at(t_target, x_sorted):
        if t_target <= x_sorted.index[0]:
            if len(x_sorted) >= 2:
                t0, v0 = x_sorted.index[0].value, x_sorted.iloc[0]
                t1, v1 = x_sorted.index[1].value, x_sorted.iloc[1]
                return float(v0 + (v1 - v0) * ((t_target.value - t0) / (t1 - t0)))
            return float(x_sorted.iloc[0])
        if t_target >= x_sorted.index[-1]:
            if len(x_sorted) >= 2:
                t0, v0 = x_sorted.index[-2].value, x_sorted.iloc[-2]
                t1, v1 = x_sorted.index[-1].value, x_sorted.iloc[-1]
                return float(v1 + (v1 - v0) * ((t_target.value - t1) / (t1 - t0)))
            return float(x_sorted.iloc[-1])
        i = x_sorted.index.searchsorted(t_target)
        t0, v0 = x_sorted.index[i-1].value, x_sorted.iloc[i-1]
        t1, v1 = x_sorted.index[i].value,   x_sorted.iloc[i]
        return float(v0 + (v1 - v0) * ((t_target.value - t0) / (t1 - t0)))

    v_start = _value_at(bin_start, xx)
    v_end   = _value_at(bin_end,   xx)
    xx_pad = xx.copy()
    xx_pad.loc[bin_start] = v_start
    xx_pad.loc[bin_end]   = v_end
    xx_pad = xx_pad.sort_index()

    t_h = (xx_pad.index - xx_pad.index[0]) / pd.Timedelta(hours=1)
    t_h = t_h.astype(float).to_numpy()

    dh = float(t_h[-1] - t_h[0])
    if not 0.9 < dh < 1.1:
        print(f"[WARN] Hour span ≠ 1h: {dh:.6f}h")

    return float(np.trapezoid(xx_pad.values, t_h))


def process_day(day_folder: str,
                mask,
                out_hourly_csv: str = None,
                out_daily_csv: str = None):
    day_folder = Path(day_folder)
    nat_files = sorted(day_folder.glob("*.nat"))
    
    rows = []
    rows2 = []
    for p in nat_files:   
        data_df, t_mid = get_mean_ghi(nat_file=str(p), w=mask) 
        GHI = data_df["GHI"]
        GHI = GHI.reindex(y=list(reversed(GHI['y'])))  

        ny = GHI.sizes["y"]
        nx = GHI.sizes["x"]

        # coords (already assigned earlier via lat_da/lon_da)
        lat = GHI["lat"].astype("float64").values
        lon = GHI["lon"].astype("float64").values

        # build pixel indices in row-major (north→south, west→east)
        iy = np.arange(ny)[:, None].repeat(nx, axis=1)
        ix = np.arange(nx)[None, :].repeat(ny, axis=0)
        pixel_id = (iy * nx + ix)

        df = pd.DataFrame({
            "time_utc": t_mid,                         # scalar broadcast
            "pixel_id": pixel_id.ravel(order="C"),
            "lat":      lat.ravel(order="C"),
            "lon":      lon.ravel(order="C"),
            "MSG_Wm2":  GHI.values.ravel(order="C"),
        })

        df2 = pd.DataFrame({
            "time_utc": t_mid,                         # scalar broadcast
            "pixel_id": pixel_id.ravel(order="C"),
            "lat":      lat.ravel(order="C"),
            "lon":      lon.ravel(order="C"),
            "GHI":      GHI.values.ravel(order="C"),
            "cl_ind":     data_df["cloud_index"].values.ravel(order="C"),
            "rho_cs":     data_df["rho_cs"].values.ravel(order="C"),
            "SZA":     data_df["SZA"].values.ravel(order="C"),
            "CMF":      data_df["CMF"].values.ravel(order="C"),
            "GHI_clear": data_df["GHI_clear"].values.ravel(order="C")
        })
        

        # keep consistent ordering
        df = df.sort_values("pixel_id").reset_index(drop=True)
        rows.append(df)
        rows2.append(df2)

    df_inst = pd.concat(rows, ignore_index=True).sort_values(["time_utc","pixel_id"]).reset_index(drop=True)
    df2 = pd.concat(rows2, ignore_index=True).sort_values(["time_utc","pixel_id"]).reset_index(drop=True)
    df2.to_csv("test.csv")

    hourly_blocks = []
    for pid, g in df_inst.groupby("pixel_id", sort=True):
        # keep per-pixel coordinates
        lat = g["lat"].iloc[0]
        lon = g["lon"].iloc[0]

        # time series for this pixel
        s = (
            g.set_index("time_utc")["MSG_Wm2"]
            .sort_index()
        )


        # hourly irradiation (Wh/m²), right-closed like before
        hourly = s.resample("1h", label="right", closed="right").apply(_hour_integral_with_edges)

        hourly_blocks.append(pd.DataFrame({
            "time_utc": hourly.index,
            "MSG_hourly_Whm2": hourly.values,
            "pixel_id": pid,
            "lat": lat,
            "lon": lon,
        }))

    df_hourly = (
        pd.concat(hourly_blocks, ignore_index=True)
        .sort_values(["pixel_id", "time_utc"])     # <-- pixel 0 hours first, then 1, etc.
        .reset_index(drop=True)
    )


    df_hourly["date"] = df_hourly["time_utc"].dt.date

    # Per-pixel daily sums (Wh/m²)
    df_daily = (
        df_hourly.groupby(["date", "pixel_id", "lat", "lon"], as_index=False)["MSG_hourly_Whm2"]
                .sum()
                .rename(columns={"MSG_hourly_Whm2": "MSG_daily_Whm2"})
    )

    # Save
    out_path = Path(out_hourly_csv) 
    out_path.parent.mkdir(parents=True, exist_ok=True) 
    df_hourly.to_csv(out_hourly_csv)
    # df_hourly.to_csv(out_hourly_csv or str(day_folder / "msg_hourly_sen_v2.2.csv"), index=False)
    out_path = Path(out_daily_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True) 
    df_daily.to_csv(out_daily_csv)
    # df_daily.to_csv(out_daily_csv  or str(day_folder / "msg_daily_sen_v2.2.csv"), index=False)

    total = df_daily["MSG_daily_Whm2"].sum()
    print(f"[MSG] Pixels: {df_daily['pixel_id'].nunique()}  | Rows: {df_daily.shape[0]}  | Total across all pixels: {total:.0f} Wh/m²")

PATH_SMALL_DAYS = r"" # path to where the GHI calculations for days lower than 10 are (e.g. dev/data/Eindhoven/2025-05-0)
PATH_BIG_DAYS = r"" # path to where the GHI calculations for days bigger than 9 ared (e.g. dev/data/Eindhoven/2025-05)
SAVE_PATH = r"" # path to where the results will be saved
scn = Scene(filenames=[r"R:/dev/data/Eindhoven/2025-05-05/MSG3-SEVI-MSG15-0100-NA-20250505131243.250000000Z-NA_130010.nat"], reader="seviri_l1b_native")
scn.load(['VIS006', 'VIS008', 'IR_016'], calibration='reflectance')
w = build_fraction_mask(scn['VIS006'].attrs['area'], "wijkenbuurten_2024_v1.gpkg", "gemeenten", "gemeentecode", "GM0772") 
ind = 1
while ind < 32:
    if ind < 10:
        process_day(day_folder=PATH_SMALL_DAYS, mask=w, out_daily_csv=f".csv", out_hourly_csv=f"{SAVE_PATH}/hourly_2025-05-0{ind}.csv")
    else:
        process_day(day_folder=PATH_BIG_DAYS, mask=w, out_daily_csv=f"{SAVE_PATH}/daily_2025-05-{ind}.csv", out_hourly_csv=f"{SAVE_PATH}/hourly_2025-05-{ind}.csv")
    ind += 1

# process_day(day_folder=f"", mask=None)