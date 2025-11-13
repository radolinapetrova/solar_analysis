"""
Convert KNMI hourly global radiation Q (J/cm^2) to GHI (Wh/m^2)
and export one CSV per day following the provided template structure.

Input:
  - 'result (4).txt'  (KNMI station 370 Eindhoven, hourly series; lines with '#'
    are comments and ignored)

Output:
  - knmi_370_eindhoven_YYYY-MM-DD_hourly_whm2.csv  (one per day)
    Columns: time_utc, station_id, station_name, station_lat, station_lon, HH, Q, KNMI_Whm2, units, note
    Includes a final row: HH='TOTAL', KNMI_Whm2=<daily sum>, time_utc=''
"""

from pathlib import Path
import pandas as pd
import numpy as np
import os

INPUT_PATH = Path(r"") # where the KNMI data are saved
OUT_DIR = Path(r"") # where the results will be saved
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Station meta (from header of your file)
STATION_ID = 370
STATION_NAME = "Eindhoven"
STATION_LAT = 51.451
STATION_LON = 5.377

# Conversion: 1 J/cm^2 = 10,000 J/m^2; 1 Wh = 3600 J
JCM2_TO_WhM2 = 10000.0 / 3600.0  # 2.777777...

# --- Parse KNMI text file (skip comments) ---
records = []
with open(INPUT_PATH, "r", encoding="utf-8") as f:
    for line in f:
        s = line.strip()
        if not s or s.startswith("#"):  # skip comments/empty
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) != 4:
            continue
        try:
            stn = int(parts[0])
            ymd = parts[1]             # YYYYMMDD
            hh  = int(parts[2])        # 1..23 per KNMI
            q   = float(parts[3])      # J/cm^2 per hour
        except ValueError:
            continue
        records.append((stn, ymd, hh, q))

if not records:
    raise RuntimeError("No data rows found in the input file.")

df = pd.DataFrame(records, columns=["station_id","YYYYMMDD","HH","Q"])

# Build timestamps in UTC: HH=1..23 -> '01:00'..'23:00'
df["date"] = pd.to_datetime(df["YYYYMMDD"], format="%Y%m%d", utc=True)
df["time_utc"] = df.apply(lambda r: r["date"] + pd.Timedelta(hours=int(r["HH"])), axis=1)

# Compute GHI in Wh/m^2
df["KNMI_Whm2"] = df["Q"] * JCM2_TO_WhM2

# Add template columns
df["station_name"] = STATION_NAME
df["station_lat"]  = STATION_LAT
df["station_lon"]  = STATION_LON
df["units"]        = "Wh/m^2"
df["note"]         = "KNMI Q converted from J/cm^2 to Wh/m^2; hourly global horizontal irradiation per KNMI 'Q'."

# Order columns to match template
cols = [
    "time_utc","station_id","station_name","station_lat","station_lon",
    "HH","Q","KNMI_Whm2","units","note"
]
df = df[cols]

# --- Write one CSV per day + append a TOTAL row ---
for date_key, g in df.groupby(df["time_utc"].dt.date):
    g_sorted = g.sort_values("HH").copy()
    daily_total = g_sorted["KNMI_Whm2"].sum()

    # Final TOTAL row
    total_row = {
        "time_utc": "",  # leave blank (keeps template tidy)
        "station_id": STATION_ID,
        "station_name": STATION_NAME,
        "station_lat": STATION_LAT,
        "station_lon": STATION_LON,
        "HH": "TOTAL",
        "Q": np.nan,
        "KNMI_Whm2": daily_total,
        "units": "Wh/m^2",
        "note": f"DAILY TOTAL GHI (Wh/m^2) for {date_key}"
    }

    out_df = pd.concat([g_sorted, pd.DataFrame([total_row])], ignore_index=True)

    # Format time_utc exactly like the template: "YYYY-MM-DD HH:00:00+00:00"
    def fmt_time(x):
        if isinstance(x, pd.Timestamp):
            return x.strftime("%Y-%m-%d %H:00:00+00:00")
        return ""  # for the TOTAL row
    out_df["time_utc"] = out_df["time_utc"].apply(fmt_time)

    # Round the derived column (optional but matches typical CSV precision)
    out_df["KNMI_Whm2"] = out_df["KNMI_Whm2"].round(6)

    out_name = f"knmi_370_eindhoven_{date_key.strftime('%Y-%m-%d')}_hourly_whm2.csv"
    out_path = OUT_DIR / out_name
    if not os.path.exists(out_path):
        out_df.to_csv(out_path, index=False)

print("Done.")
