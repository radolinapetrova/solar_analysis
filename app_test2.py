import datetime
import json
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box as shp_box, mapping as shp_mapping

import streamlit as st
import folium
from streamlit_folium import st_folium
from pyogrio import read_dataframe

# -------------------- CONFIG --------------------
gpkg_path = "wijkenbuurten_2024_v1.gpkg"
municipalities_layer = "gemeenten"     # layer with municipalities
municipality_name = "gemeentenaam"     # column with municipality names
municipality_code = "gemeentecode"     # column with municipality codes

data_root = Path(r"") # path to where all the data is saved

# Path to KNMI validation results 
KNMI_RESULTS_ROOT = Path(r"") 

# -------------------- PAGE LAYOUT --------------------
st.set_page_config(layout="wide")
st.markdown("<h1 style='text-align: center;'>Solar Analysis</h1>", unsafe_allow_html=True)


# -------------------- HELPERS --------------------
@st.cache_data(show_spinner=False)
def load_municipalities(gpkg_path: str, layer: str, name_col: str, code_col: str):
    gdf_28992 = read_dataframe(gpkg_path, layer=layer)[[name_col, code_col, "geometry"]].copy()
    gdf_4326 = gdf_28992.to_crs(4326)
    gdf_4326[code_col] = gdf_4326[code_col].astype(str)
    if not gdf_4326[code_col].is_unique:
        gdf_4326 = gdf_4326.dissolve(by=code_col, aggfunc={name_col: "first"}, as_index=False)
    gdf_4326["geometry"] = gdf_4326.geometry.simplify(0.0007, preserve_topology=True)
    attributes = gdf_4326.drop(columns="geometry").copy()
    munic_json = gdf_4326.to_json()
    municipalities_dict = json.loads(munic_json)
    muni_index = {code: i for i, code in enumerate(gdf_4326[code_col].tolist())}
    return gdf_28992, attributes, munic_json, municipalities_dict, muni_index


def get_city_geom(gdf_28992, name_col, target_name: str):
    """Return municipality polygon in 28992 and 4326 by name."""
    row = gdf_28992.loc[gdf_28992[name_col].str.lower() == str(target_name).lower()]
    if row.empty:
        return None, None
    geom_28992 = row.iloc[0].geometry
    geom_4326 = gpd.GeoSeries([geom_28992], crs=28992).to_crs(4326).iloc[0]
    return geom_28992, geom_4326


def add_outside_mask(m: folium.Map, inside_poly_4326):
    """Shade everything outside the given polygon to focus attention."""
    world = shp_box(-180, -90, 180, 90)
    outside = world.difference(inside_poly_4326)
    geoms = []
    if outside.geom_type == "Polygon":
        geoms = [outside]
    elif outside.geom_type == "MultiPolygon":
        geoms = list(outside.geoms)
    if geoms:
        folium.GeoJson(
            data={
                "type": "FeatureCollection",
                "features": [{"type": "Feature", "geometry": shp_mapping(g)} for g in geoms]
            },
            style_function=lambda _ : {"fillColor": "#FFFFFF", "fillOpacity": 0.35, "color": None},
            control=False,
            zoom_on_click=False,
            interactive=False,
            name="Dim surroundings"
        ).add_to(m)


def build_csv_paths(base_dir: Path, municipality: str, date_obj: datetime.date):
    """
    Build hourly/daily CSV paths based on your folder structure:
    <base>/<municipality>/<YYYY-MM-DD>/msg_hourly_sen_v2.2.csv
    <base>/<municipality>/<YYYY-MM-DD>/msg_daily_sen_v2.2.csv
    """
    day_str = date_obj.strftime("%Y-%m-%d")
    subdir = base_dir / municipality / day_str
    hourly = subdir / "msg_hourly_sen_v2.2.csv"
    daily = subdir / "msg_daily_sen_v2.2.csv"
    return hourly, daily, subdir


def build_prediction_paths(base_dir: Path, municipality: str, date_obj: datetime.date):
    """
    Build RF/XGB prediction CSV paths:
    <base>/<municipality>/<YYYY-MM-DD>/hourly_RF.csv
    <base>/<municipality>/<YYYY-MM-DD>/hourly_XGB.csv
    <base>/<municipality>/<YYYY-MM-DD>/daily_RF.csv
    <base>/<municipality>/<YYYY-MM-DD>/daily_XGB.csv
    """
    day_str = date_obj.strftime("%Y-%m-%d")
    subdir = base_dir / municipality / day_str
    hourly_rf = subdir / "hourly_RF.csv"
    hourly_xgb = subdir / "hourly_XGB.csv"
    daily_rf = subdir / "daily_RF.csv"
    daily_xgb = subdir / "daily_XGB.csv"
    return hourly_rf, hourly_xgb, daily_rf, daily_xgb


@st.cache_data(show_spinner=False)
def load_hourly_csv(path: Path) -> pd.DataFrame:
    """CSV loader that caches by *file path*."""
    df = pd.read_csv(path)
    df = df.rename(columns={"lot": "lon", "lan": "lat"})
    if "time_utc" in df.columns:
        df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True, errors="coerce")
        df["date_utc"] = df["time_utc"].dt.date
        df["hour_utc"] = df["time_utc"].dt.hour
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    return df


@st.cache_data(show_spinner=False)
def load_daily_csv(path: Path) -> pd.DataFrame:
    """CSV loader that caches by *file path*."""
    df = pd.read_csv(path)
    df = df.rename(columns={"lot": "lon", "lan": "lat"})
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    return df


# -------------------- LOAD BASE DATA --------------------
gdf_28992, attributes, municipalities_json, municipalities, municipalities_index = load_municipalities(
    gpkg_path, municipalities_layer, municipality_name, municipality_code
)

# -------------------- SESSION STATE --------------------
st.session_state.setdefault("analysis_info", None)
st.session_state.setdefault("selected_municipality", None)
# Dialog controls defaults
st.session_state.setdefault("irr_view", "Daily sum (Wh/m²)")
st.session_state.setdefault("day_daily", None)
st.session_state.setdefault("day_hourly", None)
st.session_state.setdefault("hour_utc", 12)


# -------------------- DIALOG --------------------
@st.dialog("Analysis Details", width="large")
def analysis_dialog():
    from branca.colormap import linear
    import datetime as _dt

    info = st.session_state.analysis_info  # has start, end, municipality, etc.

    st.info(
        "**What is GHI?**  \n"
        "GHI stands for **Global Horizontal Irradiance**. It is the total amount of solar energy "
        "received by a horizontal surface from the sun, including both direct sunlight and "
        "scattered light.  \n\n"
        "In this app, GHI is shown as energy per area, measured in Wh/m² "
        "(watt-hours per square metre) for each hour or for a whole day."
    )


    # ---------- helpers ----------
    def clamp_date(d: datetime.date, lo: datetime.date, hi: datetime.date) -> datetime.date:
        if d < lo:
            return lo
        if d > hi:
            return hi
        return d

    def _ensure_date(df, col="date"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", dayfirst=True).dt.date
        return df

    def add_ghi_layer(
        m,
        gdf_tiles_with_vals,
        val_col,
        layer_name,
        caption,
        cmap_linear,
        show=True,
        add_labels=False,
        add_legend=False,   # only one legend to avoid clutter
    ):
        """Add a toggleable layer where polygons AND labels are tied to the same FeatureGroup."""
        if gdf_tiles_with_vals is None or gdf_tiles_with_vals.empty or val_col not in gdf_tiles_with_vals:
            return

        gdf_nonnull = gdf_tiles_with_vals[pd.notnull(gdf_tiles_with_vals[val_col])].copy()
        if gdf_nonnull.empty:
            return

        vmin = float(gdf_nonnull[val_col].min())
        vmax_raw = float(gdf_nonnull[val_col].max())
        vmax = vmax_raw if vmax_raw > vmin else vmin + 1e-9
        cmap = cmap_linear.scale(vmin, vmax)

        group = folium.FeatureGroup(name=layer_name, show=show, control=True)

        def _style_fn(feat):
            v = feat["properties"].get(val_col)
            color = cmap(v) if (v is not None and not np.isnan(v)) else "#808080"
            return {"fillColor": color, "color": "#222222", "weight": 0.7, "fillOpacity": 0.60}

        folium.GeoJson(
            data=json.loads(gdf_nonnull.to_json()),
            style_function=_style_fn,
            zoom_on_click=False,
            name=f"{layer_name} polygons",
            control=False,
            interactive=False,
        ).add_to(group)

        if add_labels:
            units = "Wh/m²"
            gdf_nonnull["__centroid"] = gdf_nonnull.geometry.centroid
            for _, r in gdf_nonnull.iterrows():
                v = r[val_col]
                folium.map.Marker(
                    [r["__centroid"].y, r["__centroid"].x],
                    icon=folium.DivIcon(
                        html=(
                            "<div style='font-size:11px; color:black; font-weight:600; text-align:center;'>"
                            f"{v:.0f}<span style='font-size:9px;'> {units}</span>"
                            "</div>"
                        )
                    ),
                ).add_to(group)

        group.add_to(m)

        if add_legend:
            cmap.caption = caption
            cmap.add_to(m)

    # dialog-local state bucket
    if "dialog_state" not in st.session_state:
        st.session_state["dialog_state"] = {}
    dlg = st.session_state["dialog_state"]

    # allow selecting up to end-of-week + 1 day (for predictions)
    max_selectable_date = info["end"] + _dt.timedelta(days=1)

    # ---------- controls ----------
    st.session_state["irr_view"] = st.selectbox(
        "Irradiance view (GHI, Wh/m²)",
        ["Daily sum (Wh/m²)", "Hourly (Wh/m²)"],
        index=0 if str(st.session_state.get("irr_view", "Daily")).lower().startswith("daily") else 1,
        key="irr_view_dialog",
    )

    # Initialize or clamp the saved dialog dates to the current period (start .. end+1)
    if "day_hourly" not in dlg:
        dlg["day_hourly"] = info["start"]
    else:
        dlg["day_hourly"] = clamp_date(dlg["day_hourly"], info["start"], max_selectable_date)

    if "day_daily" not in dlg:
        dlg["day_daily"] = info["start"]
    else:
        dlg["day_daily"] = clamp_date(dlg["day_daily"], info["start"], max_selectable_date)

    if "hour_utc" not in dlg:
        dlg["hour_utc"] = 12

    # Date pickers
    if st.session_state["irr_view"] == "Hourly (Wh/m²)":
        c1, c2 = st.columns([2, 1])
        with c1:
            dlg["day_hourly"] = st.date_input(
                "Day (inside selected period)",
                value=dlg["day_hourly"],
                min_value=info["start"],
                max_value=max_selectable_date,
                key="day_hourly_dialog",
            )
        selected_date = dlg["day_hourly"]
    else:
        dlg["day_daily"] = st.date_input(
            "Day for daily sum (inside selected period)",
            value=dlg["day_daily"],
            min_value=info["start"],
            max_value=max_selectable_date,
            key="day_daily_dialog",
        )
        selected_date = dlg["day_daily"]

    # ---------- resolve CSV paths for this selected_date ----------
    hourly_path, daily_path, data_subdir = build_csv_paths(data_root, info["municipality"], selected_date)
    hourly_rf_path, hourly_xgb_path, daily_rf_path, daily_xgb_path = build_prediction_paths(
        data_root, info["municipality"], selected_date
    )

    # ---------- load CSVs ----------
    hourly_df = daily_df = None
    hourly_rf_df = hourly_xgb_df = None
    daily_rf_df = daily_xgb_df = None

    if hourly_path.exists():
        try:
            hourly_df = load_hourly_csv(hourly_path)
        except Exception as e:
            st.warning(f"Could not read hourly CSV: {e}")

    if daily_path.exists():
        try:
            daily_df = load_daily_csv(daily_path)
        except Exception as e:
            st.warning(f"Could not read daily CSV: {e}")

    if hourly_rf_path.exists():
        try:
            hourly_rf_df = load_hourly_csv(hourly_rf_path)
        except Exception as e:
            st.warning(f"Could not read hourly RF CSV: {e}")

    if hourly_xgb_path.exists():
        try:
            hourly_xgb_df = load_hourly_csv(hourly_xgb_path)
        except Exception as e:
            st.warning(f"Could not read hourly XGB CSV: {e}")

    if daily_rf_path.exists():
        try:
            daily_rf_df = load_daily_csv(daily_rf_path)
        except Exception as e:
            st.warning(f"Could not read daily RF CSV: {e}")

    if daily_xgb_path.exists():
        try:
            daily_xgb_df = load_daily_csv(daily_xgb_path)
        except Exception as e:
            st.warning(f"Could not read daily XGB CSV: {e}")

    # ---------- Hour widget ----------
    if st.session_state["irr_view"].startswith("Hourly"):
        hours = []

        def extract_hours(df):
            if df is None or df.empty:
                return []
            dfh = df.copy()
            if "date_utc" in dfh.columns:
                date_series = dfh["date_utc"]
            else:
                dfh["date"] = pd.to_datetime(dfh["date"], errors="coerce", dayfirst=True).dt.date
                date_series = dfh["date"]
            if "hour_utc" in dfh.columns:
                hour_series = dfh["hour_utc"].astype("Int64")
            else:
                hour_series = pd.to_datetime(dfh["time_utc"], utc=True, errors="coerce").dt.hour.astype("Int64")
            mask = (date_series == selected_date)
            return sorted(hour_series[mask].dropna().astype(int).unique().tolist())

        # try MSG first, then RF, then XGB
        for df_source in [hourly_df, hourly_rf_df, hourly_xgb_df]:
            if not hours:
                hours = extract_hours(df_source)

        if hours:
            if dlg.get("hour_utc") not in hours:
                dlg["hour_utc"] = hours[0]
            dlg["hour_utc"] = st.selectbox(
                "Hour (UTC)",
                options=hours,
                index=hours.index(dlg["hour_utc"]),
                key="hour_utc_dialog",
            )
        else:
            st.info("No hourly records for this date in any dataset.")

    # ---------- municipality geometry ----------
    muni_name = info["municipality"]
    muni_28992, muni_4326 = get_city_geom(gdf_28992, municipality_name, muni_name)
    if muni_4326 is None:
        st.warning(f"Could not find polygon for '{muni_name}'.")
        return

    # ---------- map scaffold ----------
    m_modal = folium.Map(tiles="Esri.WorldImagery", zoom_start=12, width="100%", height="700px")
    minx, miny, maxx, maxy = muni_4326.bounds
    m_modal.fit_bounds([[miny, minx], [maxy, maxx]])

    add_outside_mask(m_modal, muni_4326)

    folium.GeoJson(
        data=json.loads(gpd.GeoSeries([muni_4326], crs=4326).to_json()),
        style_function=lambda _ : {"fillOpacity": 0.05, "weight": 3.0, "color": "#2962FF"},
        control=False,
        zoom_on_click=False,
        interactive=False,
        name="Municipality",
    ).add_to(m_modal)

    # ---------- load full grid, assign tile_idx, clip to municipality ----------
    grid_full = None
    grid_clipped = None
    try:
        grid_full = gpd.read_file("eindhoven_grid.gpkg", layer="ehv")
        if grid_full.crs != "EPSG:4326":
            grid_full = grid_full.to_crs(4326)
        grid_full = grid_full.reset_index(drop=True).copy()
        grid_full["tile_idx"] = grid_full.index  # stable tile id

        grid_clipped = gpd.clip(grid_full, gpd.GeoSeries([muni_4326], crs=4326))[["tile_idx", "geometry"]].copy()

        # yellow outlines
        folium.GeoJson(
            data=json.loads(grid_clipped.to_json()),
            style_function=lambda _: {"color": "yellow", "weight": 1.2, "fill": False, "fillOpacity": 0.0},
            name="MSG pixels (outline)",
            control=False,
            zoom_on_click=False,
            interactive=False,
        ).add_to(m_modal)
    except Exception as e:
        st.warning(f"Could not load/clip pixel grid: {e}")

    # ---------- GHI visualization (MSG + RF + XGB layers) ----------
    if grid_full is not None and grid_clipped is not None and (
        hourly_df is not None or daily_df is not None or
        hourly_rf_df is not None or hourly_xgb_df is not None or
        daily_rf_df is not None or daily_xgb_df is not None
    ):
        df_calc = pd.DataFrame()
        df_rf = pd.DataFrame()
        df_xgb = pd.DataFrame()
        calc_val_col = rf_val_col = xgb_val_col = None

        # ---- CURRENT (MSG) ----
        if st.session_state["irr_view"].startswith("Hourly") and hourly_df is not None:
            df = hourly_df.copy()
            df = _ensure_date(df, "date")
            if "date_utc" in df.columns:
                date_series = df["date_utc"]
            else:
                date_series = df["date"]
            if "hour_utc" in df.columns:
                hour_series = df["hour_utc"]
            else:
                hour_series = pd.to_datetime(df["time_utc"], utc=True, errors="coerce").dt.hour

            selected_hour = int(dlg.get("hour_utc", 12))
            mask_curr = (date_series == selected_date) & (hour_series == selected_hour)

            cols = [c for c in ["pixel_id", "lat", "lon", "MSG_hourly_Whm2"] if c in df.columns]
            df_calc = df.loc[mask_curr, cols].copy()
            calc_val_col = "MSG_hourly_Whm2" if "MSG_hourly_Whm2" in df_calc.columns else None

        elif st.session_state["irr_view"].startswith("Daily") and daily_df is not None:
            df = daily_df.copy()
            df = _ensure_date(df, "date")
            cols = [c for c in ["pixel_id", "lat", "lon", "MSG_daily_Whm2", "date"] if c in df.columns]
            df_calc = df.loc[df["date"] == selected_date, cols].copy()
            calc_val_col = "MSG_daily_Whm2" if "MSG_daily_Whm2" in df_calc.columns else None

        # ---- RF PREDICTIONS ----
        if st.session_state["irr_view"].startswith("Hourly") and hourly_rf_df is not None:
            # RF hourly: filter using time_utc directly
            df = hourly_rf_df.copy()
            df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True, errors="coerce")

            selected_hour = int(dlg.get("hour_utc", 12))
            mask_rf = (
                (df["time_utc"].dt.date == selected_date) &
                (df["time_utc"].dt.hour == selected_hour)
            )

            cols_rf = [c for c in ["pixel_id", "lat", "lon", "RF_hourly_Whm2"] if c in df.columns]
            df_rf = df.loc[mask_rf, cols_rf].copy()
            rf_val_col = "RF_hourly_Whm2" if "RF_hourly_Whm2" in df_rf.columns else None

        elif st.session_state["irr_view"].startswith("Daily") and daily_rf_df is not None:
            # RF daily: your file has 'date' (DD/MM/YYYY) + RF_hourly_Whm2 as daily total
            df = daily_rf_df.copy()

            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True).dt.date
                mask_rf = (df["date"] == selected_date)
            elif "time_utc" in df.columns:
                df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True, errors="coerce")
                mask_rf = (df["time_utc"].dt.date == selected_date)
            else:
                mask_rf = pd.Series(False, index=df.index)

            cols_rf = [
                c for c in ["pixel_id", "lat", "lon", "RF_daily_Whm2", "RF_hourly_Whm2"]
                if c in df.columns
            ]
            df_rf = df.loc[mask_rf, cols_rf].copy()

            if "RF_daily_Whm2" in df_rf.columns:
                rf_val_col = "RF_daily_Whm2"
            elif "RF_hourly_Whm2" in df_rf.columns:
                rf_val_col = "RF_hourly_Whm2"
            else:
                rf_val_col = None

        # ---- XGB PREDICTIONS ----
        if st.session_state["irr_view"].startswith("Hourly") and hourly_xgb_df is not None:
            df = hourly_xgb_df.copy()
            df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True, errors="coerce")

            selected_hour = int(dlg.get("hour_utc", 12))
            mask_xgb = (
                (df["time_utc"].dt.date == selected_date) &
                (df["time_utc"].dt.hour == selected_hour)
            )

            cols_xgb = [c for c in ["pixel_id", "lat", "lon", "XGB_hourly_Whm2"] if c in df.columns]
            df_xgb = df.loc[mask_xgb, cols_xgb].copy()
            xgb_val_col = "XGB_hourly_Whm2" if "XGB_hourly_Whm2" in df_xgb.columns else None

        elif st.session_state["irr_view"].startswith("Daily") and daily_xgb_df is not None:
            df = daily_xgb_df.copy()

            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True).dt.date
                mask_xgb = (df["date"] == selected_date)
            elif "time_utc" in df.columns:
                df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True, errors="coerce")
                mask_xgb = (df["time_utc"].dt.date == selected_date)
            else:
                mask_xgb = pd.Series(False, index=df.index)

            cols_xgb = [
                c for c in ["pixel_id", "lat", "lon", "XGB_daily_Whm2", "XGB_hourly_Whm2"]
                if c in df.columns
            ]
            df_xgb = df.loc[mask_xgb, cols_xgb].copy()

            if "XGB_daily_Whm2" in df_xgb.columns:
                xgb_val_col = "XGB_daily_Whm2"
            elif "XGB_hourly_Whm2" in df_xgb.columns:
                xgb_val_col = "XGB_hourly_Whm2"
            else:
                xgb_val_col = None

        # ---- spatial join helper ----
        def to_tiles(df_points, value_col):
            if df_points is None or df_points.empty or value_col is None:
                return None
            pts = gpd.GeoDataFrame(
                df_points.copy(),
                geometry=gpd.points_from_xy(df_points["lon"], df_points["lat"]),
                crs=4326,
            )
            tile_indexer = grid_full[["tile_idx", "geometry"]].copy()
            join = gpd.sjoin(
                pts[["pixel_id", value_col, "geometry"]],
                tile_indexer,
                how="inner",
                predicate="within",
            )
            return grid_clipped.merge(join[["tile_idx", "pixel_id", value_col]], on="tile_idx", how="left")

        # tiles for MSG (calculated)
        vis_calc = to_tiles(df_calc, calc_val_col)
        if vis_calc is not None:
            cap = "Hourly GHI (Wh/m²)" if calc_val_col == "MSG_hourly_Whm2" else "Daily GHI (Wh/m²)"
            add_ghi_layer(
                m_modal,
                vis_calc.rename(columns={calc_val_col: "ghi_calc"}),
                "ghi_calc",
                layer_name="GHI – Calculated (MSG)",
                caption=cap,
                cmap_linear=linear.YlOrRd_09,
                show=True,
                add_labels=True,
                add_legend=True,
            )
        else:
            if st.session_state["irr_view"].startswith("Hourly"):
                st.info("No MSG (calculated) hourly rows for the selected day/hour.")
            else:
                st.info("No MSG (calculated) daily rows for the selected day.")

        # tiles for RF
        vis_rf = to_tiles(df_rf, rf_val_col)
        if vis_rf is not None:
            cap_rf = "Hourly GHI RF (Wh/m²)" if rf_val_col and "hourly" in rf_val_col.lower() else "Daily GHI RF (Wh/m²)"
            add_ghi_layer(
                m_modal,
                vis_rf.rename(columns={rf_val_col: "ghi_rf"}),
                "ghi_rf",
                layer_name="GHI – RF prediction",
                caption=cap_rf,
                cmap_linear=linear.PuBuGn_09,
                show=False,
                add_labels=True,
                add_legend=False,
            )
        else:
            st.info("RF predictions: no data for the selected date/hour.")

        # tiles for XGB
        vis_xgb = to_tiles(df_xgb, xgb_val_col)
        if vis_xgb is not None:
            cap_xgb = "Hourly GHI XGB (Wh/m²)" if xgb_val_col and "hourly" in xgb_val_col.lower() else "Daily GHI XGB (Wh/m²)"
            add_ghi_layer(
                m_modal,
                vis_xgb.rename(columns={xgb_val_col: "ghi_xgb"}),
                "ghi_xgb",
                layer_name="GHI – XGB prediction",
                caption=cap_xgb,
                cmap_linear=linear.PuRd_09,
                show=False,
                add_labels=True,
                add_legend=False,
            )
        else:
            st.info("XGB predictions: no data for the selected date/hour.")

    # ---------- render map ----------
    folium.LayerControl(collapsed=False, position="topright").add_to(m_modal)
    st_folium(m_modal, height=700, use_container_width=True, key="modal_map_dialog", returned_objects=[])

    # ---------- KNMI vs MSG validation chart (daily view only) ----------
    if st.session_state["irr_view"].startswith("Daily"):
        import altair as alt

        # Files live in KNMI_RESULTS_ROOT with pattern:
        # validation_knmi370_MSG_smoothed_YYYY-MM-DD_sigma-1.0km.csv
        val_filename = f"validation_knmi370_MSG_smoothed_{selected_date:%Y-%m-%d}_sigma-1.0km.csv"
        val_path = KNMI_RESULTS_ROOT / val_filename

        if val_path.exists():
            val_df = pd.read_csv(val_path)

            if "time_utc" in val_df.columns:
                val_df["time_utc"] = pd.to_datetime(val_df["time_utc"], utc=True, errors="coerce")
                val_df = val_df.sort_values("time_utc")

            cols = [c for c in ["time_utc", "KNMI_Whm2", "MSG_smoothed_Whm2"] if c in val_df.columns]
            val_df = val_df[cols].dropna()

            if not val_df.empty:
                st.markdown("### Validation: KNMI GHI vs smoothed MSG GHI")

                val_melt = val_df.melt(
                    id_vars="time_utc",
                    value_vars=[c for c in ["KNMI_Whm2", "MSG_smoothed_Whm2"] if c in val_df.columns],
                    var_name="Source",
                    value_name="Irradiance_Whm2",
                )

                chart = (
                    alt.Chart(val_melt)
                    .mark_line()
                    .encode(
                        x=alt.X("time_utc:T", title="Time (UTC)"),
                        y=alt.Y("Irradiance_Whm2:Q", title="Irradiance (Wh/m²)"),
                        color=alt.Color("Source:N", title="Series"),
                        tooltip=[
                            alt.Tooltip("time_utc:T", title="Time"),
                            alt.Tooltip("Source:N", title="Series"),
                            alt.Tooltip("Irradiance_Whm2:Q", title="Wh/m²", format=".1f"),
                        ],
                    )
                    .properties(height=300)
                )

                st.altair_chart(chart, use_container_width=True)
            else:
                st.info("Validation file found but has no data to plot.")
        else:
            st.info("No KNMI/MSG validation file found for this date.")

    st.button("Close", on_click=lambda: None)


# -------------------- LAYOUT --------------------
col1, col2 = st.columns([1, 3])

# -------------------- LEFT PANEL --------------------
with col1:
    st.subheader("Select Municipality")
    opts = attributes.sort_values(municipality_name).to_dict("records")
    selected_muni = st.selectbox(
        "Municipality (code – name)",
        opts,
        format_func=lambda r: f"{r[municipality_code]} – {r[municipality_name]}",
        key="select_muni"
    )
    st.session_state["selected_municipality"] = {
        "code": selected_muni[municipality_code],
        "name": selected_muni[municipality_name],
    }

    with st.form("controls", clear_on_submit=False):
        st.subheader("Select a Week")
        date = st.date_input(
            "Start date",
            value=datetime.datetime.now(ZoneInfo("Europe/Amsterdam")).date(),
            min_value=datetime.date(2020, 1, 1),
            max_value=datetime.datetime.now(ZoneInfo("Europe/Amsterdam")).date(),
            key="date"
        )
        start_date = date
        end_date = start_date + datetime.timedelta(days=6)
        st.write(f"Selected week: **{start_date.strftime('%d-%m-%Y')} to {end_date.strftime('%d-%m-%Y')}**")

        st.subheader("Select Type of Analysis")
        analysis_type = st.selectbox(
            "Analysis type",
            [
                "Solar Radiation Analysis/Prediction",
                "Solar Power Output Estimation",
                "Terrain & Land Surface Suitability",
            ],
            key="analysis_type"
        )

        submitted = st.form_submit_button("Analyze Selected Municipality")

# -------------------- RIGHT PANEL (MAP) --------------------
with col2:
    # Base NL map (no irradiance, no pixel layers)
    m = folium.Map(location=[52.1, 5.3], zoom_start=7, tiles="Esri.WorldImagery")

    folium.GeoJson(
        municipalities_json,
        name="Municipalities",
        style_function=lambda _ : {"fillOpacity": 0.05, "weight": 1.5, "color": "#FFD54F"},
        interactive=False,
        zoom_on_click=False,
        control=False,
    ).add_to(m)

    # Highlight selected municipality
    sel_info = st.session_state.get("selected_municipality")
    if sel_info is not None:
        sel_code = sel_info["code"]
        selected_mun_index = municipalities_index.get(sel_code)
        if selected_mun_index is not None:
            feature = municipalities["features"][selected_mun_index]
            folium.GeoJson(
                {"type": "FeatureCollection", "features": [feature]},
                name="Selected municipality",
                style_function=lambda _ : {"fillOpacity": 0.15, "weight": 4, "color": "#2962FF"},
                interactive=False,
            ).add_to(m)

    # If submitted, open the dialog (wide) with the focused municipality map
    if submitted:
        if st.session_state["day_daily"] is None:
            st.session_state["day_daily"] = start_date
        if st.session_state["day_hourly"] is None:
            st.session_state["day_hourly"] = start_date

        st.session_state.analysis_info = {
            "municipality": selected_muni[municipality_name],
            "code": selected_muni[municipality_code],
            "start": start_date,
            "end": end_date,
            "analysis_type": analysis_type,
        }
        analysis_dialog()

    st_folium(m, width=750, height=550, key="map", returned_objects=[])
