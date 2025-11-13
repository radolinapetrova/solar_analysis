import os, glob, numpy as np, xarray as xr, rioxarray as rxr
from datetime import datetime
from rasterio.transform import from_bounds
from scipy.ndimage import binary_dilation
from rasterio.enums import Resampling
from satpy import Scene
from rasterio.crs import CRS
from pyproj import Transformer
from pathlib import Path
import os, glob
from datetime import datetime
import xarray as xr
import numpy as np
from pathlib import Path
from typing import Optional
import rioxarray as rxr
import rasterio as rio
from shapely.ops import unary_union
import geopandas as gpd


# ---- config (you can tweak) ----
CLEAR_S2 = (4, 5, 6, 7)   # SCL classes to KEEP (veg, bare, water, unclassified)
BUFFER_PIX  = 0             # dilate cloudy/shadow area by N pixels (safety)
SCALE       = 1/10000.0     # L2A reflectance scale → [0..1]
RESAMPLING  = Resampling.average      # reprojection resampling: "average" or "bilinear"
CLEAR_FRAC_THR = 0.20


def make_msg_template(area):
    height, width = area.shape
    minx, miny, maxx, maxy = area.area_extent
    left, right = (min(minx, maxx), max(minx, maxx))
    bottom, top = (min(miny, maxy), max(miny, maxy))

    da = xr.DataArray(np.zeros((height, width), dtype="float32"), dims=("y", "x"), name="template")
    da = da.rio.write_crs(area.crs.to_wkt(), inplace=True)
    da = da.rio.write_transform(from_bounds(left, bottom, right, top, width, height), inplace=True)
    return da

def build_fraction_mask(area,
                        gpkg_path: str,
                        layer: str,
                        filter_col: str,
                        filter_val) -> xr.DataArray:
    """
    Returns an xr.DataArray 'w' with shape == template (y,x), containing
    the fraction [0..1] of each MSG pixel that lies inside the municipality.
    """
    # 1) load polygon and project to template CRS
    gdf = gpd.read_file(gpkg_path, layer=layer)
    roi = gdf[gdf[filter_col] == filter_val]
    if roi.empty:
        raise ValueError(f"No feature where {filter_col}={filter_val}")
    template = make_msg_template(area)
    roi = roi.to_crs(template.rio.crs)
    geom = unary_union(roi.geometry.values)

    # 2) convenience
    H, W = template.shape
    T = template.rio.transform()   # affine
    dx, dy = T.a, T.e              # dy is usually negative
    dx_abs, dy_abs = abs(dx), abs(dy)
    cell_area = dx_abs * dy_abs

    # 3) iterate pixels (2x8 is tiny, so shapely per cell is fine)
    w = np.zeros((H, W), dtype="float32")
    for i in range(H):
        for j in range(W):
            # upper-left corner of pixel (col=j, row=i)
            x0, y0 = T * (j, i)
            # build cell polygon (normalize bounds for negative dy)
            left   = x0
            right  = x0 + dx
            top    = y0
            bottom = y0 + dy
            xmin, xmax = (min(left, right), max(left, right))
            ymin, ymax = (min(bottom, top), max(bottom, top))
            from shapely.geometry import box
            cell = box(xmin, ymin, xmax, ymax)

            inter = cell.intersection(geom)
            if not inter.is_empty:
                w[i, j] = inter.area / cell_area
    
    return xr.DataArray(
        w, dims=template.dims,
        coords={template.dims[0]: template[template.dims[0]],
                template.dims[1]: template[template.dims[1]]},
        name="muni_fraction",
        attrs={"long_name": "Area fraction of MSG pixel inside Eindhoven", "units": "1"},
    )

def _reproject_to_msg_match(da, template, resampling=Resampling.average, num_threads=4):
    with rio.Env(GDAL_NUM_THREADS="ALL_CPUS"):
        out = da.rio.reproject_match(template, resampling=resampling, num_threads=num_threads)
    tdims = template.dims
    if out.dims != tdims:
        out = out.rename({out.dims[0]: tdims[0], out.dims[1]: tdims[1]})
    out = out.assign_coords({tdims[0]: template.coords[tdims[0]].values,
                             tdims[1]: template.coords[tdims[1]].values})
    return out


def _bxx_and_clearfrac_to_msg(bxx_path: str, scl_path: str, template: xr.DataArray):
    """Return (band_msg, clear_fraction_msg) on the MSG grid."""
    b = rxr.open_rasterio(bxx_path, masked=True, chunks={"y": 2048, "x": 2048}).squeeze()
    s = rxr.open_rasterio(scl_path,  masked=True, chunks={"y": 2048, "x": 2048}).squeeze()

    if s.rio.crs != b.rio.crs:
        s = s.rio.reproject(b.rio.crs, resampling=Resampling.nearest)
    s = s.rio.reproject_match(b, resampling=Resampling.nearest).fillna(0).astype("uint16")

    clear_bool  = xr.apply_ufunc(lambda a: np.isin(a, CLEAR_S2), s,
                                 dask="parallelized", vectorize=False, output_dtypes=[bool])
    clear_float = clear_bool.astype("float32")

    band_msg   = _reproject_to_msg_match((b * SCALE).clip(0, 1), template, resampling=Resampling.average)
    cfrac_msg  = _reproject_to_msg_match(clear_float,            template, resampling=Resampling.average)
    return band_msg, cfrac_msg

def build_monthly_rho_cs(download_root: str,
                         year: int,
                         month: int,
                         template: xr.DataArray,
                         vis006_sample: Optional[xr.DataArray] = None,
                         do_calibrate: bool = True,
                         use_two_bucket: bool = False,
                         aot_threshold: Optional[float] = 0.4,
                         out_path: Optional[str] = None) -> xr.Dataset:
    """
    Build monthly P10 rho_cs on the MSG grid from Sentinel-2 B03 (+SCL).
    Implements Change #1: NO dilation at S2 resolution; reproject first, then dilate on MSG grid.

    Optional:
      - vis006_sample + do_calibrate: simple global α–β to align S2→VIS006 scale.
      - use_two_bucket: quick veg/non-veg split for separate α–β fits (needs B08).
      - aot_threshold: drop very hazy pixels (AOT > threshold) on S2 grid before reproject.
    """
    # default output path
    out_dir = r"R:\dev\data\Eindhoven\outputs"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out_path = out_path or os.path.join(out_dir, f"rho_cs_msg_{year:04d}{month:02d}.nc")

    # quick skip if exists
    if os.path.exists(out_path):
        print(f"[rho_cs] Exists → {out_path} (skip compute)")
        return xr.open_dataset(out_path)

    # discover B03/SCL (+ optional B08/AOT) per timestamp across all tiles
    by_time = {}
    for tile_dir in glob.glob(os.path.join(download_root, "*")):
        if not os.path.isdir(tile_dir):
            continue
        for time_dir in glob.glob(os.path.join(tile_dir, "*")):
            ts = os.path.basename(time_dir)
            b03 = glob.glob(os.path.join(time_dir, "*_B03.tif"))
            scl = glob.glob(os.path.join(time_dir, "*_SCL.tif"))
            b08 = glob.glob(os.path.join(time_dir, "*_B08.tif")) if use_two_bucket else []
            aot = glob.glob(os.path.join(time_dir, "*_AOT.tif")) if aot_threshold is not None else []
            if b03 and scl:
                by_time.setdefault(ts, []).append({
                    "b03": b03[0], "scl": scl[0],
                    "b08": (b08[0] if b08 else None),
                    "aot": (aot[0] if aot else None),
                })

    def _in_month(ts: str) -> bool:
        dt = datetime.strptime(ts, "%Y%m%dT%H%M%S")
        return (dt.year == year) and (dt.month == month)

    times = [ts for ts in sorted(by_time) if _in_month(ts)]
    print(f"[BUILD] month={year}-{month:02d} timestamps={len(times)}")
    for ts in times[:3]:  # sample first few
        print(f"[BUILD] sample ts={ts} tiles={len(by_time[ts])}")
    if not times:
        raise RuntimeError("No Sentinel-2 scenes for the requested month/year.")

    # per-timestamp → MSG grid
    reprojected = []
    ndvi_frames = []  # <- keep collecting if use_two_bucket=True

    for ts in times:
        per_tile = []
        per_tile_ndvi = []  # for two-bucket

        for rec in by_time[ts]:
            # --- B03 + clear fraction on MSG grid ---
            b03_msg, cfrac_msg = _bxx_and_clearfrac_to_msg(rec["b03"], rec["scl"], template)
            # basic stats BEFORE masking
            v_before = int(np.isfinite(b03_msg).sum().compute())
            cf_min = float(cfrac_msg.min().compute())
            cf_max = float(cfrac_msg.max().compute())
            cf_mean = float(cfrac_msg.mean().compute())
            print(f"[TILE] ts={ts} v_before={v_before} cfrac[min/mean/max]={cf_min:.2f}/{cf_mean:.2f}/{cf_max:.2f}")
            b03_msg = b03_msg.where(cfrac_msg >= CLEAR_FRAC_THR)
            v_after = int(np.isfinite(b03_msg).sum().compute())
            print(f"[TILE] ts={ts} v_after_mask={v_after} (thr={CLEAR_FRAC_THR})")
            


            # optional dilation (MSG grid)
            if BUFFER_PIX > 0:
                bad = xr.apply_ufunc(lambda a: binary_dilation(~np.isfinite(a), iterations=BUFFER_PIX),
                                    b03_msg, dask="parallelized", vectorize=False, output_dtypes=[bool])
                b03_msg = b03_msg.where(~bad)
                v_dil = int(np.isfinite(b03_msg).sum().compute())
                print(f"[TILE] ts={ts} v_after_dilate={v_dil} (iters={BUFFER_PIX})")

            per_tile.append(b03_msg)

            # --- NDVI frame (only if use_two_bucket and B08 present) ---
            if use_two_bucket and rec.get("b08"):
                b08_msg, cfrac8_msg = _bxx_and_clearfrac_to_msg(rec["b08"], rec["scl"], template)
                # use the same (or min) clear fraction to mask both bands consistently
                mask_both = (cfrac_msg >= CLEAR_FRAC_THR) & (cfrac8_msg >= CLEAR_FRAC_THR)
                b03c = b03_msg.where(mask_both)
                b08c = b08_msg.where(mask_both)


                ndvi = (b08c - b03c) / (b08c + b03c + 1e-6)
                per_tile_ndvi.append(ndvi)

        if not per_tile:
            continue

        # stitch tiles for this timestamp (median across overlaps)
        merged = (per_tile[0] if len(per_tile) == 1
                else xr.concat(per_tile, dim="stack", join="override").median("stack", skipna=True))
        v_ts = int(np.isfinite(merged).sum().compute())
        print(f"[TS] ts={ts} merged_valid={v_ts}")
        merged = merged.expand_dims(time=[np.datetime64(ts[:8])])
        reprojected.append(merged)

        if use_two_bucket and per_tile_ndvi:
            ndvi_merged = (per_tile_ndvi[0] if len(per_tile_ndvi) == 1
                        else xr.concat(per_tile_ndvi, dim="stack", join="override").median("stack", skipna=True))
            ndvi_frames.append(ndvi_merged.expand_dims(time=[np.datetime64(ts[:8])]))


    # monthly composites
    cube = xr.concat(reprojected, dim="time", join="override")
    any_valid = int((~np.isnan(cube)).any("time").sum().compute())
    all_valid = int((~np.isnan(cube)).all("time").sum().compute())
    print(f"[CUBE] pixels with >=1 valid ts: {any_valid} | with all valid ts: {all_valid}")
    rho_cs = cube.quantile(0.10, "time", skipna=True).rename("rho_cs").astype("float32")
    count  = xr.where(~np.isnan(cube), 1, 0).sum("time").astype("uint16").rename("count")

    # optional 2-bucket α–β calibration (veg vs non-veg)
    if do_calibrate and vis006_sample is not None:
        if use_two_bucket and ndvi_frames:
            ndvi_med = xr.concat(ndvi_frames, dim="time").median("time", skipna=True)
            veg = ndvi_med > 0.35
            # fit global linear on veg and non-veg separately
            def _fit_apply(base, mask):
                x = base.values.flatten(); y = vis006_sample.values.flatten()
                m = np.isfinite(x) & np.isfinite(y) & mask.values.flatten()
                if m.sum() < 200:  # fall back to global
                    return base
                a, b = np.polyfit(x[m], y[m], 1)
                return (a * base + b)
            r1 = _fit_apply(rho_cs, veg)
            r2 = _fit_apply(rho_cs, ~veg)
            rho_cs = xr.where(veg, r1, r2)
        else:
            # simple global α–β calibration
            x = rho_cs.values.flatten(); y = vis006_sample.values.flatten()
            m = np.isfinite(x) & np.isfinite(y)
            if m.sum() >= 200:
                a, b = np.polyfit(x[m], y[m], 1)
                rho_cs = (a * rho_cs + b)

    # VIS006-ish clamp
    rho_cs = rho_cs.clip(0.02, 0.08)

    ds = xr.Dataset({"rho_cs": rho_cs, "count": count})
    ds.to_netcdf(out_path, mode="w")
    print(f"[rho_cs] Saved {out_path} | shape={tuple(rho_cs.shape)} | count>=1: {int((count>0).sum())}")
    return ds