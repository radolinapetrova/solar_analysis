from satpy import Scene
import xarray as xr
import numpy as np
import pandas as pd
import pvlib
from xarray import apply_ufunc
import json
from sen2 import build_monthly_rho_cs, make_msg_template
from rasterio.crs import CRS
from pyproj import Transformer
import rioxarray as rxr
from rasterio.transform import from_bounds
import geopandas as gpd
from functools import lru_cache
from rasterio.features import rasterize
from rasterio.transform import Affine
from pyogrio import read_dataframe
from rasterio import open
from shapely.ops import unary_union
from shapely.geometry import box
import os


nat_file = r"R:/dev/data/Eindhoven/2025-05-05/MSG3-SEVI-MSG15-0100-NA-20250505131243.250000000Z-NA_130010.nat"

rho_cs_path = r"R:\dev\data\Eindhoven\outputs\rho_cs_msg_202505_0.2_thresh.nc"


def _load_rho_cs(path, ref_da, min_count, fallback, debug=True):
    ds  = xr.open_dataset(path)
    rho = ds["rho_cs"].astype("float32").clip(0, 1)

    yy, xx = ref_da.dims
    rho = rho.reset_coords(drop=True)
    if rho.dims != (yy, xx):
        rho = rho.rename({rho.dims[0]: yy, rho.dims[1]: xx}).transpose(yy, xx)
    rho = xr.DataArray(
        data=rho.data, dims=ref_da.dims,
        coords={yy: ref_da[yy], xx: ref_da[xx]},
        name="rho_cs",
    ).astype("float32").clip(0, 1)

    if hasattr(ref_da.data, "chunks") and ref_da.data.chunks is not None:
        ref_chunks = {d: tuple(int(c) for c in ch)
                      for d, ch in zip(ref_da.dims, ref_da.data.chunks)}
        rho = rho.chunk(ref_chunks)

    fallback_mask = None
    if "count" in ds:
        cnt = ds["count"].reset_coords(drop=True)
        if cnt.ndim == 3 and "band" in cnt.dims:
            cnt = cnt.isel(band=0)
        if cnt.dims != (yy, xx):
            cnt = cnt.rename({cnt.dims[0]: yy, cnt.dims[1]: xx}).transpose(yy, xx)
        cnt = xr.DataArray(
            data=cnt.data, dims=ref_da.dims,
            coords={yy: ref_da[yy], xx: ref_da[xx]},
            name="count",
        )
        if hasattr(ref_da.data, "chunks") and ref_da.data.chunks is not None:
            cnt = cnt.chunk(ref_chunks)

        fallback_mask = (cnt < min_count)
        rho = xr.where(~fallback_mask, rho, fallback)

        if debug:
            total = rho.size
            used_nc = int((~fallback_mask).sum().compute())
            used_fallback = total - used_nc
            pct_fallback = 100.0 * used_fallback / total
            print(
                f"[rho_cs] Loaded from: {path}\n"
                f"[rho_cs] min_count={min_count} | with data: {used_nc:,} px | "
                f"fallback: {used_fallback:,} px ({pct_fallback:.2f}%)"
            )
    else:
        if debug:
            print(f"[rho_cs] Loaded from: {path}\n"
                  f"[rho_cs] No 'count' in file → using file values everywhere (no fallback).")

    return rho

ALTITUDE_M = 25.0
CLEAR_SKY_REFLECTANCE = 0.05
BRIGHT_CLOUD_REFLECTANCE = 0.85
MIN_COUNT    = 2


def get_mean_ghi(nat_file, w):

    scn = Scene(filenames=[nat_file], reader="seviri_l1b_native")
    scn.load(['VIS006', 'VIS008', 'IR_016'], calibration='reflectance')
    area = scn['VIS006'].attrs['area']
    H, W = scn['VIS006'].shape

    vis006 = scn['VIS006']
    units = (vis006.attrs.get('units') or '').strip().lower()
    reflectance = (vis006/100.0 if units in ('%','percent','perc') else vis006).clip(0, 1)

    vis008 = scn['VIS008']
    u8 = (vis008.attrs.get('units') or '').strip().lower()
    vis008_refl = (vis008/100.0 if u8 in ('%','percent','perc') else vis008).clip(0, 1)

    ir016 = scn['IR_016']
    u16 = (ir016.attrs.get('units') or '').strip().lower()
    ir016_refl = (ir016/100.0 if u16 in ('%','percent','perc') else ir016).clip(0, 1)

    scn.load(['IR_108'], calibration='brightness_temperature')
    bt = scn['IR_108']

    lons, lats = area.get_lonlats()  # numpy arrays shaped like VIS006
    yy, xx = scn['VIS006'].dims
    lat_da = xr.DataArray(lats, dims=(yy, xx), name='latitude', attrs={'units': 'degrees_north'})
    lon_da = xr.DataArray(lons, dims=(yy, xx), name='longitude', attrs={'units': 'degrees_east'})

    tp = scn['VIS006'].attrs['time_parameters']
    obs_start = tp['observation_start_time'] 
    obs_end = tp['observation_end_time'] 
    mid = obs_start + (obs_end - obs_start)/2
    time = pd.DatetimeIndex([pd.Timestamp(mid).tz_localize("UTC")])

    if not os.path.exists(rho_cs_path):
        tmpl = make_msg_template(area, H, W)
        print("[TEMPLATE] VIS006 shape:", (H, W))
        print("[TEMPLATE] tmpl  shape :", tmpl.shape)
        print("[TEMPLATE] tmpl bounds:", tmpl.rio.bounds())
        print("[TEMPLATE] tmpl crs    :", tmpl.rio.crs)
        assert tmpl.shape == (H, W), "Template size must match VIS006!" 
        build_monthly_rho_cs(
            download_root=r"R:\dev\data\Eindhoven\Sentinel_05",
            year=2025, month=5,
            template=tmpl,
            vis006_sample=reflectance, 
            do_calibrate=True,
            use_two_bucket=True, 
            aot_threshold=0.4 
        )
    rho_cs = _load_rho_cs(rho_cs_path, scn['VIS006'], MIN_COUNT, CLEAR_SKY_REFLECTANCE)

    def _sza(lat, lon, ts): # accepts vectorized inputs and returns a DF where each row corresponds to one time–location combination
        sp = pvlib.solarposition.get_solarposition(ts, lat, lon)
        return np.asarray(sp['apparent_zenith'])

    sza = apply_ufunc(
        _sza, lat_da, lon_da,
        kwargs={'ts': time}, #passing the same time stamp for every pixel
        dask='parallelized', vectorize=True, output_dtypes=[float] # parallelized - splits image into chunks and computes them in parallel; vectorize=True -> esnures xarray loops over all pixels; 
    ).squeeze(drop=True) # removes dummy dimensions
    sza.name = 'solar_zenith_angle'
    sza.attrs.update({'units':'degree', 'long_name':'Apparent solar zenith angle'})

    cosZ = np.cos(np.deg2rad(sza))

    ndvis = (vis008_refl - reflectance) / (vis008_refl + reflectance + 1e-6)
    ndvis = ndvis.clip(0, 1).rename('ndvis')

    brcl_refl = BRIGHT_CLOUD_REFLECTANCE 

    month = pd.Timestamp(mid).month
    k = xr.where(ndvis > 0.35, 0.25, 0.10) + (0.05 if month in (11,12,1,2) else 0.0)
    rho_cs_eff = rho_cs * (1.0 + k*(1.0 - cosZ))    # increases when sun is lower
    clsky_refl = rho_cs_eff.clip(0.02, 0.08)

    # 4) Cloud index calculation with clipping stats
    eps = 1e-6 
    divider = (brcl_refl - clsky_refl).clip(min=eps) 
    n_raw = (reflectance - clsky_refl) / divider

    cloud_in = n_raw.clip(0, 1.2)
    cold = bt < 260
    cloud_in = xr.where(cold, 0.8, cloud_in)

    cloud_in.name = "cloud_index"
    cloud_in.attrs.update({
        "long_name": "Heliosat-2 cloud index (from VIS006)",
        "units": "1",
        "rho_cs": clsky_refl,
        "rho_max": brcl_refl,
        "source_band": "VIS006 reflectance (fraction)"
    })

    SZA_CUTOFF = 89.5  # a bit stricter than 90°
    day = sza < SZA_CUTOFF

    def _linke(lat, lon, ts):
        TL = pvlib.clearsky.lookup_linke_turbidity(ts, lat, lon)
        return np.asarray(TL)

    TL = apply_ufunc(
        _linke, lat_da, lon_da,
        kwargs={'ts': time},
        dask='parallelized', vectorize=True, output_dtypes=[float]
    ).squeeze(drop=True)
    TL.name = 'linke_turbidity'
    TL.attrs.update({'units':'1', 'long_name':'Linke turbidity (climatology)'})

    # 5) Constant altitude → pressure; airmass
    altitude_m = ALTITUDE_M  # example for Eindhoven
    pressure = pvlib.atmosphere.alt2pres(altitude_m) # calculated pressure based on the altitude
    rel_am   = pvlib.atmosphere.get_relative_airmass(sza)
    rel_am = xr.where(day, rel_am, np.nan)
    abs_am   = pvlib.atmosphere.get_absolute_airmass(rel_am, pressure=pressure)
    dni_extra = float(pvlib.irradiance.get_extra_radiation(time[0]))  # W/m^2

    # 6) Ineichen clear-sky GHI per pixel (W/m^2)
    def _ghi_clear(sza_deg, am_abs, tl): # making it a fucntion so we can call it on every pixel
        if (np.isnan(am_abs)) or (float(sza_deg) >= SZA_CUTOFF):
            return 0.0
        cs = pvlib.clearsky.ineichen(
            apparent_zenith=float(sza_deg),
            airmass_absolute=float(am_abs),
            linke_turbidity=float(tl),
            altitude=altitude_m,
            dni_extra=dni_extra,
        )
        return float(cs["ghi"])


    G_clear = apply_ufunc(
        _ghi_clear, sza, abs_am, TL,
        dask='parallelized', vectorize=True, output_dtypes=[float]
    ).rename('GHI_clear').astype('float32')
    
    G_clear.attrs.update({'units':'W m-2', 'long_name':'Clear-sky GHI (Ineichen)'})

    a0, a1, a2 = 0.046, 0.012, 0.004
    rho_cs_adapt = (a0 + a1*ndvis + a2*cosZ).clip(0.038, 0.055)
    rho_cs_adapt = rho_cs_adapt.rename('rho_cs_adapt')

    # # === ADDED: Recompute cloud index where near-clear to reduce false cloudiness over bright ground
    divider_adapt = (brcl_refl - rho_cs_adapt).clip(min=eps)
    n_raw_adapt = (reflectance - rho_cs_adapt) / divider_adapt

    # # blend rule: only adjust where originally near-clear (cloud_in < 0.2)
    w = xr.where(cloud_in < 0.2, 0.25, 0.0)

    cloud_in_adj = ((1 - w)*cloud_in + w*n_raw_adapt).clip(0, 1.2)  

    # === ADDED: IR_016 guard — if surface is likely (low IR_016, high NDVIs), reduce faint cloud index slightly
    surface_bright = (ir016_refl < 0.04) & (ndvis > 0.25) & (cloud_in_adj > 0)
    cloud_in_adj = xr.where(surface_bright, (cloud_in_adj - 0.02).clip(0, 1.2), cloud_in_adj)

    # === CHANGED: update cloud_in to the adjusted version (downstream CMF/GHI use this)
    cloud_in = cloud_in_adj

    #---------------------------------------------------------------- CLEAR SKY GHI CALCULATION ---------------------------------
    #----------------------------------------------------------------  GHI CALCULATION -----------------------------------------

    # Heliosat-2 piecewise mapping n -> CMF (Kc)
    def _h2_cmf(n):
        n_arr = np.asarray(n) # Ensuring n is a NumPy array
        Kc = np.full_like(n_arr, 0.05, dtype=float) # creating an array the same size as n_arr with the minimum CMF (0.05 defined by Heliosat-2) *a starting point                              
        Kc = np.where(n_arr < -0.2, 1.2, Kc) 
        mid1 = (n_arr >= -0.2) & (n_arr < 0.8)
        Kc = np.where(mid1, 1.0 - n_arr, Kc)
        mid2 = (n_arr >= 0.8) & (n_arr < 1.1)
        Kc = np.where(mid2, 2.0667 - 3.6667*n_arr + 1.6667*(n_arr**2), Kc)
        return Kc

    CMF = apply_ufunc(_h2_cmf, cloud_in, dask='parallelized', vectorize=True, output_dtypes=[float]).rename('CMF')
    CMF.attrs.update({'units':'1','long_name':'Heliosat-2 clear-sky index (Kc)'})

    GHI = (CMF * G_clear).astype('float32')
    GHI.name = 'GHI'
    GHI.attrs.update({'units':'W m-2','long_name':'All-sky GHI'})
    ghi_mean = float(GHI.mean().compute())
    GHI = GHI.assign_coords({
        "lat": lat_da.astype("float64"),
        "lon": lon_da.astype("float64"),
    })
 
    return GHI, pd.Timestamp(mid).tz_localize("UTC")
    

# get_mean_ghi(nat_file=nat_file)