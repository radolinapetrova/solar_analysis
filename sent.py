from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, List, Dict, Any, Tuple, Union
from functools import lru_cache
import os, pathlib, calendar, json, requests
from datetime import datetime
import rasterio
from rasterio import windows
from rasterio.mask import mask as rio_mask
from rasterio.warp import transform_geom
from shapely.geometry import mapping
from shapely.geometry import shape, mapping, box
from pystac_client import Client
import planetary_computer as pc
from tqdm import tqdm
from zoneinfo import ZoneInfo
import csv

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
S2_COLLECTION = "sentinel-2-l2a"
DEFAULT_ASSETS = ("B03", "B04", "B08", "SCL", "AOT")


@dataclass(frozen=True)
class S2ItemInfo:
    id: str
    datetime_utc: datetime
    mgrs_tile: str | None
    cloud_cover: float | None
    assets: Dict[str, str]  # asset_key -> signed href


@lru_cache(maxsize=1)
def _stac_client() -> Client:
    return Client.open(STAC_URL)

def _utc_range_for_local_month(year: int, month: int, tz: str = "Europe/Amsterdam") -> str:
    """
    Return a half-open UTC interval [start_utc, end_utc) corresponding to
    the whole month in the given *local* timezone.
    Handles DST transitions correctly.
    """
    z_local = ZoneInfo(tz)
    z_utc = ZoneInfo("UTC")
    if month == 12:
        start_local = datetime(year, 12, 1, 0, 0, 0, tzinfo=z_local)
        end_local   = datetime(year + 1, 1, 1, 0, 0, 0, tzinfo=z_local)
    else:
        start_local = datetime(year, month, 1, 0, 0, 0, tzinfo=z_local)
        end_local   = datetime(year, month + 1, 1, 0, 0, 0, tzinfo=z_local)

    start_utc = start_local.astimezone(z_utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    end_utc   = end_local.astimezone(z_utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"{start_utc}/{end_utc}"


def search_s2_month(
    geom,
    year: int,
    month: int,
    max_cloud_cover: int = 100,
    assets: Iterable[str] = ("B04", "SCL"),
) -> List[S2ItemInfo]:
    """
    Search for Sentinel-2 L2A items over AOI and month, return signed asset URLs for chosen assets.
    """
    # time_range = _utc_range_for_local_month(year, month, tz="Europe/Amsterdam")
    z_local = ZoneInfo("Europe/Amsterdam")
    z_utc = ZoneInfo("UTC")
    start_local = datetime(2025, 3, 1, 0, 0, 0, tzinfo=z_local)
    end_local   = datetime(2025, 7 + 1, 1, 0, 0, 0, tzinfo=z_local)

    start_utc = start_local.astimezone(z_utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    end_utc   = end_local.astimezone(z_utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    time_range = f"{start_utc}/{end_utc}"

    client = _stac_client()
    minx, miny, maxx, maxy = geom.bounds

    fields = {
        "include": [
            "type", "stac_version", "stac_extensions",
            "id", "geometry",
            "properties.datetime",
            "properties.eo:cloud_cover",
            "properties.s2:mgrs_tile",
        ] + [f"assets.{a}" for a in assets],
    }

    search = client.search(
        collections=[S2_COLLECTION],
        intersects=mapping(geom),      # precise server-side polygon filter
        datetime=time_range,
        limit=250,
        fields=fields,
        query={"eo:cloud_cover": {"lte": max_cloud_cover}},
    )
    items = list(search.get_items())


    results: List[S2ItemInfo] = []
    for it in items:
        it = pc.sign(it)  # required on Planetary Computer
        hrefs = {a: it.assets[a].href for a in assets if a in it.assets}
        results.append(S2ItemInfo(
            id=it.id,
            datetime_utc=it.datetime,
            mgrs_tile=it.properties.get("s2:mgrs_tile") or it.properties.get("mgrs:tile"),
            cloud_cover=it.properties.get("eo:cloud_cover"),
            assets=hrefs,
        ))
    with open("s2_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "product_id"])  # headers
        
        for item in results:
            writer.writerow([item.datetime_utc.isoformat(), item.id, item.mgrs_tile])
    
    return results


def _download(url: str, out_path: str, chunk_mb: int = 8):
    # Esnures the destination folder exists
    pathlib.Path(os.path.dirname(out_path)).mkdir(parents=True, exist_ok=True)
    # GET request with with enabled streaming to prevent RAM overloading
    with requests.get(url, stream=True, timeout=180) as r:
        # Throwing an error if the status is not successul
        r.raise_for_status()
        # Opening of the output path for binary writing
        with open(out_path, "wb") as f:
            # Reading the response pieces in chunks
            for chunk in r.iter_content(chunk_size=chunk_mb * 1024 * 1024):
                if chunk:
                    f.write(chunk)


def download_s2_month(
    geom,
    year: int,
    month: int,
    out_dir: str,
    assets: Iterable[str] = DEFAULT_ASSETS,
    max_cloud_cover: int = 100
) -> List[Dict[str, Any]]:
    """
    Search and download S2 L2A assets (COG GeoTIFFs) for the month over AOI.
    Returns a manifest list with local file paths and metadata.

    Folder layout:
      {out_dir}/{MGRS_TILE or unknown}/{YYYYMMDDTHHMMSS}/{item_id}_{ASSET}.tif
    """
    found = search_s2_month(geom, year, month, max_cloud_cover=max_cloud_cover, assets=assets)
    manifest: List[Dict[str, Any]] = []

    print(f"Found {len(found)} items for {year}-{month:02d} over AOI (cloud_cover <= {max_cloud_cover}).")

    for info in tqdm(found, desc="Downloading", unit="item"):
        dt = info.datetime_utc.astimezone(ZoneInfo("Europe/Amsterdam"))
        tile = info.mgrs_tile or "unknown"
        stamp = dt.strftime("%Y%m%dT%H%M%S")  # local time stamp
        base = os.path.join(out_dir, tile, stamp)

        entry = {
            "id": info.id,
            "datetime_utc": info.datetime_utc.isoformat(),
            "mgrs_tile": info.mgrs_tile,
            "cloud_cover": info.cloud_cover,
            "files": {}
        }

        for a, href in info.assets.items():
            fname = f"{info.id}_{a}.tif"
            fpath = os.path.join(base, fname)
            entry["files"][a] = fpath
            if not os.path.exists(fpath):
                try:
                    _download(href, fpath)
                except Exception as e:
                    print(f"Warning: failed to download {info.id} {a}: {e}")

        manifest.append(entry)


    return manifest
