from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, date, timedelta, timezone, time
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple
import csv

import pandas as pd
import pvlib
from dotenv import load_dotenv
from shapely.geometry.base import BaseGeometry
from shapely.geometry import mapping
from zoneinfo import ZoneInfo

from eumdac import DataStore, AccessToken, DataTailor
from collections import defaultdict, deque
from shapely.ops import unary_union
import geopandas as gpd
from eumdac.tailor_models import Chain
import time as tm
from eumdac.datatailor import DataTailorError
from pathlib import Path
import zipfile


MSG_COLLECTION_ID = "EO:EUM:DAT:MSG:HRSEVIRI"
MSG_CLOUDS_COLLECTION_ID="MSG:HRSEVIRI"
EU_TZ = "Europe/Amsterdam"

BANDS_3KM = ["channel_1", "channel_2", "channel_3", "channel_9"] 
"""
    "VIS006": "channel_1",
    "VIS008": "channel_2",
    "IR_016": "channel_3",
    "IR_108": "channel_9",
"""
BAND_HRV = ["hrv"] # separating the high resolution visible channel because of the different resolution 

@lru_cache(maxsize=1)
def _access_token() -> AccessToken:
    load_dotenv()
    key = os.getenv("EUMETSAT_API_KEY")
    secret = os.getenv("EUMETSAT_API_SECRET")
    return AccessToken((key, secret))

@lru_cache(maxsize=1)
def _datastore() -> DataStore:
    return DataStore(_access_token())

@lru_cache(maxsize=1)
def _datatailor() -> DataTailor:
    return DataTailor(_access_token())

@dataclass (frozen = True)
class MSGPick:
    product_id: str
    datetime_utc: datetime
    datetime_local: datetime
    product: any


def is_daytime(dt_utc, geom_4326: BaseGeometry) -> bool:
    """ Checking if the image is taken in the daytime or night time.
    If the sza is above 85°, then the function will return false and the image will not be downloaded """

    # Maximum sza beneath which the images get accepted
    sza_max_deg: float = 90.0
    ts = pd.Timestamp(dt_utc)
    # Ensuring the time data is in UTC
    ts = ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")

    # Get centroid of the selected area to check for the sza degrees
    c = geom_4326.centroid
    lat, lon = float(c.y), float(c.x)

    # Compute solar zenith angle at this time & location
    sza = pvlib.solarposition.get_solarposition([ts], lat, lon)["zenith"].iloc[0]

    return float(sza) < float(sza_max_deg)

# Creating a single polygon for the NL borders
@lru_cache(maxsize=1)
def load_nl_polygon(nl_geojson_path: str):
    nl_geojson = gpd.read_file(nl_geojson_path)
    gdf = nl_geojson.set_crs("EPSG:4326") if nl_geojson.crs is None else nl_geojson.to_crs("EPSG:4326")
    return unary_union(gdf.geometry)

## AVAILABLE IMAGE SEARCH
def msg_search_nl (
    nl_geojson_path: str,
    start_date: date,
    end_date: date,
) -> Dict[date, List[MSGPick]]:
    """Search MSG products over NL, keep only daylight scenes, group by local day."""

    # Converting the time range from the local time zone to UTC
    local_tz = ZoneInfo(EU_TZ)
    start_local = datetime.combine(start_date, time(0, 0)).replace(tzinfo=local_tz)
    end_local = datetime.combine(end_date + timedelta(days=1), time(0, 0), tzinfo=local_tz) # Setting the end date as 00:00 of the next Monday to make sure Sunday is not excluded from the search
    start_utc = start_local.astimezone(timezone.utc)
    end_utc = end_local.astimezone(timezone.utc)

    # Getting the bounds of NL for data search
    nl_poly = load_nl_polygon(nl_geojson_path)
    bbox = nl_poly.bounds

    store = _datastore()
    coll = store.get_collection(MSG_COLLECTION_ID)

    # Search by time + bbox
    items = list(coll.search(dtstart=start_utc, dtend=end_utc, bbox=bbox))

    # Assigning empty lists for non-existing keys (dates) in the dictionary
    img_by_day: Dict[date, List[MSGPick]] = defaultdict(list)
    # Filter available images to day & assign correct time zone
    for it in items:
        dt_utc = it.sensing_start

        # Checking the sza and continuing of the image is from the nigth
        if not is_daytime(dt_utc, nl_poly):
            continue
        # Converting the time zone of the item to the local one
        local_time = dt_utc.astimezone(local_tz) 

        img_by_day[local_time.date()].append(MSGPick(
            product_id=it._id,
            datetime_utc=dt_utc,
            datetime_local=local_time,
            product=it
        ))

    with open("msg_picks.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "id", "lon", "lat"])  # headers
        
        for date, picks in img_by_day.items():
            for p in picks:
                writer.writerow([date, p.product_id])

    return dict(img_by_day)







############################################## CROPPING AND DOWNLOADING ######################################################

# Setting the limit for simultaneous jobs (Data Tailor's limit)
MAX_CONCURRENT = 3
MAX_RESUBMITS = 1
attempts = defaultdict(int) # Number of resubmission attempts

def crop_jobs_by_day(img_by_day: dict, out_root: Path, muni):

    tailor = _datatailor() # Building the client for submitting and checking the status of customizations

    muni_name = str(muni["gemeentenaam"]) # Name of the selected municipality
    minx, miny, maxx, maxy = muni.geometry.bounds # Bounds of the selected municipality
    print(muni_name)
    print(f"minx, miny, maxx, maxy: {minx} & {miny} & {maxx} & {maxy}")

    # Creating a fodler with the municipality name
    muni_dir = out_root / muni_name
    muni_dir.mkdir(parents=True, exist_ok=True)

    # Getting each image's information and day & time they were taken
    q = deque()
    for day, picks in img_by_day.items():
        day_dir = out_root / muni_name / day.isoformat() 
        day_dir.mkdir(parents=True, exist_ok=True) # Creating a folder with the date
        for pick in picks:
            time_tag = pick.datetime_local.strftime("%H%M%S")
            target = day_dir / f"{pick.product_id}_{time_tag}.nat" # Adding the time stamp to the file name
            if target.exists(): # Checking if the file already exists
                continue
            q.append((pick, day_dir, time_tag))

    jobs = [] # List of all running jobs

    def submit_one():
        pick, day_dir, time_tag = q.popleft() # Removing the first job from the queue
        # Creating a customization chain for Data Tailor
        chain = Chain (
            product="HRSEVIRI",
            format="msgnative",        #"netcdf4", # The format of the files that will be downloaded
            roi={"NSWE": [maxy, miny, minx, maxx]}, # The bounds of the municipality
            filter={"bands": BANDS_3KM}, # The needed bands that will be downloaded
        )

        # --------------------------------------- Submission
        key = pick.product_id

        try:
            job = tailor.new_customisation(pick.product, chain)
        except DataTailorError as e:
            attempts[key] += 1
            if attempts[key] <= MAX_RESUBMITS:
                print(f"[REQUEUE] submit failed for {key} (attempt {attempts[key]}): {e}")
                # choose appendleft for immediate retry, or append for fairness
                q.appendleft((pick, day_dir, time_tag))
            else:
                print(f"[GIVEUP] submit failed for {key} after {attempts[key]} attempts: {e}")
            return
        # --------------------------------------- Submission
        
        job_uuid = str(job)
        print("submitted:", job_uuid, pick.product_id)
        jobs.append((job_uuid, pick.product_id, day_dir, time_tag)) # Adding the job to the list of currently running jobs

    try:
        # Looping while there are queued or still active jobs
        while q or jobs:
            # Removing jobs from the queue and submitting them if there are less than three concurrent active jobs 
            while q and len(jobs) < MAX_CONCURRENT:
                submit_one()

            progressed = False # Check for any changes of the statuses of running jobs
            finished_ids = [] # List for all the finished jobs (cropped to the RIO)
            to_download = [] # List for the jobs that need to be downloaded

            # Checking the status of currently running jobs
            for job_uuid, product_id, day_dir, time_tag in list(jobs):
                print("----------------------------------JOBS LIST------------------------------------------------")
                latest = tailor.get_customisation(job_uuid) # Getting the most recent job in the list
                st = getattr(latest, "status", None) # Getting its status

                if st in ("DONE", "COMPLETED"): # Checking if the job is completed
                    to_download.append((latest, product_id, day_dir, time_tag)) # Adding the objects and metadata to the list for downloading
                    finished_ids.append(job_uuid) # Adding the id of the finished job 
                    progressed = True # Declaring there is progress

                elif st in ("FAILED", "CANCELLED", "ERROR"):
                    reason = getattr(latest, "status_reason", None) or getattr(latest, "message", None) or "no details"
                    print(f"Job {job_uuid} ({product_id}) failed with status {st}: {reason}")
                    finished_ids.append(job_uuid) # Adding the job to the finished ones to prevent blocking space for new jobs
                    progressed = True # Declaring there is progress


            # Remove finished jobs
            if finished_ids:
                jobs = [job for job in jobs if job[0] not in finished_ids] # Removing the finished job from the list

            # Submitting replacements without waiting
            while q and len(jobs) < MAX_CONCURRENT:
                submit_one()

            # Checking for files that need to be downloaded
            for latest, product_id, day_dir, time_tag in to_download:
                target = day_dir / f"{product_id}_{time_tag}.nat" # Creating the file (produt id + time of acquisition)
                for fname in latest.outputs:
                    with latest.stream_output(fname) as stream, open(target, "wb") as fd:
                        fd.write(stream.read()) 
                    try:
                        latest.delete()
                    except Exception:
                        try:
                            _datatailor().delete_customisation(str(latest))
                        except Exception:
                            pass



            
            if jobs and not progressed: # Waiting if there areactive jobs but no updated statuses
                tm.sleep(1)
    finally:
        dt_cancel_pending_and_delete_finished()

############################################## CLEANING DATA TAILOR ######################################################
def dt_cancel_pending_and_delete_finished():
    """Cancel any non-finished Data Tailor jobs and delete finished ones."""
    dt = _datatailor()

    FINISHED = {"DONE", "COMPLETED", "FAILED", "CANCELLED", "ERROR"}

    # cancel anything not finished
    for c in dt.customisations:
        st = (getattr(c, "status", "") or "").upper()
        if st not in FINISHED:
            try:
                c.cancel()
                print('------------------------------1st try--------------------------------')
            except Exception:
                print('------------------------------1st exception--------------------------------')
                pass

    # delete everything finished/failed
    for c in dt.customisations:
        st = (getattr(c, "status", "") or "").upper()
        if st in FINISHED:
            try:
                print(f"Delete customisation {c} from {getattr(c, 'creation_time', 'n/a')}.")
                c.delete()
                print('------------------------------2nd 1st try--------------------------------')
            except Exception:
                print('------------------------------2nd 1st exception--------------------------------')
                pass



# def _save_dt_outputs(latest, dest_dir: Path) -> list[Path]:
#     """Save all files for a completed Data Tailor job to dest_dir.
#        If a .zip is returned, extract it and remove the zip."""
#     dest_dir.mkdir(parents=True, exist_ok=True)
#     saved_paths: list[Path] = []

#     for remote_name in latest.outputs:
#         local_name = Path(remote_name).name  # keep original filename
#         local_path = dest_dir / local_name

#         with latest.stream_output(remote_name) as stream, open(local_path, "wb") as fd:
#             fd.write(stream.read())
#         saved_paths.append(local_path)

#         # If the job returned a ZIP, extract it (DT sometimes does this for bundles)
#         if local_path.suffix.lower() == ".zip":
#             with zipfile.ZipFile(local_path, "r") as zf:
#                 zf.extractall(dest_dir)
#             local_path.unlink()  # remove the zip after extracting

#     return saved_paths
