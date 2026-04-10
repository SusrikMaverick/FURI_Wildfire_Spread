# -*- coding: utf-8 -*-
"""
Research grade Python script to build a retrospective wildfire dataset for
next-day active-fire forecasting from Google Earth Engine on a normal
Linux / remote machine.

Task-definition note
--------------------
This script does NOT create true fire-perimeter spread labels.
It creates next-day MODIS active-fire / hotspot labels, which are used as a
retrospective spread proxy.

What is improved relative to the earlier dataset script
-------------------------------------------------------
1) Sample centering is based on a locally tracked, history-only MODIS fire
   component rather than a single centroid over all activity in the search box.
   This reduces contamination from nearby unrelated fires.
2) Tracking is adaptive: after the first good center is established, later
   windows search around the previously tracked center instead of always using
   the coarse MTBS anchor.
3) Ambiguous multi-fire search windows can be rejected using component-share
   thresholds, rather than being silently mixed together.
4) Additional history-derived context bands are computed locally from the
   observed fire history and saved as part of x_static.
5) Sample-quality filtering is strengthened to prefer well-observed,
   event-focused samples.
6) Labels and all derived context are built strictly from information available
   at or before day t. No future perimeter geometry is used in model inputs,
   labels, or centering.

Important remaining limitation
------------------------------
The retrospective event pool is still selected from MTBS, and MTBS-derived
anchor coordinates are used only for coarse incident acquisition. The model
itself is NOT given MTBS geometry, and final burn geometry is not used for
sample centering, masking, or labels.

Operational forecast interpretation
-----------------------------------
- Inputs are treated as end-of-day t observations.
- Targets are next-day (t+1) MODIS active-fire detections.

Recommended ML training rule
----------------------------
- Mask y_active loss using y_valid.
- Mask y_new loss using y_new_valid.
"""

# =========================
# 0) Imports
# =========================
"""
Expected environment packages:
    pip install earthengine-api pandas numpy tqdm pyproj

This script intentionally does not install packages at runtime.
"""

import hashlib
import importlib.metadata
import json
import math
import os
import time
from collections import deque
from datetime import date, datetime, timedelta, timezone
from typing import Dict, Iterable, List, Optional, Tuple

import ee
import numpy as np
import pandas as pd
from pyproj import Transformer
from tqdm.auto import tqdm

# =========================
# 1) Hard-coded config
# =========================
EE_PROJECT = "wildfire-469520"
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT_ROOT = os.path.join(PROJECT_ROOT, "dataset")

CFG = {
    "script_version": "research_grade_v6_tracked_component_dataset_remote_pc",
    "output_root": DEFAULT_OUTPUT_ROOT,
    "seed": 42,
    # 2003 is the first full year with both Terra and Aqua MODIS active-fire
    # products available together in Earth Engine.
    "years": list(range(2003, 2024)),
    "total_fires": 1680,
    "conus_bbox": [-124.9, 24.5, -66.8, 49.6],
    "crs": "EPSG:5070",
    "scale_m": 1000,
    "patch_px": 96,
    "history_days": 5,
    "active_window_days": 21,
    "min_active_pixels": 1,
    "initial_search_side_km": 192.0,
    "tracked_search_side_km": 128.0,
    "track_recency_gap_days": 3,
    "min_tracked_component_pixels": 2,
    "min_selected_component_weight_share": 0.55,
    "skip_ambiguous_multifire_samples": True,
    "min_recent_history_pixels_in_patch": 1,
    "min_label_valid_fraction": 0.70,
    "min_mean_history_fire_valid_fraction": 0.60,
    "min_mean_history_weather_valid_fraction": 1.00,
    "min_history_valid_fraction_for_context": 0.40,
    "max_retries": 3,
    "sleep_between_retries_sec": 3,
    "download_workload_tag": "wildfire_dataset_builder",
    "derived_recent_window_days": 2,
    "derived_density_kernel_px": 5,
    "distance_cap_km": 32.0,
    "datasets": {
        "mtbs": "USFS/GTAC/MTBS/burned_area_boundaries/v1",
        "dem": "USGS/SRTMGL1_003",
        "nlcd": "USGS/NLCD_RELEASES/2021_REL/NLCD",
        "gridmet": "IDAHO_EPSCOR/GRIDMET",
        "modis_terra": "MODIS/061/MOD14A1",
        "modis_aqua": "MODIS/061/MYD14A1",
    },
}

NLCD_EPOCHS = [2001, 2004, 2006, 2008, 2011, 2013, 2016, 2019, 2021]

# =========================
# 2) Band definitions
# =========================
BASE_STATIC_BANDS = [
    "elev_m",
    "slope_deg",
    "aspect_sin",
    "aspect_cos",
    "nlcd_landcover",
    "nlcd_impervious",
]

DERIVED_CONTEXT_BANDS = [
    "hist_fire_count",
    "hist_fire_recency",
    "days_since_last_fire",
    "dist_to_recent_fire_km",
    "recent_fire_density",
    "hist_fire_valid_fraction",
    "fire_trend_recent_minus_old",
]

STATIC_BANDS = BASE_STATIC_BANDS + DERIVED_CONTEXT_BANDS

GRIDMET_SOURCE_BANDS = [
    "tmmn",
    "tmmx",
    "rmin",
    "rmax",
    "pr",
    "vs",
    "th",
    "vpd",
    "erc",
    "fm100",
    "fm1000",
    "sph",
    "srad",
]

PER_LAG_BANDS = [
    "gm_tmmn",
    "gm_tmmx",
    "gm_rmin",
    "gm_rmax",
    "gm_pr",
    "gm_vs",
    "gm_th_sin",
    "gm_th_cos",
    "gm_vpd",
    "gm_erc",
    "gm_fm100",
    "gm_fm1000",
    "gm_sph",
    "gm_srad",
    "gm_valid",
    "fire_bin",
    "fire_valid",
]

LABEL_BANDS = ["y_active", "y_new", "y_valid", "y_new_valid"]
TIME_BANDS = ["doy_sin", "doy_cos"]

DYNAMIC_BANDS: List[str] = []
for lag in range(CFG["history_days"]):
    DYNAMIC_BANDS.extend([f"{b}_lag{lag}" for b in PER_LAG_BANDS])

DOWNLOAD_BANDS = BASE_STATIC_BANDS + DYNAMIC_BANDS + TIME_BANDS + LABEL_BANDS

SEARCH_HISTORY_BANDS: List[str] = []
for lag in range(CFG["history_days"]):
    SEARCH_HISTORY_BANDS.extend([f"fire_bin_lag{lag}", f"fire_valid_lag{lag}"])

np.random.seed(CFG["seed"])
OUT_ROOT = CFG["output_root"]
RAW_DIR = os.path.join(OUT_ROOT, "samples")
os.makedirs(RAW_DIR, exist_ok=True)

LL_TO_TARGET = Transformer.from_crs("EPSG:4326", CFG["crs"], always_xy=True)
TARGET_TO_LL = Transformer.from_crs(CFG["crs"], "EPSG:4326", always_xy=True)

# =========================
# 3) Logging + initialization
# =========================
def log(msg: str) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{stamp}] {msg}")


def initialize_earth_engine() -> None:
    try:
        ee.Initialize(project=EE_PROJECT)
        return
    except Exception as first_error:
        log(f"Earth Engine not initialized from existing credentials: {first_error}")
    ee.Authenticate()
    ee.Initialize(project=EE_PROJECT)


initialize_earth_engine()

# =========================
# 4) Utility functions
# =========================
def conus_geometry() -> ee.Geometry:
    return ee.Geometry.Rectangle(CFG["conus_bbox"], proj="EPSG:4326", geodesic=False)


def epoch_ms(y: int, m: int = 1, d: int = 1) -> int:
    return int(datetime(y, m, d, tzinfo=timezone.utc).timestamp() * 1000)


def parse_mtbs_ignition(ms: int) -> date:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).date()


def is_leap_year(y: int) -> bool:
    return (y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)


def day_of_year_sin_cos(d: date) -> Tuple[float, float]:
    days_in_year = 366.0 if is_leap_year(d.year) else 365.0
    doy = d.timetuple().tm_yday
    angle = 2.0 * math.pi * doy / days_in_year
    return math.sin(angle), math.cos(angle)


def patch_side_km() -> float:
    return (CFG["patch_px"] * CFG["scale_m"]) / 1000.0


def side_km_to_pixels(side_km: float) -> int:
    return max(1, int(round((side_km * 1000.0) / CFG["scale_m"])))


def roi_box_from_lonlat(lon: float, lat: float, side_km: float) -> Dict[str, float]:
    half_m = (side_km * 1000.0) / 2.0
    x, y = LL_TO_TARGET.transform(float(lon), float(lat))
    return {
        "xmin": x - half_m,
        "ymin": y - half_m,
        "xmax": x + half_m,
        "ymax": y + half_m,
    }


def roi_box_from_target_xy(x: float, y: float, side_km: float) -> Dict[str, float]:
    half_m = (side_km * 1000.0) / 2.0
    return {
        "xmin": x - half_m,
        "ymin": y - half_m,
        "xmax": x + half_m,
        "ymax": y + half_m,
    }


def ee_rectangle_from_box(box: Dict[str, float]) -> ee.Geometry:
    return ee.Geometry.Rectangle(
        [box["xmin"], box["ymin"], box["xmax"], box["ymax"]],
        proj=CFG["crs"],
        geodesic=False,
    )


def force_shape(arr: Optional[np.ndarray], h: int, w: int) -> Optional[np.ndarray]:
    if arr is None:
        return None
    if arr.ndim == 2:
        arr = arr[..., np.newaxis]
    out = np.full((h, w, arr.shape[2]), np.nan, dtype=arr.dtype)
    hh = min(h, arr.shape[0])
    ww = min(w, arr.shape[1])
    out[:hh, :ww, :] = arr[:hh, :ww, :]
    return out


def installed_package_versions() -> Dict[str, str]:
    pkgs = ["earthengine-api", "pandas", "numpy", "tqdm", "pyproj"]
    versions = {}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_found"
    return versions


def stable_json_hash(obj: object) -> str:
    dumped = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


def pixel_rc_to_target_xy(box: Dict[str, float], row: float, col: float) -> Tuple[float, float]:
    x = float(box["xmin"]) + (float(col) + 0.5) * float(CFG["scale_m"])
    y = float(box["ymax"]) - (float(row) + 0.5) * float(CFG["scale_m"])
    return x, y


def target_xy_to_pixel_rc(box: Dict[str, float], x: float, y: float, height: int, width: int) -> Tuple[float, float]:
    col = (float(x) - float(box["xmin"])) / float(CFG["scale_m"]) - 0.5
    row = (float(box["ymax"]) - float(y)) / float(CFG["scale_m"]) - 0.5
    row = min(max(row, 0.0), float(height - 1))
    col = min(max(col, 0.0), float(width - 1))
    return row, col


def safe_download_numpy(
    image: ee.Image,
    box: Dict[str, float],
    bands: List[str],
    retries: int = 3,
    width: Optional[int] = None,
    height: Optional[int] = None,
    scale_m: Optional[float] = None,
) -> np.ndarray:
    last_err = None
    width = int(width or CFG["patch_px"])
    height = int(height or CFG["patch_px"])
    scale_m = float(scale_m or CFG["scale_m"])
    for attempt in range(retries):
        try:
            payload = {
                "expression": image.select(bands),
                "fileFormat": "NUMPY_NDARRAY",
                "bandIds": bands,
                "workloadTag": CFG["download_workload_tag"],
                "grid": {
                    "dimensions": {"width": width, "height": height},
                    "affineTransform": {
                        "scaleX": scale_m,
                        "shearX": 0,
                        "translateX": box["xmin"],
                        "shearY": 0,
                        "scaleY": -scale_m,
                        "translateY": box["ymax"],
                    },
                    "crsCode": CFG["crs"],
                },
            }
            struct = ee.data.computePixels(payload)
            arr = np.dstack([np.asarray(struct[b]) for b in bands]).astype(np.float32)
            return arr
        except Exception as e:
            last_err = e
            log(f"Download attempt {attempt + 1}/{retries} failed: {e}")
            time.sleep(CFG["sleep_between_retries_sec"])
    raise last_err


def zeros_like(bands: Iterable[str]) -> ee.Image:
    bands = list(bands)
    return ee.Image.constant([0] * len(bands)).rename(bands).toFloat()


def nlcd_epoch_for_year(y: int) -> int:
    valid = [epoch for epoch in NLCD_EPOCHS if epoch <= y]
    if not valid:
        return NLCD_EPOCHS[0]
    return max(valid)


def resample_continuous(img: ee.Image) -> ee.Image:
    return img.toFloat().resample("bilinear")


def resample_categorical(img: ee.Image) -> ee.Image:
    return img.toFloat()


def constant_band(value: float, band_name: str) -> ee.Image:
    return ee.Image.constant(value).rename(band_name).toFloat()


def first_image_or_fallback(coll: ee.ImageCollection, fallback: ee.Image) -> ee.Image:
    return ee.Image(ee.Algorithms.If(coll.size().gt(0), coll.first(), fallback))


def safe_select(img: ee.Image, band_name: str, fallback_value: float = 0.0) -> ee.Image:
    fallback = constant_band(fallback_value, band_name)
    return ee.Image(
        ee.Algorithms.If(
            img.bandNames().contains(band_name),
            img.select(band_name),
            fallback,
        )
    ).rename(band_name).toFloat()


# =========================
# 5) Fire selection
# =========================
def select_mtbs_fires() -> pd.DataFrame:
    mtbs = (
        ee.FeatureCollection(CFG["datasets"]["mtbs"])
        .filterBounds(conus_geometry())
        .filter(ee.Filter.eq("Incid_Type", "Wildfire"))
        .filter(
            ee.Filter.notNull(
                ["Event_ID", "Ig_Date", "BurnBndAc", "BurnBndLat", "BurnBndLon"]
            )
        )
    )

    years = CFG["years"]
    total_fires = CFG["total_fires"]
    n_years = len(years)
    base_per_year = total_fires // n_years
    remainder = total_fires % n_years

    selected = []
    selected_ids = set()

    for i, year in enumerate(years):
        take_n = base_per_year + (1 if i < remainder else 0)
        year_fc = (
            mtbs.filter(ee.Filter.gte("Ig_Date", epoch_ms(year, 1, 1)))
            .filter(ee.Filter.lt("Ig_Date", epoch_ms(year + 1, 1, 1)))
            .randomColumn("rand", seed=CFG["seed"] + year)
            .sort("rand")
            .limit(take_n)
        )
        feats = year_fc.getInfo()["features"]
        for feat in feats:
            eid = feat["properties"].get("Event_ID")
            if eid not in selected_ids:
                selected.append(feat)
                selected_ids.add(eid)

    if len(selected) < total_fires:
        full_fc = (
            mtbs.filter(ee.Filter.gte("Ig_Date", epoch_ms(min(years), 1, 1)))
            .filter(ee.Filter.lt("Ig_Date", epoch_ms(max(years) + 1, 1, 1)))
            .randomColumn("rand", seed=CFG["seed"] + 9999)
            .sort("rand")
            .limit(total_fires * 4)
        )
        extra_feats = full_fc.getInfo()["features"]
        for feat in extra_feats:
            eid = feat["properties"].get("Event_ID")
            if eid not in selected_ids:
                selected.append(feat)
                selected_ids.add(eid)
                if len(selected) >= total_fires:
                    break

    rows = []
    for feat in selected[:total_fires]:
        p = feat["properties"]
        ig = parse_mtbs_ignition(int(p["Ig_Date"]))
        rows.append(
            {
                "event_id": p.get("Event_ID"),
                "fire_name": p.get("Incid_Name", "UNNAMED"),
                "ignition_date": str(ig),
                "year": int(ig.year),
                "nlcd_epoch": nlcd_epoch_for_year(int(ig.year)),
                "anchor_lat": float(p.get("BurnBndLat")),
                "anchor_lon": float(p.get("BurnBndLon")),
                "burn_acres": float(p.get("BurnBndAc", 0)),
                "geometry_geojson": feat["geometry"],
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(["year", "event_id"], ascending=[True, True]).reset_index(drop=True)
    return df


# =========================
# 6) Earth Engine feature builders
# =========================
def get_base_static_stack(ignition_year: int) -> ee.Image:
    dem = resample_continuous(
        ee.Image(CFG["datasets"]["dem"]).select("elevation").rename("elev_m")
    )
    terrain = ee.Terrain.products(dem)
    aspect_rad = terrain.select("aspect").multiply(math.pi / 180.0)

    nlcd_fallback = ee.Image.constant([0, 0]).rename(["landcover", "impervious"]).toFloat()
    nlcd = first_image_or_fallback(
        ee.ImageCollection(CFG["datasets"]["nlcd"])
        .filterDate("2000-01-01", f"{ignition_year + 1}-01-01")
        .sort("system:time_start", False),
        nlcd_fallback,
    )

    nlcd_landcover = resample_categorical(safe_select(nlcd, "landcover")).rename("nlcd_landcover")
    nlcd_impervious = resample_continuous(safe_select(nlcd, "impervious")).rename("nlcd_impervious")

    base_static = ee.Image.cat(
        [
            dem,
            resample_continuous(terrain.select("slope")).rename("slope_deg"),
            resample_continuous(aspect_rad.sin()).rename("aspect_sin"),
            resample_continuous(aspect_rad.cos()).rename("aspect_cos"),
            nlcd_landcover,
            nlcd_impervious,
        ]
    )
    return base_static.select(BASE_STATIC_BANDS).toFloat().unmask(0)


def gridmet_day(day_ee: ee.Date) -> ee.Image:
    coll = ee.ImageCollection(CFG["datasets"]["gridmet"]).filterDate(day_ee, day_ee.advance(1, "day"))
    has_img = coll.size().gt(0)
    src = ee.Image(ee.Algorithms.If(has_img, coll.first(), zeros_like(GRIDMET_SOURCE_BANDS)))
    src = resample_continuous(src.select(GRIDMET_SOURCE_BANDS)).toFloat()

    th_rad = src.select("th").multiply(math.pi / 180.0)
    gm_valid = ee.Image(
        ee.Algorithms.If(has_img, ee.Image.constant(1), ee.Image.constant(0))
    ).rename("gm_valid").toFloat()

    out = ee.Image.cat(
        [
            src.select("tmmn").rename("gm_tmmn"),
            src.select("tmmx").rename("gm_tmmx"),
            src.select("rmin").rename("gm_rmin"),
            src.select("rmax").rename("gm_rmax"),
            src.select("pr").rename("gm_pr"),
            src.select("vs").rename("gm_vs"),
            th_rad.sin().rename("gm_th_sin"),
            th_rad.cos().rename("gm_th_cos"),
            src.select("vpd").rename("gm_vpd"),
            src.select("erc").rename("gm_erc"),
            src.select("fm100").rename("gm_fm100"),
            src.select("fm1000").rename("gm_fm1000"),
            src.select("sph").rename("gm_sph"),
            src.select("srad").rename("gm_srad"),
            gm_valid,
        ]
    )
    return out.select(PER_LAG_BANDS[:-2]).toFloat().unmask(0)


def single_modis_fire(collection_id: str, day_ee: ee.Date) -> ee.Image:
    coll = ee.ImageCollection(collection_id).filterDate(day_ee, day_ee.advance(1, "day"))
    has_img = coll.size().gt(0)
    firemask = ee.Image(
        ee.Algorithms.If(
            has_img,
            ee.Image(coll.first()).select("FireMask"),
            ee.Image.constant(0).rename("FireMask"),
        )
    )
    firemask = resample_categorical(firemask).unmask(0)

    fire = firemask.gte(7).And(firemask.lte(9)).rename("fire_bin")
    valid = (
        firemask.eq(3)
        .Or(firemask.eq(5))
        .Or(firemask.gte(7).And(firemask.lte(9)))
        .rename("fire_valid")
    )
    return fire.addBands(valid).toFloat().unmask(0)


def combined_modis_fire(day_ee: ee.Date) -> ee.Image:
    terra = single_modis_fire(CFG["datasets"]["modis_terra"], day_ee)
    aqua = single_modis_fire(CFG["datasets"]["modis_aqua"], day_ee)
    fire = terra.select("fire_bin").Or(aqua.select("fire_bin")).rename("fire_bin")
    valid = terra.select("fire_valid").Or(aqua.select("fire_valid")).rename("fire_valid")
    return fire.addBands(valid).toFloat().unmask(0)


def build_search_history_fire_image(t_date: date) -> ee.Image:
    history_imgs = []
    for lag in range(CFG["history_days"]):
        d = t_date - timedelta(days=lag)
        day_ee = ee.Date(d.isoformat())
        fire = combined_modis_fire(day_ee).rename([f"fire_bin_lag{lag}", f"fire_valid_lag{lag}"])
        history_imgs.append(fire)
    return ee.Image.cat(history_imgs).select(SEARCH_HISTORY_BANDS).toFloat().unmask(0)


def build_download_sample_image(row: Dict[str, object], t_date: date) -> ee.Image:
    base_static = get_base_static_stack(int(row["year"]))

    history_imgs = []
    for lag in range(CFG["history_days"]):
        d = t_date - timedelta(days=lag)
        day_ee = ee.Date(d.isoformat())
        gm = gridmet_day(day_ee).rename([f"{b}_lag{lag}" for b in PER_LAG_BANDS[:-2]])
        fh = combined_modis_fire(day_ee).rename([f"fire_bin_lag{lag}", f"fire_valid_lag{lag}"])
        history_imgs.append(ee.Image.cat([gm, fh]))

    tomorrow = combined_modis_fire(ee.Date((t_date + timedelta(days=1)).isoformat()))
    today = combined_modis_fire(ee.Date(t_date.isoformat()))

    y_active = tomorrow.select("fire_bin").rename("y_active")
    y_valid = tomorrow.select("fire_valid").rename("y_valid")
    y_new_valid = tomorrow.select("fire_valid").And(today.select("fire_valid")).rename("y_new_valid")
    y_new = (
        tomorrow.select("fire_bin")
        .And(y_new_valid)
        .And(today.select("fire_bin").Not())
        .rename("y_new")
    )

    doy_sin_val, doy_cos_val = day_of_year_sin_cos(t_date)
    doy_sin = ee.Image.constant(doy_sin_val).rename("doy_sin").toFloat()
    doy_cos = ee.Image.constant(doy_cos_val).rename("doy_cos").toFloat()

    image = ee.Image.cat(
        [
            base_static,
            *history_imgs,
            doy_sin,
            doy_cos,
            y_active,
            y_new,
            y_valid,
            y_new_valid,
        ]
    )
    return image.select(DOWNLOAD_BANDS).toFloat().unmask(0)


# =========================
# 7) Local tracking + derived features
# =========================
def connected_components_8(mask: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, object]]]:
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    components: List[Dict[str, object]] = []
    current = 0
    neigh = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for r in range(h):
        for c in range(w):
            if not mask[r, c] or labels[r, c] != 0:
                continue
            current += 1
            q = deque([(r, c)])
            labels[r, c] = current
            pixels = []
            while q:
                rr, cc = q.popleft()
                pixels.append((rr, cc))
                for dr, dc in neigh:
                    nr, nc = rr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and labels[nr, nc] == 0:
                        labels[nr, nc] = current
                        q.append((nr, nc))
            components.append({"label": current, "pixels": pixels, "size": len(pixels)})
    return labels, components


def mean_filter(binary: np.ndarray, kernel: int) -> np.ndarray:
    kernel = int(max(1, kernel))
    if kernel <= 1:
        return binary.astype(np.float32)
    pad = kernel // 2
    arr = binary.astype(np.float32)
    padded = np.pad(arr, ((pad, pad), (pad, pad)), mode="constant")
    out = np.zeros_like(arr, dtype=np.float32)
    area = float(kernel * kernel)
    for r in range(arr.shape[0]):
        rs = r
        re = r + kernel
        window_rows = padded[rs:re]
        for c in range(arr.shape[1]):
            out[r, c] = float(window_rows[:, c:c + kernel].sum()) / area
    return out


def distance_to_positive_km(mask: np.ndarray, cap_km: float) -> np.ndarray:
    h, w = mask.shape
    out = np.full((h, w), float(cap_km), dtype=np.float32)
    coords = np.argwhere(mask > 0)
    if coords.size == 0:
        return out
    rr, cc = np.indices((h, w))
    best_sq = np.full((h, w), np.inf, dtype=np.float32)
    for r0, c0 in coords:
        d2 = (rr - float(r0)) ** 2 + (cc - float(c0)) ** 2
        best_sq = np.minimum(best_sq, d2.astype(np.float32))
    out = np.sqrt(best_sq) * (float(CFG["scale_m"]) / 1000.0)
    out = np.minimum(out, float(cap_km)).astype(np.float32)
    return out


def compute_local_context_bands(x_dynamic: np.ndarray) -> np.ndarray:
    fire_bin_idx = PER_LAG_BANDS.index("fire_bin")
    fire_valid_idx = PER_LAG_BANDS.index("fire_valid")

    fire_hist = x_dynamic[:, :, :, fire_bin_idx].astype(np.float32)
    fire_valid = x_dynamic[:, :, :, fire_valid_idx].astype(np.float32)

    recency_weights = np.array(
        [float(CFG["history_days"] - lag) for lag in range(CFG["history_days"])],
        dtype=np.float32,
    )
    weight_norm = float(recency_weights.sum()) if float(recency_weights.sum()) > 0 else 1.0

    hist_fire_count = fire_hist.sum(axis=2).astype(np.float32)
    hist_fire_recency = (fire_hist * recency_weights[None, None, :]).sum(axis=2) / weight_norm

    days_since_last_fire = np.full(fire_hist.shape[:2], float(CFG["history_days"]), dtype=np.float32)
    for lag in range(CFG["history_days"]):
        mask = (fire_hist[:, :, lag] > 0.5) & (days_since_last_fire == float(CFG["history_days"]))
        days_since_last_fire[mask] = float(lag)

    recent_window = max(1, min(int(CFG["derived_recent_window_days"]), CFG["history_days"]))
    recent_union = (fire_hist[:, :, :recent_window].max(axis=2) > 0.5).astype(np.float32)
    dist_to_recent_fire_km = distance_to_positive_km(recent_union, float(CFG["distance_cap_km"]))
    recent_fire_density = mean_filter(recent_union, int(CFG["derived_density_kernel_px"])).astype(np.float32)

    hist_fire_valid_fraction = fire_valid.mean(axis=2).astype(np.float32)

    split = max(1, CFG["history_days"] // 2)
    recent_sum = fire_hist[:, :, :split].sum(axis=2)
    old_sum = fire_hist[:, :, split:].sum(axis=2)
    fire_trend_recent_minus_old = (recent_sum - old_sum).astype(np.float32)

    derived = np.stack(
        [
            hist_fire_count,
            hist_fire_recency,
            days_since_last_fire,
            dist_to_recent_fire_km,
            recent_fire_density,
            hist_fire_valid_fraction,
            fire_trend_recent_minus_old,
        ],
        axis=2,
    ).astype(np.float32)
    return derived


def build_search_track_info(
    row: Dict[str, object],
    t_date: date,
    track_state: Dict[str, object],
    search_cache: Dict[Tuple[str, str, float, float, float], Dict[str, object]],
) -> Dict[str, object]:
    event_id = str(row["event_id"])
    prev_state = track_state.get(event_id)

    use_tracked_center = False
    search_side_km = float(CFG["initial_search_side_km"])
    preferred_lon = float(row["anchor_lon"])
    preferred_lat = float(row["anchor_lat"])

    if prev_state is not None:
        last_t = prev_state.get("t_date")
        if isinstance(last_t, date) and (t_date - last_t).days <= int(CFG["track_recency_gap_days"]):
            use_tracked_center = True
            search_side_km = float(CFG["tracked_search_side_km"])
            preferred_lon = float(prev_state["center_lon"])
            preferred_lat = float(prev_state["center_lat"])

    cache_key = (event_id, t_date.isoformat(), preferred_lon, preferred_lat, search_side_km)
    if cache_key in search_cache:
        return search_cache[cache_key]

    search_box = roi_box_from_lonlat(preferred_lon, preferred_lat, search_side_km)
    search_px = side_km_to_pixels(search_side_km)
    search_img = build_search_history_fire_image(t_date)
    search_arr = safe_download_numpy(
        search_img,
        search_box,
        SEARCH_HISTORY_BANDS,
        retries=CFG["max_retries"],
        width=search_px,
        height=search_px,
        scale_m=CFG["scale_m"],
    )
    search_arr = force_shape(search_arr, search_px, search_px)
    if search_arr is None:
        raise RuntimeError("Failed to download search history fire patch.")
    search_arr = np.nan_to_num(search_arr, nan=0.0, posinf=0.0, neginf=0.0)

    fire_stack = np.zeros((search_px, search_px, CFG["history_days"]), dtype=np.float32)
    valid_stack = np.zeros((search_px, search_px, CFG["history_days"]), dtype=np.float32)
    for lag in range(CFG["history_days"]):
        fire_stack[:, :, lag] = search_arr[:, :, 2 * lag]
        valid_stack[:, :, lag] = search_arr[:, :, 2 * lag + 1]

    recency_weights = np.array(
        [float(CFG["history_days"] - lag) for lag in range(CFG["history_days"])],
        dtype=np.float32,
    )
    hist_weight = (fire_stack * recency_weights[None, None, :]).sum(axis=2)
    hist_binary = hist_weight > 0
    labels, components = connected_components_8(hist_binary)

    preferred_x, preferred_y = LL_TO_TARGET.transform(preferred_lon, preferred_lat)
    pref_row, pref_col = target_xy_to_pixel_rc(search_box, preferred_x, preferred_y, search_px, search_px)

    if len(components) == 0:
        center_lon = preferred_lon
        center_lat = preferred_lat
        center_x, center_y = preferred_x, preferred_y
        out = {
            "center_lon": center_lon,
            "center_lat": center_lat,
            "center_x": float(center_x),
            "center_y": float(center_y),
            "center_source": "tracked_center_fallback_no_history_component" if use_tracked_center else "anchor_fallback_no_history_component",
            "box": roi_box_from_lonlat(center_lon, center_lat, patch_side_km()),
            "num_components": 0,
            "selected_component_pixels": 0,
            "selected_component_weight_share": 0.0,
            "ambiguous_multifire": False,
            "search_side_km": search_side_km,
        }
        search_cache[cache_key] = out
        return out

    total_weight = float(hist_weight.sum())
    component_rows = []
    for comp in components:
        pix = np.asarray(comp["pixels"], dtype=np.int32)
        rr = pix[:, 0]
        cc = pix[:, 1]
        comp_weight = hist_weight[rr, cc]
        comp_total_weight = float(comp_weight.sum())
        if comp_total_weight <= 0:
            continue
        centroid_row = float((rr.astype(np.float32) * comp_weight).sum() / comp_total_weight)
        centroid_col = float((cc.astype(np.float32) * comp_weight).sum() / comp_total_weight)
        recent_pixels = float(fire_stack[:, :, : max(1, min(2, CFG["history_days"]))][labels == comp["label"]].sum())
        dist_px = float(math.hypot(centroid_row - pref_row, centroid_col - pref_col))
        share = comp_total_weight / max(total_weight, 1e-6)
        score = (3.0 * recent_pixels) + comp_total_weight + (5.0 * share) - (0.15 * dist_px)
        component_rows.append(
            {
                "label": comp["label"],
                "size": int(comp["size"]),
                "centroid_row": centroid_row,
                "centroid_col": centroid_col,
                "weight": comp_total_weight,
                "recent_pixels": recent_pixels,
                "distance_px": dist_px,
                "share": share,
                "score": score,
            }
        )

    if not component_rows:
        center_lon = preferred_lon
        center_lat = preferred_lat
        center_x, center_y = preferred_x, preferred_y
        out = {
            "center_lon": center_lon,
            "center_lat": center_lat,
            "center_x": float(center_x),
            "center_y": float(center_y),
            "center_source": "tracked_center_fallback_no_scored_component" if use_tracked_center else "anchor_fallback_no_scored_component",
            "box": roi_box_from_lonlat(center_lon, center_lat, patch_side_km()),
            "num_components": len(components),
            "selected_component_pixels": 0,
            "selected_component_weight_share": 0.0,
            "ambiguous_multifire": False,
            "search_side_km": search_side_km,
        }
        search_cache[cache_key] = out
        return out

    component_rows = sorted(component_rows, key=lambda x: x["score"], reverse=True)
    selected = component_rows[0]
    selected_x, selected_y = pixel_rc_to_target_xy(search_box, selected["centroid_row"], selected["centroid_col"])
    center_lon, center_lat = TARGET_TO_LL.transform(selected_x, selected_y)

    ambiguous_multifire = (
        len(component_rows) > 1 and float(selected["share"]) < float(CFG["min_selected_component_weight_share"])
    )

    out = {
        "center_lon": float(center_lon),
        "center_lat": float(center_lat),
        "center_x": float(selected_x),
        "center_y": float(selected_y),
        "center_source": "tracked_history_component" if use_tracked_center else "anchor_acquired_history_component",
        "box": roi_box_from_target_xy(selected_x, selected_y, patch_side_km()),
        "num_components": int(len(component_rows)),
        "selected_component_pixels": int(selected["size"]),
        "selected_component_weight_share": float(selected["share"]),
        "ambiguous_multifire": bool(ambiguous_multifire),
        "search_side_km": float(search_side_km),
    }
    search_cache[cache_key] = out
    return out


def update_track_state(track_state: Dict[str, object], row: Dict[str, object], t_date: date, box_info: Dict[str, object]) -> None:
    event_id = str(row["event_id"])
    track_state[event_id] = {
        "t_date": t_date,
        "center_lon": float(box_info["center_lon"]),
        "center_lat": float(box_info["center_lat"]),
        "center_x": float(box_info["center_x"]),
        "center_y": float(box_info["center_y"]),
    }


def active_pixel_count_for_box(
    t_date: date,
    box: Dict[str, float],
    cache: Dict[Tuple[str, int, int, int, int], int],
) -> int:
    cache_key = (
        t_date.isoformat(),
        int(round(box["xmin"])),
        int(round(box["ymin"])),
        int(round(box["xmax"])),
        int(round(box["ymax"])),
    )
    if cache_key in cache:
        return cache[cache_key]

    roi = ee_rectangle_from_box(box)
    img = combined_modis_fire(ee.Date(t_date.isoformat())).select("fire_bin")
    val = img.reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=roi,
        scale=CFG["scale_m"],
        crs=CFG["crs"],
        maxPixels=1e8,
        bestEffort=False,
        tileScale=2,
    ).get("fire_bin")
    val = ee.Number(ee.Algorithms.If(val, val, 0)).getInfo()
    count = int(val or 0)
    cache[cache_key] = count
    return count


# =========================
# 8) Array unpacking + QA
# =========================
def unpack_download_arrays(
    arr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_static = len(BASE_STATIC_BANDS)
    n_dynamic = len(DYNAMIC_BANDS)
    n_time = len(TIME_BANDS)
    n_label = len(LABEL_BANDS)

    x_static_base = arr[:, :, :n_static].astype(np.float32)
    x_dynamic = arr[:, :, n_static:n_static + n_dynamic].astype(np.float32)
    x_dynamic = x_dynamic.reshape(
        CFG["patch_px"],
        CFG["patch_px"],
        CFG["history_days"],
        len(PER_LAG_BANDS),
    )
    x_time = arr[:, :, n_static + n_dynamic:n_static + n_dynamic + n_time].astype(np.float32)
    y = arr[:, :, -n_label:].astype(np.uint8)
    y_active = y[:, :, 0]
    y_new = y[:, :, 1]
    y_valid = y[:, :, 2]
    y_new_valid = y[:, :, 3]
    return x_static_base, x_dynamic, x_time, y_active, y_new, y_valid, y_new_valid


def compute_quality_metrics(
    x_dynamic: np.ndarray,
    y_valid: np.ndarray,
    y_new_valid: np.ndarray,
    box_info: Dict[str, object],
) -> Dict[str, object]:
    fire_valid_idx = PER_LAG_BANDS.index("fire_valid")
    fire_bin_idx = PER_LAG_BANDS.index("fire_bin")
    gm_valid_idx = PER_LAG_BANDS.index("gm_valid")

    history_fire_valid_fractions = [
        float(x_dynamic[:, :, lag, fire_valid_idx].mean()) for lag in range(CFG["history_days"])
    ]
    history_weather_valid_fractions = [
        float(x_dynamic[:, :, lag, gm_valid_idx].mean()) for lag in range(CFG["history_days"])
    ]
    history_fire_pixels = [
        float(x_dynamic[:, :, lag, fire_bin_idx].sum()) for lag in range(CFG["history_days"])
    ]
    y_valid_fraction = float(y_valid.mean())
    y_new_valid_fraction = float(y_new_valid.mean())

    recent_window = max(1, min(int(CFG["derived_recent_window_days"]), CFG["history_days"]))
    recent_history_pixels = float(
        x_dynamic[:, :, :recent_window, fire_bin_idx].sum()
    )

    return {
        "y_valid_fraction": y_valid_fraction,
        "y_new_valid_fraction": y_new_valid_fraction,
        "history_fire_valid_fractions": history_fire_valid_fractions,
        "history_weather_valid_fractions": history_weather_valid_fractions,
        "history_fire_pixels": history_fire_pixels,
        "recent_history_pixels": recent_history_pixels,
        "mean_history_fire_valid_fraction": float(np.mean(history_fire_valid_fractions)),
        "mean_history_weather_valid_fraction": float(np.mean(history_weather_valid_fractions)),
        "min_history_fire_valid_fraction": float(np.min(history_fire_valid_fractions)),
        "min_history_weather_valid_fraction": float(np.min(history_weather_valid_fractions)),
        "track_num_components": int(box_info.get("num_components", 0)),
        "track_selected_component_pixels": int(box_info.get("selected_component_pixels", 0)),
        "track_selected_component_weight_share": float(box_info.get("selected_component_weight_share", 0.0)),
        "track_ambiguous_multifire": bool(box_info.get("ambiguous_multifire", False)),
    }


def sample_passes_quality_filters(metrics: Dict[str, object]) -> bool:
    if metrics["y_valid_fraction"] < CFG["min_label_valid_fraction"]:
        return False
    if metrics["mean_history_fire_valid_fraction"] < CFG["min_mean_history_fire_valid_fraction"]:
        return False
    if metrics["mean_history_weather_valid_fraction"] < CFG["min_mean_history_weather_valid_fraction"]:
        return False
    if metrics["track_selected_component_pixels"] < CFG["min_tracked_component_pixels"]:
        return False
    if metrics["recent_history_pixels"] < CFG["min_recent_history_pixels_in_patch"]:
        return False
    if CFG["skip_ambiguous_multifire_samples"] and metrics["track_ambiguous_multifire"]:
        return False
    return True


# =========================
# 9) Config validation
# =========================
def validate_config() -> None:
    if CFG["history_days"] <= 0:
        raise ValueError("history_days must be positive.")
    if CFG["patch_px"] <= 0:
        raise ValueError("patch_px must be positive.")
    if CFG["scale_m"] <= 0:
        raise ValueError("scale_m must be positive.")
    if CFG["active_window_days"] <= CFG["history_days"]:
        raise ValueError("active_window_days must be larger than history_days.")
    for key in [
        "min_label_valid_fraction",
        "min_mean_history_fire_valid_fraction",
        "min_mean_history_weather_valid_fraction",
        "min_selected_component_weight_share",
    ]:
        if not (0.0 <= float(CFG[key]) <= 1.0):
            raise ValueError(f"{key} must be in [0, 1].")


# =========================
# 10) Main dataset build
# =========================
def main() -> None:
    validate_config()

    run_started_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    log(f"Starting dataset build: {CFG['script_version']}")

    fires_df = select_mtbs_fires()

    fires_csv = os.path.join(OUT_ROOT, "selected_fires.csv")
    fires_df.drop(columns=["geometry_geojson"]).to_csv(fires_csv, index=False)
    log(f"Selected {len(fires_df)} fires -> {fires_csv}")
    log("Using a unified sample pool. Split later during training by fire_group_id/event_id.")
    log("Centering uses history-only tracked MODIS components and adaptive local search.")

    selected_fires_fingerprint = stable_json_hash(
        fires_df[["event_id", "ignition_date", "nlcd_epoch", "anchor_lon", "anchor_lat"]].to_dict(orient="records")
    )

    track_state: Dict[str, object] = {}
    search_cache: Dict[Tuple[str, str, float, float, float], Dict[str, object]] = {}
    active_count_cache: Dict[Tuple[str, int, int, int, int], int] = {}
    manifest_rows = []
    n_skipped_low_activity = 0
    n_skipped_low_quality = 0
    n_written = 0
    center_source_counts: Dict[str, int] = {}

    for _, row in tqdm(fires_df.iterrows(), total=len(fires_df), desc="Fires"):
        row = row.to_dict()
        fire_dir = os.path.join(RAW_DIR, row["event_id"])
        os.makedirs(fire_dir, exist_ok=True)

        ignition = datetime.fromisoformat(row["ignition_date"]).date()
        first_t = ignition + timedelta(days=CFG["history_days"] - 1)
        last_t = ignition + timedelta(days=CFG["active_window_days"] - 2)

        for t_date in pd.date_range(first_t, last_t, freq="D"):
            t_date = t_date.date()

            box_info = build_search_track_info(row, t_date, track_state, search_cache)
            box = box_info["box"]

            active_now = active_pixel_count_for_box(t_date, box, active_count_cache)
            active_next = active_pixel_count_for_box(t_date + timedelta(days=1), box, active_count_cache)
            if max(active_now, active_next) < CFG["min_active_pixels"]:
                n_skipped_low_activity += 1
                continue

            image = build_download_sample_image(row, t_date)
            arr = safe_download_numpy(image, box, DOWNLOAD_BANDS, retries=CFG["max_retries"])
            arr = force_shape(arr, CFG["patch_px"], CFG["patch_px"])
            if arr is None:
                log(f"Skipping failed sample: {row['event_id']} {t_date}")
                continue

            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            x_static_base, x_dynamic, x_time, y_active, y_new, y_valid, y_new_valid = unpack_download_arrays(arr)
            x_derived = compute_local_context_bands(x_dynamic)
            x_static = np.concatenate([x_static_base, x_derived], axis=2).astype(np.float32)

            quality = compute_quality_metrics(x_dynamic, y_valid, y_new_valid, box_info)
            if not sample_passes_quality_filters(quality):
                n_skipped_low_quality += 1
                continue

            center_source_counts[str(box_info["center_source"])] = center_source_counts.get(str(box_info["center_source"]), 0) + 1
            update_track_state(track_state, row, t_date, box_info)

            sample_id = f"{row['event_id']}__{t_date.isoformat()}"
            out_path = os.path.join(fire_dir, f"{sample_id}.npz")

            meta = {
                "sample_id": sample_id,
                "event_id": row["event_id"],
                "fire_group_id": row["event_id"],
                "fire_name": row["fire_name"],
                "ignition_date": row["ignition_date"],
                "t_date": t_date.isoformat(),
                "y_date": (t_date + timedelta(days=1)).isoformat(),
                "year": int(row["year"]),
                "doy": int(t_date.timetuple().tm_yday),
                "anchor_lat": float(row["anchor_lat"]),
                "anchor_lon": float(row["anchor_lon"]),
                "sample_center_lat": float(box_info["center_lat"]),
                "sample_center_lon": float(box_info["center_lon"]),
                "sample_center_source": str(box_info["center_source"]),
                "track_num_components": int(box_info["num_components"]),
                "track_selected_component_pixels": int(box_info["selected_component_pixels"]),
                "track_selected_component_weight_share": float(box_info["selected_component_weight_share"]),
                "track_ambiguous_multifire": bool(box_info["ambiguous_multifire"]),
                "search_side_km": float(box_info["search_side_km"]),
                "burn_acres": float(row["burn_acres"]),
                "crs": CFG["crs"],
                "scale_m": CFG["scale_m"],
                "patch_px": CFG["patch_px"],
                "patch_side_km": patch_side_km(),
                "history_days": CFG["history_days"],
                "nlcd_epoch": int(row["nlcd_epoch"]),
                "static_bands": STATIC_BANDS,
                "base_static_bands": BASE_STATIC_BANDS,
                "derived_context_bands": DERIVED_CONTEXT_BANDS,
                "per_lag_bands": PER_LAG_BANDS,
                "time_bands": TIME_BANDS,
                "label_bands": LABEL_BANDS,
                "lag_order": "lag0=current_day_t, lag1=t-1, ...",
                "task_definition": "retrospective next-day MODIS active-fire forecasting (spread proxy, not perimeter prediction)",
                "forecast_reference_time": "end_of_day_t",
                "quality_metrics": quality,
                "training_mask_guidance": {"y_active": "y_valid", "y_new": "y_new_valid"},
                "script_version": CFG["script_version"],
            }

            np.savez_compressed(
                out_path,
                x_static=x_static,
                x_dynamic=x_dynamic,
                x_time=x_time,
                y_active=y_active,
                y_new=y_new,
                y_valid=y_valid,
                y_new_valid=y_new_valid,
                meta=json.dumps(meta),
            )

            manifest_rows.append(
                {
                    "sample_id": sample_id,
                    "event_id": row["event_id"],
                    "fire_group_id": row["event_id"],
                    "fire_name": row["fire_name"],
                    "ignition_date": row["ignition_date"],
                    "t_date": t_date.isoformat(),
                    "y_date": (t_date + timedelta(days=1)).isoformat(),
                    "year": int(row["year"]),
                    "doy": int(t_date.timetuple().tm_yday),
                    "nlcd_epoch": int(row["nlcd_epoch"]),
                    "burn_acres": float(row["burn_acres"]),
                    "anchor_lat": float(row["anchor_lat"]),
                    "anchor_lon": float(row["anchor_lon"]),
                    "sample_center_lat": float(box_info["center_lat"]),
                    "sample_center_lon": float(box_info["center_lon"]),
                    "sample_center_source": str(box_info["center_source"]),
                    "track_num_components": int(box_info["num_components"]),
                    "track_selected_component_pixels": int(box_info["selected_component_pixels"]),
                    "track_selected_component_weight_share": float(box_info["selected_component_weight_share"]),
                    "track_ambiguous_multifire": bool(box_info["ambiguous_multifire"]),
                    "active_now_pixels": int(active_now),
                    "active_next_pixels": int(active_next),
                    "recent_history_pixels": float(quality["recent_history_pixels"]),
                    "y_valid_fraction": quality["y_valid_fraction"],
                    "y_new_valid_fraction": quality["y_new_valid_fraction"],
                    "mean_history_fire_valid_fraction": quality["mean_history_fire_valid_fraction"],
                    "mean_history_weather_valid_fraction": quality["mean_history_weather_valid_fraction"],
                    "file_path": out_path,
                }
            )
            n_written += 1

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_path = os.path.join(OUT_ROOT, "manifest.csv")
    manifest_df.to_csv(manifest_path, index=False)

    if len(manifest_df) == 0:
        raise RuntimeError(
            "No samples were written. Loosen QA thresholds or inspect upstream data / region selection."
        )

    config_payload = {
        **CFG,
        "run_started_utc": run_started_utc,
        "earth_engine_project": EE_PROJECT,
        "package_versions": installed_package_versions(),
        "static_bands": STATIC_BANDS,
        "base_static_bands": BASE_STATIC_BANDS,
        "derived_context_bands": DERIVED_CONTEXT_BANDS,
        "gridmet_source_bands": GRIDMET_SOURCE_BANDS,
        "per_lag_bands": PER_LAG_BANDS,
        "dynamic_bands": DYNAMIC_BANDS,
        "time_bands": TIME_BANDS,
        "label_bands": LABEL_BANDS,
        "download_bands": DOWNLOAD_BANDS,
        "selected_fires_fingerprint": selected_fires_fingerprint,
        "summary_counts": {
            "n_selected_fires": int(len(fires_df)),
            "n_written_samples": int(n_written),
            "n_skipped_low_activity": int(n_skipped_low_activity),
            "n_skipped_low_quality": int(n_skipped_low_quality),
            "sample_center_source_counts": center_source_counts,
        },
        "notes": {
            "dataset_layout": "single unified dataset; create train/val/test later using grouped splits by fire_group_id/event_id",
            "task_definition": "next-day MODIS active-fire detection forecasting; proxy for spread, not perimeter mapping",
            "forecast_reference_time": "end_of_day_t",
            "label_definition": {
                "y_active": "next-day active-fire detection mask",
                "y_new": "next-day active-fire pixels that were inactive on day t and validly observed on both days",
                "y_valid": "next-day valid-observation mask for y_active; must be used to mask y_active loss",
                "y_new_valid": "valid-observation mask for y_new; equals today_valid AND tomorrow_valid",
            },
            "sample_center_policy": "track a history-only MODIS active-fire component within an adaptive local search box; use the selected component centroid as the sample center",
            "sample_center_fallback": "if no history component exists, fall back to the previous tracked center if available, else to the coarse MTBS anchor",
            "locality_policy": "skip ambiguous multi-fire windows when the selected tracked component does not dominate the search history weight",
            "derived_context_policy": DERIVED_CONTEXT_BANDS,
            "nlcd_policy": "use latest available NLCD image at or before ignition year with zero-fill fallback",
            "wind_direction_policy": "encode gridMET th as sin/cos",
            "lag_order": "lag0=current day t, lag1=t-1, ...",
            "resampling_policy": {
                "continuous": "bilinear",
                "categorical_or_masks": "nearest/implicit",
            },
            "training_mask_guidance": {"y_active": "mask with y_valid", "y_new": "mask with y_new_valid"},
            "recommended_year_range": "2003-2023 inclusive",
            "qa_policy": {
                "min_label_valid_fraction": CFG["min_label_valid_fraction"],
                "min_mean_history_fire_valid_fraction": CFG["min_mean_history_fire_valid_fraction"],
                "min_mean_history_weather_valid_fraction": CFG["min_mean_history_weather_valid_fraction"],
                "min_selected_component_weight_share": CFG["min_selected_component_weight_share"],
                "skip_ambiguous_multifire_samples": CFG["skip_ambiguous_multifire_samples"],
            },
        },
    }
    config_payload["config_fingerprint"] = stable_json_hash(config_payload)

    config_path = os.path.join(OUT_ROOT, "config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2)

    log("Done.")
    log(f"Manifest: {manifest_path}")
    log(f"Config: {config_path}")
    log(f"Samples root: {RAW_DIR}")
    log(f"Total samples: {len(manifest_df)}")
    log(f"Skipped (low activity): {n_skipped_low_activity}")
    log(f"Skipped (low quality): {n_skipped_low_quality}")


if __name__ == "__main__":
    main()
