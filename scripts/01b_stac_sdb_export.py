"""Deterministic Sentinel-2 L2A Satellite-Derived Relative Depth pipeline via STAC.

Executes the identical mathematical pipeline as `01_gee_sdb_export.py` on
official ESA Copernicus Sentinel-2 L2A Cloud-Optimized GeoTIFFs (COGs) served
by Microsoft Planetary Computer public STAC and public SAS token endpoints.

Outputs in data/geotiff/:
- psdb_composite_10m.tif (float32, EPSG:32640, 10 m, nodata=-9999.0)
- psdb_single_10m.tif (float32, EPSG:32640, 10 m, nodata=-9999.0)
- true_color_composite_10m.tif (float32 3-band B04/B03/B02, EPSG:32640, 10 m)
- true_color_single_10m.tif (float32 3-band B04/B03/B02, EPSG:32640, 10 m)
And data/scene_manifest.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from pyproj import Transformer
import requests
from scipy import ndimage


STAC_SEARCH_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SAS_TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a"

WINTER_WINDOWS = [
    ("2023-11-01T00:00:00Z", "2024-03-31T23:59:59Z"),
    ("2024-11-01T00:00:00Z", "2025-03-31T23:59:59Z"),
    ("2025-11-01T00:00:00Z", "2026-03-31T23:59:59Z"),
]

TARGET_EPSG = 32640
PIXEL_SIZE_M = 10.0
MGRS_TILE = "40RDP"
MAX_CLOUD_PCT = 20.0
STUMPF_N = 1000.0
NODATA_VAL = -9999.0
PB04_CUTOFF_DATE = "2022-01-25"
SCL_EXCLUDE = np.array([0, 1, 3, 8, 9, 10, 11], dtype=np.uint8)
SCENES_PER_WINTER = 6  # 6 * 3 winters = 18 clear scenes in composite


def load_aoi_bbox(aoi_path: Path) -> list[float]:
    """Load WGS84 bbox [west, south, east, north] from GeoJSON."""
    data = json.loads(aoi_path.read_text(encoding="utf-8"))
    bbox = data.get("bbox")
    if not bbox or len(bbox) != 4:
        raise ValueError(f"Invalid bbox in {aoi_path}")
    return [float(v) for v in bbox]


def build_utm_grid(bbox_wgs84: list[float]) -> tuple[rasterio.Affine, int, int, list[float]]:
    """Project WGS84 bbox to EPSG:32640 and snap to a 10 m pixel grid."""
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{TARGET_EPSG}", always_xy=True)
    w, s, e, n = bbox_wgs84
    xs, ys = tr.transform([w, e, w, e], [s, s, n, n])
    xmin = math.floor(min(xs) / PIXEL_SIZE_M) * PIXEL_SIZE_M
    xmax = math.ceil(max(xs) / PIXEL_SIZE_M) * PIXEL_SIZE_M
    ymin = math.floor(min(ys) / PIXEL_SIZE_M) * PIXEL_SIZE_M
    ymax = math.ceil(max(ys) / PIXEL_SIZE_M) * PIXEL_SIZE_M
    width_px = int(round((xmax - xmin) / PIXEL_SIZE_M))
    height_px = int(round((ymax - ymin) / PIXEL_SIZE_M))
    transform = from_origin(xmin, ymax, PIXEL_SIZE_M, PIXEL_SIZE_M)
    return transform, width_px, height_px, [xmin, ymin, xmax, ymax]


def fetch_sas_token() -> str:
    """Fetch public Planetary Computer SAS token for sentinel-2-l2a."""
    resp = requests.get(SAS_TOKEN_URL, timeout=30)
    resp.raise_for_status()
    return str(resp.json()["token"])


def query_winter_scenes(bbox_wgs84: list[float]) -> dict[str, list[dict[str, Any]]]:
    """Query winter scenes across all 3 winters, deduplicated by (date, tile)."""
    by_winter: dict[str, list[dict[str, Any]]] = {}
    for start_iso, end_iso in WINTER_WINDOWS:
        label = f"{start_iso[:7]}..{end_iso[:7]}"
        payload = {
            "collections": ["sentinel-2-l2a"],
            "bbox": bbox_wgs84,
            "datetime": f"{start_iso}/{end_iso}",
            "query": {
                "eo:cloud_cover": {"lt": MAX_CLOUD_PCT},
                "s2:mgrs_tile": {"eq": MGRS_TILE},
            },
            "limit": 100,
        }
        resp = requests.post(STAC_SEARCH_URL, json=payload, timeout=30)
        resp.raise_for_status()
        features = resp.json().get("features", [])

        dedup: dict[tuple[str, str], dict[str, Any]] = {}
        for feat in features:
            props = feat["properties"]
            dt_date = props["datetime"][:10]
            tile = props.get("s2:mgrs_tile", MGRS_TILE)
            key = (dt_date, tile)
            pb = float(props.get("s2:processing_baseline", "0") or 0)
            cloud = float(props.get("eo:cloud_cover", 100.0))
            rank = (pb, -cloud)
            prev = dedup.get(key)
            if prev is None:
                dedup[key] = feat
            else:
                prev_p = prev["properties"]
                prev_rank = (
                    float(prev_p.get("s2:processing_baseline", "0") or 0),
                    -float(prev_p.get("eo:cloud_cover", 100.0)),
                )
                if rank > prev_rank:
                    dedup[key] = feat

        by_winter[label] = sorted(
            dedup.values(),
            key=lambda f: (float(f["properties"]["eo:cloud_cover"]), f["properties"]["datetime"]),
        )
    return by_winter


def select_and_process_scenes(
    by_winter: dict[str, list[dict[str, Any]]],
    sas_token: str,
    dst_transform: rasterio.Affine,
    width_px: int,
    height_px: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select and process 18 clear scenes across 3 winters + 1 noisier winter scene."""
    min_water_px = max(2000, int(width_px * height_px * 0.25))
    processed_comp: list[dict[str, Any]] = []
    used_dates: set[str] = set()
    env_opts = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    }

    with rasterio.Env(**env_opts):
        for label, feats in by_winter.items():
            picked: list[dict[str, Any]] = []
            for feat in feats:
                dt_date = feat["properties"]["datetime"][:10]
                if dt_date in used_dates:
                    continue
                res = process_scene(feat, sas_token, dst_transform, width_px, height_px)
                if res["valid_water_pixels"] < min_water_px:
                    print(
                        f"  [SKIP] {res['date']} | {res['scene_id']} | "
                        f"water_px={res['valid_water_pixels']} < {min_water_px}"
                    )
                    continue
                picked.append(res)
                used_dates.add(dt_date)
                print(
                    f"  [COMP {len(processed_comp) + len(picked):02d}] {res['date']} | "
                    f"{res['platform']} | cloud={res['cloud_cover_pct']:.2f}% | "
                    f"water_px={res['valid_water_pixels']} | hedley_b2={res['hedley_b2_slope']:.3f}"
                )
                if len(picked) >= SCENES_PER_WINTER:
                    break
            if len(picked) < 4:
                raise RuntimeError(f"Insufficient valid AOI scenes ({len(picked)}) for {label}")
            processed_comp.extend(picked)

        # Pick 1 representative noisier single winter date (5%..20% cloud cover) not in composite
        candidates: list[dict[str, Any]] = []
        for feats in by_winter.values():
            for feat in feats:
                dt_date = feat["properties"]["datetime"][:10]
                cloud = float(feat["properties"]["eo:cloud_cover"])
                if dt_date not in used_dates and 5.0 <= cloud < MAX_CLOUD_PCT:
                    candidates.append(feat)
        if not candidates:
            for feats in by_winter.values():
                for feat in feats:
                    if feat["properties"]["datetime"][:10] not in used_dates:
                        candidates.append(feat)

        candidates.sort(key=lambda f: abs(float(f["properties"]["eo:cloud_cover"]) - 10.0))
        processed_single: dict[str, Any] | None = None
        for feat in candidates:
            res = process_scene(feat, sas_token, dst_transform, width_px, height_px)
            if res["valid_water_pixels"] >= min_water_px:
                processed_single = res
                print(
                    f"  [SINGLE] {res['date']} | {res['platform']} | "
                    f"cloud={res['cloud_cover_pct']:.2f}% | water_px={res['valid_water_pixels']}"
                )
                break
        if processed_single is None:
            raise RuntimeError("No candidate single-date comparison scene met minimum water coverage")

    processed_comp.sort(key=lambda s: s["date"])
    return processed_comp, processed_single


def read_aoi_bands(
    feat: dict[str, Any],
    sas_token: str,
    dst_transform: rasterio.Affine,
    width_px: int,
    height_px: int,
) -> dict[str, np.ndarray]:
    """Read B02, B03, B04, B08, SCL over AOI in EPSG:32640 at 10 m via WarpedVRT."""
    arrays: dict[str, np.ndarray] = {}
    for band in ("B02", "B03", "B04", "B08", "SCL"):
        href = f"{feat['assets'][band]['href']}?{sas_token}"
        resampling = Resampling.nearest if band == "SCL" else Resampling.bilinear
        with rasterio.open(href) as src:
            with WarpedVRT(
                src,
                crs=f"EPSG:{TARGET_EPSG}",
                transform=dst_transform,
                width=width_px,
                height=height_px,
                resampling=resampling,
            ) as vrt:
                arrays[band] = vrt.read(1)
    return arrays


def harmonize_reflectance(dn: np.ndarray, scene_date: str) -> np.ndarray:
    """Apply ESA PB 04.00+ radiometric offset harmonization, clamped >= 0.0001."""
    arr = dn.astype(np.float64)
    if scene_date >= PB04_CUTOFF_DATE:
        refl = (arr - 1000.0) / 10000.0
    else:
        refl = arr / 10000.0
    return np.maximum(refl, 0.0001)


def process_scene(
    feat: dict[str, Any],
    sas_token: str,
    dst_transform: rasterio.Affine,
    width_px: int,
    height_px: int,
) -> dict[str, Any]:
    """Load, harmonize, cloud-mask, and Hedley-deglint one Sentinel-2 L2A scene."""
    props = feat["properties"]
    scene_date = props["datetime"][:10]
    raw = read_aoi_bands(feat, sas_token, dst_transform, width_px, height_px)

    scl = raw["SCL"]
    valid_scl = ~np.isin(scl, SCL_EXCLUDE)
    nonzero_dn = (
        (raw["B02"] > 0)
        & (raw["B03"] > 0)
        & (raw["B04"] > 0)
        & (raw["B08"] > 0)
    )
    valid_mask = valid_scl & nonzero_dn

    refl = {b: harmonize_reflectance(raw[b], scene_date) for b in ("B02", "B03", "B04", "B08")}
    ndwi = (refl["B03"] - refl["B08"]) / np.maximum(refl["B03"] + refl["B08"], 1e-6)
    water_mask = valid_mask & (ndwi > 0.0)
    if int(water_mask.sum()) < 200:
        return {
            "scene_id": feat["id"],
            "date": scene_date,
            "platform": props.get("platform", "Sentinel-2"),
            "cloud_cover_pct": round(float(props.get("eo:cloud_cover", 0.0)), 4),
            "processing_baseline": str(props.get("s2:processing_baseline", "")),
            "valid_water_pixels": int(water_mask.sum()),
            "total_water_candidates": int((ndwi > 0.0).sum()),
            "hedley_b2_slope": 0.0,
            "hedley_b3_slope": 0.0,
            "hedley_b4_slope": 0.0,
            "bands": {},
            "water_mask": water_mask,
        }

    # Distance from non-water in metres for selecting optically deep offshore pixels
    dist_m = ndimage.distance_transform_edt(ndwi > 0.0) * PIXEL_SIZE_M
    deep_water = water_mask & (dist_m > 400.0) & (refl["B03"] < 0.08) & (refl["B08"] < 0.08)
    if int(deep_water.sum()) < 200:
        # Fallback to lowest-NIR 30% of valid water pixels if partial clouds cover offshore
        nir_vals = refl["B08"][water_mask]
        thresh = float(np.percentile(nir_vals, 30)) if nir_vals.size else 0.08
        deep_water = water_mask & (refl["B08"] <= thresh)

    nir_deep = refl["B08"][deep_water]
    nir_min = float(np.percentile(nir_deep, 2))
    nir_var = float(np.var(nir_deep, ddof=1))

    slopes: dict[str, float] = {}
    deglinted: dict[str, np.ndarray] = {}
    for band in ("B02", "B03", "B04"):
        if nir_var > 1e-10:
            cov = float(np.cov(nir_deep, refl[band][deep_water], ddof=1)[0, 1])
            slope = float(np.clip(cov / nir_var, 0.0, 2.0))
        else:
            slope = 0.0
        slopes[band] = slope
        corr = np.maximum(refl[band] - slope * (refl["B08"] - nir_min), 0.0001)
        # Apply deglint over water; retain original surface reflectance on land for RGB context
        deglinted[band] = np.where(water_mask, corr, refl[band])

    # Mask invalid/cloudy pixels to NaN so median composite ignores clouds/shadows
    masked_bands = {}
    for band in ("B02", "B03", "B04", "B08"):
        arr = deglinted[band] if band != "B08" else refl["B08"]
        masked_bands[band] = np.where(valid_mask, arr, np.nan)

    return {
        "scene_id": feat["id"],
        "date": scene_date,
        "platform": props.get("platform", "Sentinel-2"),
        "cloud_cover_pct": round(float(props.get("eo:cloud_cover", 0.0)), 4),
        "processing_baseline": str(props.get("s2:processing_baseline", "")),
        "valid_water_pixels": int(water_mask.sum()),
        "total_water_candidates": int((ndwi > 0.0).sum()),
        "hedley_b2_slope": round(slopes["B02"], 5),
        "hedley_b3_slope": round(slopes["B03"], 5),
        "hedley_b4_slope": round(slopes["B04"], 5),
        "bands": masked_bands,
        "water_mask": water_mask,
    }


def clean_coastal_water_mask(raw_water: np.ndarray, min_component_px: int = 50) -> np.ndarray:
    """Remove tiny isolated inland speckles while preserving coastal and open water."""
    labeled, num_features = ndimage.label(raw_water)
    if num_features == 0:
        return raw_water
    counts = np.bincount(labeled.ravel())
    keep_labels = np.where(counts >= min_component_px)[0]
    keep_labels = keep_labels[keep_labels != 0]
    cleaned = np.isin(labeled, keep_labels)
    # Fill isolated 1-pixel holes inside contiguous water bodies
    cleaned = ndimage.binary_fill_holes(cleaned)
    return cleaned


def compute_stumpf_psdb(b02: np.ndarray, b03: np.ndarray, water_mask: np.ndarray) -> np.ndarray:
    """Compute Stumpf relative depth: pSDB = ln(n * B02) / ln(n * B03), n = 1000."""
    b2_safe = np.maximum(b02, 0.0001)
    b3_safe = np.maximum(b03, 0.0001)
    num = np.log(STUMPF_N * b2_safe)
    den = np.log(STUMPF_N * b3_safe)
    # Guard denominator away from 0
    den = np.where(np.abs(den) < 1e-4, np.sign(den) * 1e-4 + (den == 0) * 1e-4, den)
    psdb = np.full(b02.shape, np.nan, dtype=np.float64)
    psdb[water_mask] = num[water_mask] / den[water_mask]
    return psdb


def local_spatial_std(arr: np.ndarray, valid_mask: np.ndarray) -> float:
    """Compute mean 3x3 local standard deviation over pixels with full 3x3 valid neighborhood."""
    full_neighbors = ndimage.binary_erosion(valid_mask, structure=np.ones((3, 3), dtype=bool))
    filled = np.where(valid_mask, arr, 0.0)
    mean = ndimage.uniform_filter(filled, size=3, mode="nearest")
    mean_sq = ndimage.uniform_filter(filled * filled, size=3, mode="nearest")
    var = np.maximum(mean_sq - mean * mean, 0.0)
    local_std = np.sqrt(var)
    return float(np.mean(local_std[full_neighbors]))


def coastal_sanity_metrics(psdb: np.ndarray, water_mask: np.ndarray) -> dict[str, Any]:
    """Compare shallow nearshore pixels vs offshore deep pixels."""
    dist_m = ndimage.distance_transform_edt(water_mask) * PIXEL_SIZE_M
    finite = water_mask & np.isfinite(psdb)
    coastal = finite & (dist_m >= 10.0) & (dist_m <= 120.0)
    mid = finite & (dist_m > 120.0) & (dist_m <= 400.0)
    offshore = finite & (dist_m > 600.0)

    coastal_med = float(np.median(psdb[coastal]))
    mid_med = float(np.median(psdb[mid]))
    offshore_med = float(np.median(psdb[offshore]))
    return {
        "coastal_10_120m_median_psdb": round(coastal_med, 6),
        "coastal_10_120m_pixels": int(coastal.sum()),
        "mid_120_400m_median_psdb": round(mid_med, 6),
        "mid_120_400m_pixels": int(mid.sum()),
        "offshore_gt600m_median_psdb": round(offshore_med, 6),
        "offshore_gt600m_pixels": int(offshore.sum()),
        "shallow_has_lower_psdb_than_offshore": bool(coastal_med < offshore_med),
    }


def write_geotiff(
    out_path: Path,
    arrays: list[np.ndarray],
    transform: rasterio.Affine,
    nodata: float | None,
) -> None:
    """Write float32 GeoTIFF in EPSG:32640."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    height, width = arrays[0].shape
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": len(arrays),
        "dtype": "float32",
        "crs": f"EPSG:{TARGET_EPSG}",
        "transform": transform,
        "compress": "deflate",
        "tiled": True,
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(out_path, "w", **profile) as dst:
        for idx, arr in enumerate(arrays, start=1):
            dst.write(arr.astype(np.float32), idx)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    aoi_path = root / "data" / "aoi_al_qalqali.geojson"
    geotiff_dir = root / "data" / "geotiff"
    manifest_path = root / "data" / "scene_manifest.json"

    bbox_wgs84 = load_aoi_bbox(aoi_path)
    dst_transform, width_px, height_px, utm_bounds = build_utm_grid(bbox_wgs84)
    print(f"AOI EPSG:{TARGET_EPSG} grid: {width_px}x{height_px} px at {PIXEL_SIZE_M} m")

    by_winter = query_winter_scenes(bbox_wgs84)
    for wlabel, feats in by_winter.items():
        print(f"Found {len(feats)} deduplicated {MGRS_TILE} scenes in {wlabel}")

    sas_token = fetch_sas_token()
    processed_comp, processed_single = select_and_process_scenes(
        by_winter, sas_token, dst_transform, width_px, height_px
    )
    print(
        f"Selected {len(processed_comp)} composite scenes + 1 single scene "
        f"({processed_single['scene_id']})"
    )

    # Median composite across valid observations per pixel
    comp_bands: dict[str, np.ndarray] = {}
    for band in ("B02", "B03", "B04", "B08"):
        stack = np.stack([s["bands"][band] for s in processed_comp], axis=0)
        with np.errstate(all="ignore"):
            comp_bands[band] = np.nanmedian(stack, axis=0)

    # Composite NDWI water mask and cleaned coastal mask
    comp_valid = np.isfinite(comp_bands["B02"]) & np.isfinite(comp_bands["B03"]) & np.isfinite(comp_bands["B08"])
    comp_ndwi = (comp_bands["B03"] - comp_bands["B08"]) / np.maximum(comp_bands["B03"] + comp_bands["B08"], 1e-6)
    comp_water_raw = comp_valid & (comp_ndwi > 0.0)
    comp_water_mask = clean_coastal_water_mask(comp_water_raw, min_component_px=50)

    # Single-date water mask: intersected with valid coastal ocean extent & cleaned
    single_valid = (
        np.isfinite(processed_single["bands"]["B02"])
        & np.isfinite(processed_single["bands"]["B03"])
        & np.isfinite(processed_single["bands"]["B08"])
    )
    single_water_mask = clean_coastal_water_mask(
        processed_single["water_mask"] & single_valid,
        min_component_px=50,
    )

    psdb_comp = compute_stumpf_psdb(comp_bands["B02"], comp_bands["B03"], comp_water_mask)
    psdb_single = compute_stumpf_psdb(
        processed_single["bands"]["B02"],
        processed_single["bands"]["B03"],
        single_water_mask,
    )

    # Replace NaNs with NODATA_VAL (-9999.0) in GeoTIFFs so every raster cell is finite
    psdb_comp_tif = np.where(comp_water_mask & np.isfinite(psdb_comp), psdb_comp, NODATA_VAL)
    psdb_single_tif = np.where(single_water_mask & np.isfinite(psdb_single), psdb_single, NODATA_VAL)

    rgb_comp_arrays = [
        np.where(np.isfinite(comp_bands[b]), comp_bands[b], 0.0)
        for b in ("B04", "B03", "B02")
    ]
    rgb_single_arrays = [
        np.where(np.isfinite(processed_single["bands"][b]), processed_single["bands"][b], 0.0)
        for b in ("B04", "B03", "B02")
    ]

    write_geotiff(geotiff_dir / "psdb_composite_10m.tif", [psdb_comp_tif], dst_transform, NODATA_VAL)
    write_geotiff(geotiff_dir / "psdb_single_10m.tif", [psdb_single_tif], dst_transform, NODATA_VAL)
    write_geotiff(geotiff_dir / "true_color_composite_10m.tif", rgb_comp_arrays, dst_transform, None)
    write_geotiff(geotiff_dir / "true_color_single_10m.tif", rgb_single_arrays, dst_transform, None)

    comp_sanity = coastal_sanity_metrics(psdb_comp, comp_water_mask)
    single_sanity = coastal_sanity_metrics(psdb_single, single_water_mask)
    comp_std = local_spatial_std(psdb_comp, comp_water_mask & np.isfinite(psdb_comp))
    single_std = local_spatial_std(psdb_single, single_water_mask & np.isfinite(psdb_single))
    noise_reduction_pct = (single_std - comp_std) / single_std * 100.0 if single_std > 0 else 0.0

    total_water_ref = int(comp_water_mask.sum())
    manifest_scenes = []
    for s in processed_comp:
        manifest_scenes.append(
            {
                "date": s["date"],
                "scene_id": s["scene_id"],
                "platform": s["platform"],
                "cloud_cover_pct": s["cloud_cover_pct"],
                "processing_baseline": s["processing_baseline"],
                "valid_water_pixels": s["valid_water_pixels"],
                "total_water_pixels": total_water_ref,
                "hedley_b2_slope": s["hedley_b2_slope"],
                "hedley_b3_slope": s["hedley_b3_slope"],
                "hedley_b4_slope": s["hedley_b4_slope"],
                "used_in_composite": True,
            }
        )
    manifest_scenes.append(
        {
            "date": processed_single["date"],
            "scene_id": processed_single["scene_id"],
            "platform": processed_single["platform"],
            "cloud_cover_pct": processed_single["cloud_cover_pct"],
            "processing_baseline": processed_single["processing_baseline"],
            "valid_water_pixels": processed_single["valid_water_pixels"],
            "total_water_pixels": total_water_ref,
            "hedley_b2_slope": processed_single["hedley_b2_slope"],
            "hedley_b3_slope": processed_single["hedley_b3_slope"],
            "hedley_b4_slope": processed_single["hedley_b4_slope"],
            "used_in_composite": False,
        }
    )

    manifest = {
        "source": "Microsoft Planetary Computer STAC (sentinel-2-l2a)",
        "mgrs_tile": MGRS_TILE,
        "crs_epsg": TARGET_EPSG,
        "pixel_size_m": PIXEL_SIZE_M,
        "width_px": width_px,
        "height_px": height_px,
        "utm_bounds": utm_bounds,
        "bbox_wgs84": bbox_wgs84,
        "stumpf_n": STUMPF_N,
        "nodata_value": NODATA_VAL,
        "composite_scene_count": len(processed_comp),
        "single_date_scene_id": processed_single["scene_id"],
        "single_date_iso": processed_single["date"],
        "single_date_cloud_pct": processed_single["cloud_cover_pct"],
        "single_date_valid_pixels": int((single_water_mask & np.isfinite(psdb_single)).sum()),
        "single_date_local_std": round(single_std, 6),
        "composite_valid_pixels": total_water_ref,
        "composite_local_std": round(comp_std, 6),
        "noise_reduction_pct": round(noise_reduction_pct, 2),
        "coastal_sanity_composite": comp_sanity,
        "coastal_sanity_single": single_sanity,
        "scenes": manifest_scenes,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("Coastal sanity (composite):", comp_sanity)
    print(
        f"Local 3x3 spatial std: single={single_std:.6f}, composite={comp_std:.6f}, "
        f"noise reduction={noise_reduction_pct:.2f}%"
    )
    print(f"Wrote GeoTIFFs to {geotiff_dir} and manifest to {manifest_path}")


if __name__ == "__main__":
    main()
