"""Calibrate Sentinel-2 Stumpf pSDB to metres using NASA ICESat-2 ATL03 tracks.

Fetches real ICESat-2 ATL03 photon returns from:
1. NASA CMR Granule Search (cmr.earthdata.nasa.gov) over the Al Qalqali AOI.
2. NASA NSIDC OpenAltimetry REST API (openaltimetry.earthdatacloud.nasa.gov).

Applies:
- Instantaneous sea-surface peak detection per beam
- Background solar-noise rate estimation in deep water (22..45 m below surface)
- Sliding 0.8 m vertical window seabed-peak photon clustering per coastal cell
- Snell's Law water refraction correction (1.00029 / 1.341, Parrish et al. 2019)
- Robust Huber/soft-L1 regression + MAD outlier rejection + 5-fold CV

Note: External tide-gauge datum reduction and ATL24 granule download
(which requires Earthdata credentials) did not run.

Outputs:
- data/geotiff/depth_calibrated_10m.tif
- site/data/icesat2_calibration.json
- site/repro/04_icesat2_calibration.py
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Transformer
import rasterio
import requests
from scipy.optimize import least_squares


CMR_URL = "https://cmr.earthdata.nasa.gov/search/granules.json"
OPENALT_ATL03_URL = "https://openaltimetry.earthdatacloud.nasa.gov/data/api/icesat2/atl03"

# Parrish et al. (2019) air/water refractive index ratio at 532 nm
REFRACTION_INDEX_AIR = 1.00029
REFRACTION_INDEX_WATER = 1.341
REFRACTION_FACTOR = REFRACTION_INDEX_AIR / REFRACTION_INDEX_WATER  # ~0.74593

VALID_CEILING_M = 10.0
MIN_CALIB_DEPTH_M = 0.6
MAX_CALIB_DEPTH_M = 13.0
NODATA_VAL = -9999.0


def query_cmr_atl03_passes(bbox: list[float], max_passes: int = 30) -> list[tuple[str, int, str]]:
    """Query NASA CMR for ATL03 granules intersecting the Al Qalqali bbox."""
    bbox_str = ",".join(f"{v:.4f}" for v in bbox)
    resp = requests.get(
        CMR_URL,
        params={
            "short_name": "ATL03",
            "bounding_box": bbox_str,
            "page_size": 60,
            "sort_key": "-start_date",
        },
        timeout=30,
    )
    resp.raise_for_status()
    entries = resp.json().get("feed", {}).get("entry", [])

    seen: set[tuple[str, int]] = set()
    passes: list[tuple[str, int, str]] = []
    for entry in entries:
        title = str(entry.get("title", ""))
        m = re.search(r"ATL03_(\d{4})(\d{2})(\d{2})\d+_(\d{4})", title)
        if not m:
            continue
        dt_iso = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        track_id = int(m.group(4))
        key = (dt_iso, track_id)
        if key in seen:
            continue
        seen.add(key)
        passes.append((dt_iso, track_id, title))
        if len(passes) >= max_passes:
            break
    return passes


def fetch_openaltimetry_atl03(dt_iso: str, track_id: int, bbox: list[float]) -> list[dict[str, Any]]:
    """Fetch full-resolution ATL03 photons from NASA OpenAltimetry REST API."""
    w, s, e, n = bbox
    resp = requests.get(
        OPENALT_ATL03_URL,
        params={
            "date": dt_iso,
            "trackId": track_id,
            "minx": w,
            "miny": s,
            "maxx": e,
            "maxy": n,
            "sampling": "false",
            "outputFormat": "json",
            "client": "portal",
        },
        timeout=45,
    )
    if resp.status_code != 200:
        return []
    data = resp.json()
    return data if isinstance(data, list) else []


def extract_seabed_points_from_beam(
    beam_payload: dict[str, Any],
    dt_iso: str,
    track_id: int,
    psdb: np.ndarray,
    tf: rasterio.Affine,
    nodata: float,
    transformer: Transformer,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Extract refracted seabed photon clusters over valid water pixels for one beam."""
    beam_name = str(beam_payload.get("beam_name") or "unknown")
    pts_list: list[list[float]] = []
    for series in beam_payload.get("series", []):
        name = str(series.get("name", ""))
        if name in {"Low", "Medium", "High", "Buffer", "Noise"}:
            pts_list.extend(series.get("data", []))
    if len(pts_list) < 200:
        return [], None

    arr = np.asarray(pts_list, dtype=np.float64)
    lats = arr[:, 0]
    lons = arr[:, 1]
    zs = arr[:, 2]

    xs, ys = transformer.transform(lons, lats)
    cols = np.floor((xs - tf.c) / tf.a).astype(np.int32)
    rows = np.floor((ys - tf.f) / tf.e).astype(np.int32)
    h_grid, w_grid = psdb.shape

    in_bounds = (cols >= 0) & (cols < w_grid) & (rows >= 0) & (rows < h_grid)
    water_hit = np.zeros(len(arr), dtype=bool)
    water_hit[in_bounds] = np.isfinite(psdb[rows[in_bounds], cols[in_bounds]]) & (
        psdb[rows[in_bounds], cols[in_bounds]] != nodata
    )
    if int(water_hit.sum()) < 200:
        return [], None

    w_zs = zs[water_hit]
    w_rows = rows[water_hit]
    w_cols = cols[water_hit]
    w_lons = lons[water_hit]
    w_lats = lats[water_hit]

    # Sea-surface ellipsoid height peak in Arabian Gulf / Gulf of Oman (-29..-21 m)
    surf_cand = w_zs[(w_zs >= -29.0) & (w_zs <= -21.0)]
    if surf_cand.size < 80:
        return [], None

    bins = np.arange(-29.0, -20.75, 0.25)
    hist, edges = np.histogram(surf_cand, bins=bins)
    peak_idx = int(np.argmax(hist))
    if hist[peak_idx] < 40:
        return [], None
    peak_center = 0.5 * (edges[peak_idx] + edges[peak_idx + 1])
    h_surf = float(np.median(surf_cand[np.abs(surf_cand - peak_center) <= 0.6]))

    dz_app = h_surf - w_zs

    # Estimate background solar noise rate (photons per metre per along-track cell)
    # Using deep water band 22..45 m where solar background dominates over seabed signal
    bg_mask = (dz_app >= 22.0) & (dz_app <= 45.0)
    bg_total = int(bg_mask.sum())
    bg_cells = len(set(zip((w_rows[bg_mask] // 2).tolist(), (w_cols[bg_mask] // 2).tolist())))
    n_active_cells = max(len(set(zip((w_rows // 2).tolist(), (w_cols // 2).tolist()))), 1)
    bg_rate_per_m_per_cell = bg_total / (23.0 * max(bg_cells, n_active_cells))
    expected_bg_08m = bg_rate_per_m_per_cell * 0.8

    # Group candidate subsurface photons (0.8..18.0 m apparent depth) into 20 m (2x2 pixel) cells
    sub_mask = (dz_app >= 0.8) & (dz_app <= 18.0)
    if int(sub_mask.sum()) < 5:
        return [], {
            "date": dt_iso,
            "track_id": track_id,
            "beam_name": beam_name,
            "water_photons": int(water_hit.sum()),
            "sea_surface_m": round(h_surf, 3),
            "candidate_points": 0,
        }

    cells: dict[tuple[int, int], list[int]] = {}
    sub_indices = np.where(sub_mask)[0]
    for idx in sub_indices:
        cell_key = (int(w_rows[idx] // 2), int(w_cols[idx] // 2))
        cells.setdefault(cell_key, []).append(int(idx))

    extracted: list[dict[str, Any]] = []
    min_cluster_thresh = max(5.0, 6.0 * expected_bg_08m)

    for (r2, c2), idxs in cells.items():
        if len(idxs) < 5:
            continue
        cell_dz = dz_app[idxs]
        order = np.argsort(cell_dz)
        sorted_dz = cell_dz[order]

        # Sliding 0.8 m vertical window to find tightest seabed cluster
        best_count = 0
        best_slice: np.ndarray | None = None
        right = 0
        for left in range(len(sorted_dz)):
            while right < len(sorted_dz) and sorted_dz[right] - sorted_dz[left] <= 0.8:
                right += 1
            cnt = right - left
            if cnt > best_count:
                best_count = cnt
                best_slice = np.asarray(idxs, dtype=np.int32)[order[left:right]]

        if best_slice is None or best_count < min_cluster_thresh:
            continue

        med_dz_app = float(np.median(dz_app[best_slice]))
        depth_m = med_dz_app * REFRACTION_FACTOR
        if not (MIN_CALIB_DEPTH_M <= depth_m <= MAX_CALIB_DEPTH_M):
            continue

        med_lon = float(np.median(w_lons[best_slice]))
        med_lat = float(np.median(w_lats[best_slice]))
        mx, my = transformer.transform(med_lon, med_lat)
        mcol = int(np.clip(np.floor((mx - tf.c) / tf.a), 0, w_grid - 1))
        mrow = int(np.clip(np.floor((my - tf.f) / tf.e), 0, h_grid - 1))

        val = float(psdb[mrow, mcol])
        if not np.isfinite(val) or val == nodata:
            continue

        extracted.append(
            {
                "date": dt_iso,
                "track_id": track_id,
                "beam_name": beam_name,
                "lon": round(med_lon, 6),
                "lat": round(med_lat, 6),
                "x_norm": round(mcol / max(w_grid - 1, 1), 6),
                "y_norm": round(mrow / max(h_grid - 1, 1), 6),
                "psdb": round(val, 6),
                "apparent_depth_m": round(med_dz_app, 3),
                "icesat2_depth_m": round(depth_m, 3),
                "photon_count": int(best_count),
            }
        )

    track_summary = {
        "date": dt_iso,
        "track_id": track_id,
        "beam_name": beam_name,
        "water_photons": int(water_hit.sum()),
        "sea_surface_m": round(h_surf, 3),
        "bg_rate_per_m": round(bg_rate_per_m_per_cell, 4),
        "candidate_points": len(extracted),
    }
    return extracted, track_summary


def fit_robust_calibration(points: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fit Z = m1 * pSDB + m0 with soft-L1 robust loss, MAD outlier flagging, and 5-fold CV."""
    x = np.array([p["psdb"] for p in points], dtype=np.float64)
    y = np.array([p["icesat2_depth_m"] for p in points], dtype=np.float64)

    # Initial OLS slope/intercept
    slope_init, intercept_init = np.polyfit(x, y, 1)
    res_rob = least_squares(
        lambda params: (params[0] * x + params[1]) - y,
        x0=[slope_init, intercept_init],
        loss="soft_l1",
        f_scale=0.75,
    )
    m1_rob, m0_rob = float(res_rob.x[0]), float(res_rob.x[1])
    resid_rob = y - (m1_rob * x + m0_rob)
    mad = float(np.median(np.abs(resid_rob - np.median(resid_rob))))
    mad_sigma = max(mad * 1.4826, 0.5)
    inlier_thresh = max(1.5, 2.0 * mad_sigma)
    inliers = np.abs(resid_rob) <= inlier_thresh

    xi = x[inliers]
    yi = y[inliers]
    m1, m0 = [float(v) for v in np.polyfit(xi, yi, 1)]
    y_pred_i = m1 * xi + m0
    err_i = yi - y_pred_i
    ss_res = float(np.sum(err_i ** 2))
    ss_tot = float(np.sum((yi - np.mean(yi)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    rmse_m = float(np.sqrt(np.mean(err_i ** 2)))
    mae_m = float(np.mean(np.abs(err_i)))

    # Deterministic 5-fold cross-validation on sorted inliers (strided folds)
    order = np.argsort(xi)
    xi_s, yi_s = xi[order], yi[order]
    cv_sq_errs: list[float] = []
    n_folds = min(5, len(xi_s))
    if n_folds >= 2:
        for fold in range(n_folds):
            val_mask = (np.arange(len(xi_s)) % n_folds) == fold
            tr_mask = ~val_mask
            if tr_mask.sum() >= 2 and val_mask.sum() >= 1:
                fm1, fm0 = np.polyfit(xi_s[tr_mask], yi_s[tr_mask], 1)
                preds = fm1 * xi_s[val_mask] + fm0
                cv_sq_errs.extend(((yi_s[val_mask] - preds) ** 2).tolist())
    cv5_rmse_m = float(np.sqrt(np.mean(cv_sq_errs))) if cv_sq_errs else rmse_m

    enriched_points: list[dict[str, Any]] = []
    for idx, pt in enumerate(points):
        pred = m1 * float(pt["psdb"]) + m0
        enriched_points.append(
            {
                **pt,
                "predicted_depth_m": round(pred, 3),
                "residual_m": round(float(pt["icesat2_depth_m"]) - pred, 3),
                "inlier": bool(inliers[idx]),
            }
        )

    reg = {
        "formula": "depth_m = m1 * pSDB + m0",
        "m1": round(m1, 5),
        "m0": round(m0, 5),
        "r2": round(r2, 4),
        "rmse_m": round(rmse_m, 3),
        "mae_m": round(mae_m, 3),
        "cv5_rmse_m": round(cv5_rmse_m, 3),
        "n_points": int(len(points)),
        "n_inliers": int(inliers.sum()),
        "inlier_threshold_m": round(inlier_thresh, 3),
        "depth_min_m": round(float(np.min(yi)), 2),
        "depth_max_m": round(float(np.max(yi)), 2),
        "valid_ceiling_m": VALID_CEILING_M,
    }
    return reg, enriched_points


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    aoi_path = root / "data" / "aoi_al_qalqali.geojson"
    psdb_tif = root / "data" / "geotiff" / "psdb_composite_10m.tif"
    out_tif = root / "data" / "geotiff" / "depth_calibrated_10m.tif"
    out_json = root / "site" / "data" / "icesat2_calibration.json"
    repro_copy = root / "site" / "repro" / "04_icesat2_calibration.py"

    aoi = json.loads(aoi_path.read_text(encoding="utf-8"))
    bbox = [float(v) for v in aoi["bbox"]]

    with rasterio.open(psdb_tif) as src:
        psdb = src.read(1).astype(np.float64)
        profile = src.profile.copy()
        tf = src.transform
        nodata = float(src.nodata) if src.nodata is not None else NODATA_VAL

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32640", always_xy=True)

    passes = query_cmr_atl03_passes(bbox, max_passes=30)
    print(f"Found {len(passes)} unique CMR ATL03 (date, track) passes over Al Qalqali bbox.")

    all_points: list[dict[str, Any]] = []
    track_summaries: list[dict[str, Any]] = []

    for dt_iso, track_id, title in passes:
        beams = fetch_openaltimetry_atl03(dt_iso, track_id, bbox)
        if not beams:
            continue
        for b in beams:
            pts, summary = extract_seabed_points_from_beam(
                b, dt_iso, track_id, psdb, tf, nodata, transformer
            )
            if summary:
                summary["granule_title"] = title
                track_summaries.append(summary)
                print(
                    f"  {dt_iso} track={track_id} {summary['beam_name']}: "
                    f"water_photons={summary['water_photons']}, surf={summary['sea_surface_m']}m, "
                    f"seabed_pts={summary['candidate_points']}"
                )
            all_points.extend(pts)

    print(f"Total extracted ICESat-2 ATL03 seabed candidate points: {len(all_points)}")
    if len(all_points) < 10:
        raise RuntimeError(f"Insufficient ATL03 seabed points ({len(all_points)}) for calibration.")

    reg, enriched_points = fit_robust_calibration(all_points)
    print("Calibration regression:", json.dumps(reg, indent=2))

    # Write calibrated 10 m GeoTIFF (clamped >= 0.0 on valid water pixels)
    water_mask = np.isfinite(psdb) & (psdb != nodata)
    depth_arr = np.full(psdb.shape, NODATA_VAL, dtype=np.float32)
    depth_valid = np.maximum(reg["m1"] * psdb[water_mask] + reg["m0"], 0.0)
    depth_arr[water_mask] = depth_valid.astype(np.float32)

    out_profile = profile.copy()
    out_profile.update(dtype="float32", count=1, nodata=NODATA_VAL, compress="deflate", tiled=True)
    with rasterio.open(out_tif, "w", **out_profile) as dst:
        dst.write(depth_arr, 1)

    shallow_valid = depth_valid[depth_valid <= VALID_CEILING_M]
    calib_payload = {
        "calibrated": True,
        "product": "ICESat-2 ATL03 photon returns (via NASA CMR + OpenAltimetry REST API)",
        "atl24_status": "Not run; ATL24 granule downloads require NASA Earthdata login credentials.",
        "refraction_index_water": REFRACTION_INDEX_WATER,
        "refraction_factor": round(REFRACTION_FACTOR, 5),
        "tide_note": "Relative to instantaneous sea-surface photon height at each ICESat-2 overpass; external tide-gauge datum reduction did not run.",
        "regression": reg,
        "calibrated_raster_stats": {
            "valid_water_pixels": int(water_mask.sum()),
            "pixels_within_10m_ceiling": int(shallow_valid.size),
            "min_depth_m": round(float(np.min(depth_valid)), 2),
            "median_depth_m": round(float(np.median(depth_valid)), 2),
            "max_depth_m": round(float(np.max(depth_valid)), 2),
        },
        "tracks": [t for t in track_summaries if t["candidate_points"] > 0],
        "points": enriched_points,
    }
    out_json.write_text(json.dumps(calib_payload, indent=2), encoding="utf-8")

    repro_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__), repro_copy)
    print(f"Wrote {out_tif}, {out_json}, and {repro_copy}")


if __name__ == "__main__":
    main()
