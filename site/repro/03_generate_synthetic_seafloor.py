"""Generate deterministic synthetic seafloor micro-relief and benthic zone masks.

This script anchors every synthetic detail strictly to the measured 10 m
Sentinel-2 composite pSDB surface (data/geotiff/psdb_composite_10m.tif).
It outputs clearly separated files labeled:
"SYNTHETIC + GENERATIVE AI CONCEPT - NOT MEASURED FIELD DATA".

Outputs:
- site/assets/psdb_synthetic_16bit.png (PIL mode "I;16", 2x upsampled 5 m grid)
- site/assets/synthetic_zone_mask.png (RGB uint8: R=rock weight, G=coral shelf weight, B=sand/offshore weight)
- site/data/synthetic_seafloor.json (zone shares, 3D outcrop placements, synthetic transect points)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import rasterio
from scipy import ndimage


DISCLAIMER = "SYNTHETIC + GENERATIVE AI CONCEPT - NOT MEASURED FIELD DATA"
RANDOM_SEED = 42
UPSAMPLE_FACTOR = 2
MAX_OUTCROPS = 210


def fbm_noise(shape: tuple[int, int], rng: np.random.Generator, sigmas: list[float], weights: list[float]) -> np.ndarray:
    """Create deterministic zero-mean unit-std multi-octave Gaussian noise."""
    acc = np.zeros(shape, dtype=np.float64)
    for sigma, weight in zip(sigmas, weights):
        base = rng.standard_normal(shape)
        smooth = ndimage.gaussian_filter(base, sigma=sigma, mode="reflect")
        std = float(np.std(smooth))
        if std > 1e-9:
            smooth /= std
        acc += weight * smooth
    acc_std = float(np.std(acc))
    if acc_std > 1e-9:
        acc /= acc_std
    return acc


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    tif_path = root / "data" / "geotiff" / "psdb_composite_10m.tif"
    meta_path = root / "site" / "data" / "sdb_metadata.json"
    out_png = root / "site" / "assets" / "psdb_synthetic_16bit.png"
    out_zone_png = root / "site" / "assets" / "synthetic_zone_mask.png"
    out_json = root / "site" / "data" / "synthetic_seafloor.json"
    repro_copy = root / "site" / "repro" / "03_generate_synthetic_seafloor.py"

    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    shared_min = float(meta["stumpf"]["shared_psdb_min"])
    shared_max = float(meta["stumpf"]["shared_psdb_max"])
    nodata_val = -9999.0

    with rasterio.open(tif_path) as src:
        psdb_10m = src.read(1).astype(np.float64)
        if src.nodata is not None:
            nodata_val = float(src.nodata)
        pixel_m_10 = float(abs(src.transform.a))

    water_10m = np.isfinite(psdb_10m) & (psdb_10m != nodata_val)
    if not np.any(water_10m):
        raise RuntimeError("No valid water pixels found in psdb_composite_10m.tif")

    # Fill land/nodata smoothly via nearest valid water pixel before cubic zoom
    # so coastal boundary interpolation never pulls in -9999 nodata values.
    _, nearest_idx = ndimage.distance_transform_edt(~water_10m, return_indices=True)
    psdb_filled = psdb_10m[nearest_idx[0], nearest_idx[1]]

    # 2x deterministic cubic upsampling -> 5 m grid
    psdb_up = ndimage.zoom(psdb_filled, UPSAMPLE_FACTOR, order=3)
    water_zoom = ndimage.zoom(water_10m.astype(np.float64), UPSAMPLE_FACTOR, order=1)
    water_up = water_zoom >= 0.5
    h_up, w_up = psdb_up.shape
    pixel_m_up = pixel_m_10 / UPSAMPLE_FACTOR

    # Distance from land in metres on the upsampled 5 m grid
    dist_px = ndimage.distance_transform_edt(water_up)
    dist_m = dist_px * pixel_m_up

    # Local seabed gradient (slope) inside water
    psdb_smooth = ndimage.gaussian_filter(psdb_up, sigma=2.0, mode="reflect")
    gy, gx = np.gradient(psdb_smooth)
    slope = np.hypot(gx, gy)

    rng = np.random.default_rng(RANDOM_SEED)

    # Multi-octave deterministic relief components
    rock_noise = np.abs(fbm_noise((h_up, w_up), rng, [1.6, 3.8, 9.0], [0.55, 0.30, 0.15]))
    coral_noise = fbm_noise((h_up, w_up), rng, [1.2, 2.6, 6.0], [0.60, 0.25, 0.15])
    y_grid, x_grid = np.mgrid[0:h_up, 0:w_up]
    # Wave-oriented sand ripples roughly parallel to coastline (N-S / NW-SE orientation)
    sand_ripples = np.sin(0.55 * x_grid + 0.18 * y_grid + 0.6 * fbm_noise((h_up, w_up), rng, [6.0], [1.0]))

    # Classify 4 deterministic underwater zones inside the water mask
    # Shallow vs offshore thresholds from measured pSDB distribution
    valid_vals = psdb_up[water_up]
    p30 = float(np.percentile(valid_vals, 30))
    p55 = float(np.percentile(valid_vals, 55))
    slope_p72 = float(np.percentile(slope[water_up], 72))

    rocky_wall = water_up & (dist_m <= 280.0) & (slope >= slope_p72) & (psdb_up <= p55)
    coral_shelf = water_up & (~rocky_wall) & (dist_m <= 360.0) & (psdb_up <= p55) & (coral_noise > -0.15)
    sand_channel = water_up & (~rocky_wall) & (~coral_shelf) & ((dist_m <= 420.0) | (psdb_up <= p30))
    offshore_slope = water_up & (~rocky_wall) & (~coral_shelf) & (~sand_channel)

    # Apply zone-specific synthetic micro-relief in pSDB units
    delta = np.zeros_like(psdb_up)
    # Ridged boulders/ledges on rocky walls (raises relief = lowers pSDB)
    delta[rocky_wall] = -0.016 * (rock_noise[rocky_wall] - 0.55)
    # Coral bommie clusters on shallow reef shelf
    delta[coral_shelf] = -0.011 * np.maximum(coral_noise[coral_shelf], -0.4)
    # Gentle carbonate sand ripples in cove channel
    delta[sand_channel] = 0.0028 * sand_ripples[sand_channel]
    # Smooth subtle sediment undulations offshore
    delta[offshore_slope] = 0.0020 * sand_ripples[offshore_slope]

    psdb_synth = np.where(water_up, psdb_up + delta, nodata_val)

    # Encode to 16-bit PNG using the exact shared [shared_min, shared_max] scale
    clipped = np.clip(psdb_synth, shared_min, shared_max)
    norm = (shared_max - clipped) / max(shared_max - shared_min, 1e-9)
    scaled = np.clip(np.round(1.0 + norm * 65534.0), 1, 65535).astype(np.uint16)
    out_u16 = np.where(water_up, scaled, 0).astype(np.uint16)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_u16, mode="I;16").save(out_png, format="PNG")
    with Image.open(out_png) as check_img:
        if check_img.mode != "I;16":
            raise RuntimeError(f"Expected I;16 mode, got {check_img.mode}")
        unique_levels = int(np.unique(np.array(check_img)).size)
        if unique_levels <= 256:
            raise RuntimeError(f"Synthetic 16-bit PNG has only {unique_levels} levels")

    # Build RGB zone weight mask (R=rock wall, G=coral shelf, B=sand/offshore)
    r_w = ndimage.gaussian_filter(rocky_wall.astype(np.float64), sigma=1.4)
    g_w = ndimage.gaussian_filter(coral_shelf.astype(np.float64), sigma=1.4)
    b_w = ndimage.gaussian_filter((sand_channel | offshore_slope).astype(np.float64), sigma=1.4)
    w_sum = np.maximum(r_w + g_w + b_w, 1e-6)
    zone_rgb = np.zeros((h_up, w_up, 3), dtype=np.uint8)
    zone_rgb[water_up, 0] = np.round((r_w[water_up] / w_sum[water_up]) * 255.0).astype(np.uint8)
    zone_rgb[water_up, 1] = np.round((g_w[water_up] / w_sum[water_up]) * 255.0).astype(np.uint8)
    zone_rgb[water_up, 2] = np.round((b_w[water_up] / w_sum[water_up]) * 255.0).astype(np.uint8)
    Image.fromarray(zone_rgb, mode="RGB").save(out_zone_png, format="PNG")

    # Deterministic 3D outcrop placements strictly on rock & coral shelf water pixels
    cand_ys, cand_xs = np.where((rocky_wall | coral_shelf) & (dist_m >= 15.0))
    outcrops: list[dict[str, Any]] = []
    if len(cand_ys) > 0:
        order = rng.permutation(len(cand_ys))
        chosen_pts: list[tuple[int, int]] = []
        min_sep_sq = 5.5 ** 2
        for idx in order:
            cy = int(cand_ys[idx])
            cx = int(cand_xs[idx])
            if any((cy - py) ** 2 + (cx - px) ** 2 < min_sep_sq for py, px in chosen_pts):
                continue
            chosen_pts.append((cy, cx))
            is_rock = bool(rocky_wall[cy, cx])
            kind = "boulder" if is_rock else ("table_coral" if rng.random() > 0.55 else "coral_mound")
            u16_val = int(out_u16[cy, cx])
            outcrops.append(
                {
                    "x_norm": round(cx / max(w_up - 1, 1), 6),
                    "y_norm": round(cy / max(h_up - 1, 1), 6),
                    "z_u16": u16_val,
                    "radius_m": round(float(rng.uniform(4.5, 11.5) if is_rock else rng.uniform(3.2, 8.0)), 2),
                    "height_m": round(float(rng.uniform(3.0, 8.5) if is_rock else rng.uniform(2.2, 5.5)), 2),
                    "yaw_rad": round(float(rng.uniform(0.0, 6.28318)), 4),
                    "kind": kind,
                }
            )
            if len(outcrops) >= MAX_OUTCROPS:
                break

    total_water = int(np.sum(water_up))
    zone_shares = {
        "rocky_headland_wall_pct": round(float(np.sum(rocky_wall) / total_water * 100.0), 2),
        "shallow_coral_shelf_pct": round(float(np.sum(coral_shelf) / total_water * 100.0), 2),
        "cove_sand_channel_pct": round(float(np.sum(sand_channel) / total_water * 100.0), 2),
        "offshore_drop_off_pct": round(float(np.sum(offshore_slope) / total_water * 100.0), 2),
    }

    payload = {
        "synthetic_only": True,
        "disclaimer": DISCLAIMER,
        "seed": RANDOM_SEED,
        "upsample_factor": UPSAMPLE_FACTOR,
        "pixel_size_m": pixel_m_up,
        "width_px": w_up,
        "height_px": h_up,
        "total_water_pixels": total_water,
        "unique_u16_levels": unique_levels,
        "shared_psdb_min": shared_min,
        "shared_psdb_max": shared_max,
        "zone_shares_pct": zone_shares,
        "outcrop_count": len(outcrops),
        "outcrops": outcrops,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    repro_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__), repro_copy)

    print(f"Generated synthetic 16-bit PNG: {out_png} ({w_up}x{h_up}, {unique_levels} unique levels)")
    print(f"Zone shares: {zone_shares}")
    print(f"Outcrops placed: {len(outcrops)}")


if __name__ == "__main__":
    main()
