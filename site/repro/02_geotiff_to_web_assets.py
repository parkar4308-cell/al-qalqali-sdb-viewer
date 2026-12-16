"""Convert 10 m SDB GeoTIFFs into deterministic 16-bit PNGs, masks, RGB textures, and metadata.

Outputs:
- site/assets/psdb_composite_16bit.png (PIL mode "I;16", 0=land/nodata, 1..65535=shallow high)
- site/assets/psdb_single_16bit.png (PIL mode "I;16", shared scale with composite)
- site/assets/water_mask_composite.png (8-bit "L", 255=water, 0=land/masked)
- site/assets/water_mask_single.png (8-bit "L", 255=water, 0=land/masked)
- site/assets/true_color_composite.png (8-bit "RGB", deterministic gamma stretch)
- site/assets/true_color_single.png (8-bit "RGB", identical deterministic gamma stretch)
- site/data/sdb_metadata.json
- site/repro/{01_gee_sdb_export.py,01b_stac_sdb_export.py,02_geotiff_to_web_assets.py,aoi_al_qalqali.geojson}
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import rasterio


RGB_REFLECTANCE_MAX = 0.30
RGB_GAMMA = 2.2


def encode_psdb_to_uint16(
    psdb: np.ndarray,
    nodata_val: float,
    shared_min: float,
    shared_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Map valid pSDB values linearly to 1..65535 (shallow=high, deep=low; 0=land/nodata)."""
    valid_mask = np.isfinite(psdb) & (psdb != nodata_val)
    clipped = np.clip(psdb, shared_min, shared_max)
    # Smaller pSDB = shallower water -> map to higher uint16 (near 65535)
    norm = (shared_max - clipped) / max(shared_max - shared_min, 1e-9)
    scaled = np.round(1.0 + norm * 65534.0).astype(np.int32)
    scaled = np.clip(scaled, 1, 65535)

    out = np.zeros(psdb.shape, dtype=np.uint16)
    out[valid_mask] = scaled[valid_mask].astype(np.uint16)
    water_mask_u8 = np.where(valid_mask, 255, 0).astype(np.uint8)
    return out, water_mask_u8


def encode_rgb_uint8(rgb_float: np.ndarray) -> np.ndarray:
    """Apply deterministic reflectance-to-sRGB stretch (identical for composite & single)."""
    # rgb_float shape: (3, H, W)
    clipped = np.clip(rgb_float / RGB_REFLECTANCE_MAX, 0.0, 1.0)
    gamma_corrected = np.power(clipped, 1.0 / RGB_GAMMA)
    u8 = np.round(gamma_corrected * 255.0).astype(np.uint8)
    return np.transpose(u8, (1, 2, 0))


def save_png_16bit(arr_u16: np.ndarray, out_path: Path) -> None:
    """Write exact 16-bit grayscale PNG (PIL mode I;16) and verify unique levels."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(arr_u16, mode="I;16")
    img.save(out_path, format="PNG")
    with Image.open(out_path) as check:
        if check.mode != "I;16":
            raise RuntimeError(f"Expected I;16 mode for {out_path}, got {check.mode}")
        unique_count = int(np.unique(np.array(check)).size)
        if unique_count <= 256:
            raise RuntimeError(f"16-bit PNG {out_path} has only {unique_count} unique levels")
        print(f"Verified {out_path.name}: size={check.size}, mode={check.mode}, unique_levels={unique_count}")


def save_png_mode(arr_u8: np.ndarray, mode: str, out_path: Path) -> None:
    """Write 8-bit grayscale ('L') or RGB ('RGB') PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(arr_u8, mode=mode)
    img.save(out_path, format="PNG")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    geotiff_dir = root / "data" / "geotiff"
    manifest_path = root / "data" / "scene_manifest.json"
    aoi_path = root / "data" / "aoi_al_qalqali.geojson"

    assets_dir = root / "site" / "assets"
    site_data_dir = root / "site" / "data"
    repro_dir = root / "site" / "repro"

    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    aoi_json: dict[str, Any] = json.loads(aoi_path.read_text(encoding="utf-8"))
    nodata_val = float(manifest.get("nodata_value", -9999.0))

    with rasterio.open(geotiff_dir / "psdb_composite_10m.tif") as src:
        psdb_comp = src.read(1).astype(np.float64)
        comp_nodata = float(src.nodata) if src.nodata is not None else nodata_val
        width_px, height_px = src.width, src.height

    with rasterio.open(geotiff_dir / "psdb_single_10m.tif") as src:
        psdb_single = src.read(1).astype(np.float64)
        single_nodata = float(src.nodata) if src.nodata is not None else nodata_val

    with rasterio.open(geotiff_dir / "true_color_composite_10m.tif") as src:
        rgb_comp = src.read().astype(np.float64)

    with rasterio.open(geotiff_dir / "true_color_single_10m.tif") as src:
        rgb_single = src.read().astype(np.float64)

    comp_valid_vals = psdb_comp[np.isfinite(psdb_comp) & (psdb_comp != comp_nodata)]
    single_valid_vals = psdb_single[np.isfinite(psdb_single) & (psdb_single != single_nodata)]

    # Shared linear [psdb_min, psdb_max] range across composite & single-date
    # Robust bounds exclude extreme single-pixel edge spikes while keeping exact shared scale
    shared_min = float(min(np.percentile(comp_valid_vals, 0.5), np.percentile(single_valid_vals, 2.0)))
    shared_max = float(max(np.percentile(comp_valid_vals, 99.5), np.percentile(single_valid_vals, 99.0)))

    comp_u16, comp_mask_u8 = encode_psdb_to_uint16(psdb_comp, comp_nodata, shared_min, shared_max)
    single_u16, single_mask_u8 = encode_psdb_to_uint16(psdb_single, single_nodata, shared_min, shared_max)

    save_png_16bit(comp_u16, assets_dir / "psdb_composite_16bit.png")
    save_png_16bit(single_u16, assets_dir / "psdb_single_16bit.png")

    save_png_mode(comp_mask_u8, "L", assets_dir / "water_mask_composite.png")
    save_png_mode(single_mask_u8, "L", assets_dir / "water_mask_single.png")

    save_png_mode(encode_rgb_uint8(rgb_comp), "RGB", assets_dir / "true_color_composite.png")
    save_png_mode(encode_rgb_uint8(rgb_single), "RGB", assets_dir / "true_color_single.png")

    pixel_size_m = float(manifest["pixel_size_m"])
    aoi_props = aoi_json.get("properties", {})

    metadata = {
        "aoi": {
            "label": aoi_props.get("label", "approximate area, not the official boundary"),
            "bbox_wgs84": aoi_json["bbox"],
            "crs_epsg": int(manifest["crs_epsg"]),
            "pixel_size_m": pixel_size_m,
            "width_px": int(width_px),
            "height_px": int(height_px),
            "width_m": round(width_px * pixel_size_m, 2),
            "height_m": round(height_px * pixel_size_m, 2),
            "sources": aoi_props.get("sources", []),
        },
        "provenance": {
            "executed_source": (
                "Official ESA Copernicus Sentinel-2 L2A COGs via Microsoft Planetary Computer "
                "public STAC and SAS token endpoints (scripts/01b_stac_sdb_export.py)"
            ),
            "gee_script_status": (
                "scripts/01_gee_sdb_export.py passed python -m py_compile syntax check; "
                "Earth Engine export did not run because local GEE credentials do not exist."
            ),
            "harmonization_note": (
                "ESA PB 04.00+ radiometric offset harmonization applied: "
                "reflectance = (DN - 1000) / 10000 for post-2022-01-25 scenes, clamped >= 0.0001."
            ),
            "deterministic_only": True,
        },
        "stumpf": {
            "formula": "pSDB = ln(n * B02) / ln(n * B03)",
            "n": 1000,
            "units": "relative depth, not metres",
            "composite_min": round(float(comp_valid_vals.min()), 6),
            "composite_max": round(float(comp_valid_vals.max()), 6),
            "composite_p02": round(float(np.percentile(comp_valid_vals, 2)), 6),
            "composite_p98": round(float(np.percentile(comp_valid_vals, 98)), 6),
            "single_min": round(float(single_valid_vals.min()), 6),
            "single_max": round(float(single_valid_vals.max()), 6),
            "shared_psdb_min": round(shared_min, 6),
            "shared_psdb_max": round(shared_max, 6),
            "uint16_range": [1, 65535],
            "uint16_nodata": 0,
            "uint16_shallow_is_high": True,
            "depth_direction": (
                "Smaller pSDB indicates shallower seabed and larger pSDB indicates deeper seabed. "
                "Both 16-bit PNGs map [shared_psdb_min, shared_psdb_max] linearly to 1..65535 "
                "so shallow seabed is near 65535, deeper seabed is near 1, and 0 is land/nodata."
            ),
            "coastal_sanity_check": manifest["coastal_sanity_composite"],
        },
        "noise_comparison": {
            "single_date_id": manifest["single_date_scene_id"],
            "single_date_iso": manifest["single_date_iso"],
            "single_date_cloud_pct": manifest["single_date_cloud_pct"],
            "single_date_valid_pixels": manifest["single_date_valid_pixels"],
            "single_date_local_std": manifest["single_date_local_std"],
            "composite_valid_pixels": manifest["composite_valid_pixels"],
            "composite_local_std": manifest["composite_local_std"],
            "noise_reduction_pct": manifest["noise_reduction_pct"],
        },
        "scenes": [
            {
                "date": s["date"],
                "scene_id": s["scene_id"],
                "platform": s["platform"],
                "cloud_cover_pct": s["cloud_cover_pct"],
                "valid_water_pixels": s["valid_water_pixels"],
                "total_water_pixels": s["total_water_pixels"],
                "hedley_b2_slope": s["hedley_b2_slope"],
                "hedley_b3_slope": s["hedley_b3_slope"],
                "hedley_b4_slope": s["hedley_b4_slope"],
                "used_in_composite": s["used_in_composite"],
            }
            for s in manifest["scenes"]
        ],
    }

    site_data_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = site_data_dir / "sdb_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote {metadata_path}")

    repro_dir.mkdir(parents=True, exist_ok=True)
    repro_sources = [
        root / "scripts" / "01_gee_sdb_export.py",
        root / "scripts" / "01b_stac_sdb_export.py",
        root / "scripts" / "02_geotiff_to_web_assets.py",
        root / "data" / "aoi_al_qalqali.geojson",
    ]
    for src_path in repro_sources:
        shutil.copy2(src_path, repro_dir / src_path.name)
        print(f"Copied {src_path.name} -> {repro_dir / src_path.name}")


if __name__ == "__main__":
    main()
