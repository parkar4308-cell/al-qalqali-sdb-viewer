"""Google Earth Engine Sentinel-2 Satellite-Derived Relative Depth export script.

Produces 10 m GeoTIFF exports from COPERNICUS/S2_SR_HARMONIZED over the
Al Qalqali approximate area, not the official boundary (EPSG:32640), using:
- Winter-only dates (Nov-Mar) across the last 3 winters:
  2023-11-01..2024-03-31, 2024-11-01..2025-03-31, 2025-11-01..2026-03-31
- SCL cloud, shadow, cirrus, and nodata masking
- Hedley (2005) sun-glint correction using NIR band B8 over deep water
- Per-pixel median composite of valid winter observations
- NDWI land masking: keep water where (B3 - B8) / (B3 + B8) > 0
- Stumpf (2003) log-ratio relative depth: pSDB = ln(n * B2) / ln(n * B3), n = 1000

Note: Local Earth Engine credentials are not configured in this workspace.
Run `01b_stac_sdb_export.py` to execute the identical deterministic pipeline
against official ESA Copernicus Sentinel-2 L2A COGs via Microsoft Planetary
Computer STAC.
"""

from __future__ import annotations

import json
from pathlib import Path
import ee


BBOX_WGS84 = [56.3400, 25.2805, 56.3950, 25.3650]
TARGET_EPSG = "EPSG:32640"
SCALE_M = 10
STUMPF_N = 1000.0
CLOUD_PCT_MAX = 20

WINTER_WINDOWS = [
    ("2023-11-01", "2024-03-31"),
    ("2024-11-01", "2025-03-31"),
    ("2025-11-01", "2026-03-31"),
]


def load_aoi_geometry(geojson_path: Path) -> ee.Geometry:
    """Load AOI bounding box from data/aoi_al_qalqali.geojson or fallback bbox."""
    if geojson_path.exists():
        data = json.loads(geojson_path.read_text(encoding="utf-8"))
        bbox = data.get("bbox", BBOX_WGS84)
        return ee.Geometry.Rectangle(bbox)
    return ee.Geometry.Rectangle(BBOX_WGS84)


def mask_scl_and_scale(img: ee.Image) -> ee.Image:
    """Mask clouds, shadows, cirrus, snow, and nodata via SCL; scale to reflectance."""
    scl = img.select("SCL")
    # Keep clear classes: 2 (dark features), 4 (vegetation), 5 (bare soils),
    # 6 (water), 7 (unclassified). Exclude 0, 1, 3, 8, 9, 10, 11.
    valid_scl = (
        scl.neq(0)
        .And(scl.neq(1))
        .And(scl.neq(3))
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )
    optical = (
        img.select(["B2", "B3", "B4", "B8"])
        .multiply(0.0001)
        .max(0.0001)
        .updateMask(valid_scl)
    )
    return optical.copyProperties(img, ["system:time_start", "system:index", "CLOUDY_PIXEL_PERCENTAGE"])


def hedley_glint_correction(img: ee.Image, aoi: ee.Geometry) -> ee.Image:
    """Apply Hedley (2005) sun-glint correction using NIR B8 over deep water."""
    ndwi = img.normalizedDifference(["B3", "B8"])
    # Deep optically dark offshore water candidate mask: water & low blue/green/NIR
    deep_water = (
        ndwi.gt(0.1)
        .And(img.select("B3").lt(0.08))
        .And(img.select("B8").lt(0.08))
    )
    b8 = img.select("B8")
    deep_b8 = b8.updateMask(deep_water)

    # Minimum NIR over deep water (R_NIR_min)
    nir_min_dict = deep_b8.reduceRegion(
        reducer=ee.Reducer.percentile([2]),
        geometry=aoi,
        scale=SCALE_M,
        maxPixels=1_000_000,
        bestEffort=True,
    )
    nir_min = ee.Number(ee.Algorithms.If(nir_min_dict.get("B8"), nir_min_dict.get("B8"), 0.005))

    corrected_bands = []
    for band in ["B2", "B3", "B4"]:
        sample = img.select(["B8", band]).updateMask(deep_water)
        reg = sample.reduceRegion(
            reducer=ee.Reducer.linearFit(),
            geometry=aoi,
            scale=SCALE_M,
            maxPixels=1_000_000,
            bestEffort=True,
        )
        slope = ee.Number(ee.Algorithms.If(reg.get("scale"), reg.get("scale"), 0.0))
        slope = slope.max(0.0).min(2.0)
        deglinted = (
            img.select(band)
            .subtract(b8.subtract(nir_min).multiply(slope))
            .max(0.0001)
            .rename(band)
        )
        corrected_bands.append(deglinted)

    return ee.Image.cat(corrected_bands + [b8]).copyProperties(
        img, ["system:time_start", "system:index", "CLOUDY_PIXEL_PERCENTAGE"]
    )


def compute_ndwi_water_mask(img: ee.Image) -> ee.Image:
    """Mask land using NDWI = (B3 - B8) / (B3 + B8); retain water where NDWI > 0."""
    ndwi = img.select("B3").subtract(img.select("B8")).divide(
        img.select("B3").add(img.select("B8"))
    )
    return ndwi.gt(0.0)


def compute_stumpf_psdb(img: ee.Image) -> ee.Image:
    """Calculate Stumpf relative depth: pSDB = ln(n * B2) / ln(n * B3), n = 1000."""
    b2_term = img.select("B2").multiply(STUMPF_N).max(1.0001).log()
    b3_term = img.select("B3").multiply(STUMPF_N).max(1.0001).log()
    return b2_term.divide(b3_term).rename("pSDB")


def build_winter_collection(aoi: ee.Geometry) -> ee.ImageCollection:
    """Filter COPERNICUS/S2_SR_HARMONIZED to the 3 winter windows and <20% cloud."""
    collections = []
    for start_date, end_date in WINTER_WINDOWS:
        col = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(aoi)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", CLOUD_PCT_MAX))
        )
        collections.append(col)

    merged = collections[0].merge(collections[1]).merge(collections[2])
    return merged.map(mask_scl_and_scale).map(lambda img: hedley_glint_correction(img, aoi))


def main() -> None:
    """Initialize Earth Engine and queue 10 m GeoTIFF export tasks."""
    ee.Initialize()

    root = Path(__file__).resolve().parents[1]
    aoi = load_aoi_geometry(root / "data" / "aoi_al_qalqali.geojson")
    collection = build_winter_collection(aoi)

    # Multi-date median composite of de-glinted clear winter observations
    composite = collection.median().clip(aoi)
    water_mask_comp = compute_ndwi_water_mask(composite)
    psdb_composite = compute_stumpf_psdb(composite).updateMask(water_mask_comp)
    true_color_composite = composite.select(["B4", "B3", "B2"])

    # Representative single-date image (first sorted by cloud cover / date)
    single_img = ee.Image(collection.sort("CLOUDY_PIXEL_PERCENTAGE", False).first()).clip(aoi)
    water_mask_single = compute_ndwi_water_mask(single_img)
    psdb_single = compute_stumpf_psdb(single_img).updateMask(water_mask_single)

    export_specs = [
        (psdb_composite.toFloat(), "al_qalqali_psdb_composite_10m"),
        (true_color_composite.toFloat(), "al_qalqali_true_color_composite_10m"),
        (psdb_single.toFloat(), "al_qalqali_psdb_single_10m"),
    ]

    for image, description in export_specs:
        task = ee.batch.Export.image.toDrive(
            image=image,
            description=description,
            folder="al_qalqali_sdb",
            fileNamePrefix=description,
            region=aoi,
            scale=SCALE_M,
            crs=TARGET_EPSG,
            maxPixels=1e9,
            fileFormat="GeoTIFF",
        )
        task.start()
        print(f"Started GEE export task: {description}")


if __name__ == "__main__":
    main()
