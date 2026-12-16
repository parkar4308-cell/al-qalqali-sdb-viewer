# Al Qalqali Marine Area 3D Seabed Relative Depth Viewer

Open the live viewer here: [https://parkar4308-cell.github.io/al-qalqali-sdb-viewer/](https://parkar4308-cell.github.io/al-qalqali-sdb-viewer/)

Inspect the source repository here: [https://github.com/parkar4308-cell/al-qalqali-sdb-viewer](https://github.com/parkar4308-cell/al-qalqali-sdb-viewer)

## Area of Interest

* **Label:** `approximate area, not the official boundary`
* **WGS84 Bounding Box:** `[56.3400, 25.2805, 56.3950, 25.3650]`
* **Sources:** OpenStreetMap Relation `12497695` (Khorfakkan), OpenStreetMap `872858693` (Qidfa), and Sharjah Emiri Decree No. 68 of 2025.

## Method and Provenance

* **Relative Units:** All heights show `relative depth, not metres`.
* **Deterministic Processing:** All scripts use deterministic equations only. They do not use generative AI or synthetic terrain.
* **Google Earth Engine Script:** Script `scripts/01_gee_sdb_export.py` defines the `COPERNICUS/S2_SR_HARMONIZED` workflow and awaits local Google Earth Engine authentication.
* **Executed Satellite Pipeline:** Script `scripts/01b_stac_sdb_export.py` runs the identical Stumpf and Hedley equations on official ESA Copernicus Sentinel-2 L2A COGs from Microsoft Planetary Computer STAC.
* **Asset Conversion:** Script `scripts/02_geotiff_to_web_assets.py` converts 10 m `EPSG:32640` GeoTIFF rasters into 16-bit grayscale PNG heightmaps, water masks, RGB textures, and JSON metadata.

## Local Run Instructions (PowerShell 5.1)

Run this command from the repository root to start a local HTTP server:

```powershell
Set-Location site; python -m http.server 8000
```

Open `http://localhost:8000` in your browser.

Run the QA test suite from the repository root:

```powershell
python -m pytest -v
```
