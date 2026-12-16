# Al Qalqali Marine Reserve 3D Seabed Relative Depth Viewer

Open the live viewer here: [https://parkar4308-cell.github.io/al-qalqali-sdb-viewer/](https://parkar4308-cell.github.io/al-qalqali-sdb-viewer/)

Inspect the source repository here: [https://github.com/parkar4308-cell/al-qalqali-sdb-viewer](https://github.com/parkar4308-cell/al-qalqali-sdb-viewer)

## Area of Interest

* **Label:** `approximate area, not the official boundary`
* **WGS84 Bounding Box:** `[56.3660, 25.3210, 56.3910, 25.3440]`
* **Sources:** Al Qalqali Beach Plus Code `7HQR89PG+4X5` (`25.335250 N, 56.377379 E`), OpenStreetMap Relation `12497695` (Khorfakkan), OpenStreetMap `872858693` (Qidfa), and Sharjah Emiri Decree No. 68 of 2025.

## Method and Provenance

* **Relative Units:** Uncalibrated Sentinel-2 heightmaps show `relative depth, not metres`.
* **Deterministic Sentinel-2 Pipeline:** Script `scripts/01b_stac_sdb_export.py` runs Stumpf and Hedley equations on official ESA Copernicus Sentinel-2 L2A COGs via Microsoft Planetary Computer STAC.
* **Google Earth Engine Script:** Script `scripts/01_gee_sdb_export.py` defines the `COPERNICUS/S2_SR_HARMONIZED` export workflow and awaits local Google Earth Engine authentication.
* **Asset Conversion:** Script `scripts/02_geotiff_to_web_assets.py` converts 10 m `EPSG:32640` GeoTIFF rasters into 16-bit grayscale PNG heightmaps, water masks, RGB textures, and JSON metadata.
* **ICESat-2 ATL03 Calibration:** Script `scripts/04_icesat2_calibration.py` queries NASA CMR and NASA OpenAltimetry ATL03 photon returns, applies water refraction correction (`0.74593`), and fits `depth_m = 79.89128 * pSDB - 73.81213` (`R^2 = 0.8876`, `RMSE = 0.748 m`, `97` inliers).
* **Synthetic Underwater Mode:** Script `scripts/03_generate_synthetic_seafloor.py` and the Generative AI textures create a `SYNTHETIC + GENERATIVE AI CONCEPT - NOT MEASURED FIELD DATA` 5 m underwater seafloor layer separate from the measured 10 m product.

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
