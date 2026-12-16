"""QA & verification suite for al_qalqali_sdb_viewer."""

from __future__ import annotations

import functools
import http.server
import json
import os
import py_compile
import re
import socketserver
import subprocess
import threading
import urllib.request
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest
import rasterio
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SITE_DIR = ROOT / "site"
DATA_DIR = ROOT / "data"
GEOTIFF_DIR = DATA_DIR / "geotiff"
SCRIPTS_DIR = ROOT / "scripts"

# Construct forbidden phrase regexes via string concatenation so the literal
# phrases never appear anywhere in test code either.
FORBIDDEN_PHRASE_1 = re.compile(
    ("hab" + "itat") + r"[\s_-]+" + "map",
    re.IGNORECASE,
)
FORBIDDEN_PHRASE_2 = re.compile(
    ("bath" + "ymetry") + r"[\s_-]+" + "in" + r"[\s_-]+" + "metres",
    re.IGNORECASE,
)

SCAN_EXTENSIONS = {".html", ".css", ".js", ".py", ".json", ".geojson", ".md"}
WINTER_RANGES = [
    (date(2023, 11, 1), date(2024, 3, 31)),
    (date(2024, 11, 1), date(2025, 3, 31)),
    (date(2025, 11, 1), date(2026, 3, 31)),
]


class _ProseExtractor(HTMLParser):
    """Extract visible prose blocks, scripts, links, and code snippets from HTML."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_code_depth = 0
        self._in_prose_depth = 0
        self.prose_blocks: list[str] = []
        self.code_blocks: list[str] = []
        self.all_visible_text: list[str] = []
        self.hrefs: list[str] = []
        self.srcs: list[str] = []
        self.importmap_json: list[str] = []
        self._in_importmap = False
        self._current_prose: list[str] = []
        self._current_code: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "script":
            if attr_map.get("type") == "importmap":
                self._in_importmap = True
            else:
                self._skip_depth += 1
            if "src" in attr_map and attr_map["src"]:
                self.srcs.append(attr_map["src"])
            return
        if tag in {"style", "svg"}:
            self._skip_depth += 1
            return
        if tag == "link" and "href" in attr_map and attr_map["href"]:
            self.hrefs.append(attr_map["href"])
        if tag == "a" and "href" in attr_map and attr_map["href"]:
            self.hrefs.append(attr_map["href"])
        if tag in {"img", "source"} and "src" in attr_map and attr_map["src"]:
            self.srcs.append(attr_map["src"])
        if tag in {"code", "pre", "kbd", "samp"}:
            self._in_code_depth += 1
        if tag in {"p", "li"} and self._skip_depth == 0:
            if self._in_prose_depth == 0:
                self._current_prose = []
            self._in_prose_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            if self._in_importmap:
                self._in_importmap = False
            elif self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if tag in {"style", "svg"}:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if tag in {"code", "pre", "kbd", "samp"}:
            if self._in_code_depth > 0:
                self._in_code_depth -= 1
                if self._in_code_depth == 0 and self._current_code:
                    self.code_blocks.append("".join(self._current_code).strip())
                    self._current_code = []
        if tag in {"p", "li"} and self._in_prose_depth > 0:
            self._in_prose_depth -= 1
            if self._in_prose_depth == 0 and self._current_prose:
                text = re.sub(r"\s+", " ", "".join(self._current_prose)).strip()
                if text:
                    self.prose_blocks.append(text)
                self._current_prose = []

    def handle_data(self, data: str) -> None:
        if self._in_importmap:
            self.importmap_json.append(data)
            return
        if self._skip_depth > 0:
            return
        self.all_visible_text.append(data)
        if self._in_code_depth > 0:
            self._current_code.append(data)
        elif self._in_prose_depth > 0:
            self._current_prose.append(data)


def _iter_project_files() -> list[Path]:
    files: list[Path] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in {"node_modules", "__pycache__", ".git", ".pytest_cache"} for part in path.parts):
            continue
        if path.suffix.lower() in SCAN_EXTENSIONS:
            files.append(path)
    return sorted(files)


def test_zero_forbidden_phrases_across_project() -> None:
    hits: list[str] = []
    for path in _iter_project_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        for idx, line in enumerate(text.splitlines(), start=1):
            if FORBIDDEN_PHRASE_1.search(line) or FORBIDDEN_PHRASE_2.search(line):
                hits.append(f"{path.relative_to(ROOT)}:{idx}: {line.strip()}")
    assert not hits, "Forbidden phrases found:\n" + "\n".join(hits)


def test_zero_double_ampersand_in_powershell_docs() -> None:
    hits: list[str] = []
    index_html = SITE_DIR / "index.html"
    assert index_html.exists(), "site/index.html missing"
    parser = _ProseExtractor()
    parser.feed(index_html.read_text(encoding="utf-8"))
    for block in parser.code_blocks + parser.prose_blocks:
        if "&&" in block:
            hits.append(f"site/index.html: {block}")

    for md_path in ROOT.glob("*.md"):
        for idx, line in enumerate(md_path.read_text(encoding="utf-8").splitlines(), start=1):
            if "&&" in line:
                hits.append(f"{md_path.name}:{idx}: {line.strip()}")

    for py_path in SCRIPTS_DIR.glob("*.py"):
        for idx, line in enumerate(py_path.read_text(encoding="utf-8").splitlines(), start=1):
            if "&&" in line:
                hits.append(f"scripts/{py_path.name}:{idx}: {line.strip()}")

    assert not hits, "PowerShell '&&' found (must use ';'):\n" + "\n".join(hits)


def test_gee_script_compiles_and_contains_required_pipeline() -> None:
    gee_script = SCRIPTS_DIR / "01_gee_sdb_export.py"
    assert gee_script.exists(), "scripts/01_gee_sdb_export.py missing"
    py_compile.compile(str(gee_script), doraise=True)

    src = gee_script.read_text(encoding="utf-8")
    assert "COPERNICUS/S2_SR_HARMONIZED" in src
    assert "SCL" in src
    assert re.search(r"hedley", src, re.IGNORECASE), "Missing Hedley glint correction"
    assert "B8" in src, "Missing NIR B8 for Hedley / NDWI"
    assert "NDWI" in src.upper(), "Missing NDWI land mask"
    assert re.search(r"1000", src) and "B2" in src and "B3" in src
    assert re.search(r"log|ln", src, re.IGNORECASE), "Missing Stumpf log-ratio"
    # Verify 3 winter ranges are defined
    for yr in ("2023-11", "2024-03", "2024-11", "2025-03", "2025-11", "2026-03"):
        assert yr in src, f"Missing winter date marker {yr} in 01_gee_sdb_export.py"


def test_geotiffs_exist_10m_epsg32640_finite() -> None:
    expected = [
        "psdb_composite_10m.tif",
        "psdb_single_10m.tif",
        "true_color_composite_10m.tif",
        "true_color_single_10m.tif",
        "depth_calibrated_10m.tif",
    ]
    shapes: set[tuple[int, int]] = set()
    for name in expected:
        tif_path = GEOTIFF_DIR / name
        assert tif_path.exists(), f"Missing GeoTIFF: {tif_path}"
        with rasterio.open(tif_path) as ds:
            assert ds.crs is not None and ds.crs.to_epsg() == 32640, (
                f"{name} CRS is {ds.crs}, expected EPSG:32640"
            )
            assert abs(ds.res[0] - 10.0) < 1e-6 and abs(ds.res[1] - 10.0) < 1e-6, (
                f"{name} pixel resolution is {ds.res}, expected (10.0, 10.0)"
            )
            shapes.add((ds.height, ds.width))
            data = ds.read()
            assert not np.isinf(data).any(), f"{name} contains +/-Inf values"
            if ds.nodata is not None and not np.isnan(ds.nodata):
                valid = data != ds.nodata
            else:
                valid = ~np.isnan(data)
            assert int(valid.sum()) > 0, f"{name} has zero valid finite pixels"
            assert np.isfinite(data[valid]).all(), f"{name} contains non-finite values"
    assert len(shapes) == 1, f"GeoTIFF dimensions do not match across outputs: {shapes}"


def test_16bit_pngs_and_web_assets() -> None:
    comp_png = SITE_DIR / "assets" / "psdb_composite_16bit.png"
    sing_png = SITE_DIR / "assets" / "psdb_single_16bit.png"
    synth_png = SITE_DIR / "assets" / "psdb_synthetic_16bit.png"
    dims: set[tuple[int, int]] = set()

    for png_path in (comp_png, sing_png, synth_png):
        assert png_path.exists(), f"Missing 16-bit PNG: {png_path}"
        with Image.open(png_path) as im:
            assert im.mode == "I;16", f"{png_path.name} mode is {im.mode}, expected 'I;16'"
            if png_path != synth_png:
                dims.add(im.size)
            arr = np.array(im, dtype=np.uint16)
            unique_vals = len(np.unique(arr))
            assert unique_vals > 256, (
                f"{png_path.name} only has {unique_vals} unique values (expected > 256 for genuine 16-bit)"
            )

    for aux_name in (
        "water_mask_composite.png",
        "water_mask_single.png",
        "true_color_composite.png",
        "true_color_single.png",
    ):
        aux_path = SITE_DIR / "assets" / aux_name
        assert aux_path.exists(), f"Missing web asset: {aux_path}"
        with Image.open(aux_path) as im:
            dims.add(im.size)

    assert len(dims) == 1, f"Web asset dimensions mismatch: {dims}"

    for synth_aux in ("synthetic_zone_mask.png", "genai_seafloor_texture.jpg", "genai_underwater_concept.jpg"):
        p = SITE_DIR / "assets" / synth_aux
        assert p.exists() and p.stat().st_size > 1024, f"Missing or empty synthetic/GenAI asset: {p}"


def test_png16_js_matches_pil_pixel_for_pixel() -> None:
    png16_js = SITE_DIR / "js" / "png16.js"
    assert png16_js.exists(), "site/js/png16.js missing"

    for asset_name in ("psdb_composite_16bit.png", "psdb_single_16bit.png", "psdb_synthetic_16bit.png"):
        png_path = SITE_DIR / "assets" / asset_name
        with Image.open(png_path) as im:
            expected = np.array(im, dtype=np.uint16)
        height, width = expected.shape

        node_script = """
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

const [jsPath, pngPath] = process.argv.slice(1);
const mod = await import(pathToFileURL(jsPath).href);
const fn = mod.decodePng16 || mod.parsePng16 || mod.loadPng16 || mod.default || Object.values(mod).find(v => typeof v === 'function');
if (!fn) {
  throw new Error('No decoder function exported from ' + jsPath + ' (exports: ' + Object.keys(mod).join(',') + ')');
}
const buf = fs.readFileSync(pngPath);
const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
const res = await fn(ab);
const out = {
  width: res.width,
  height: res.height,
  isUint16: res.data instanceof Uint16Array,
  len: res.data ? res.data.length : 0,
  b64: Buffer.from(res.data.buffer, res.data.byteOffset, res.data.byteLength).toString('base64'),
};
process.stdout.write(JSON.stringify(out));
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", node_script, str(png16_js), str(png_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Node png16.js failed on {asset_name}:\n{proc.stderr}"
        payload = json.loads(proc.stdout)
        assert payload["isUint16"] is True, "png16.js did not return a Uint16Array"
        assert payload["width"] == width and payload["height"] == height
        import base64

        raw_bytes = base64.b64decode(payload["b64"])
        actual = np.frombuffer(raw_bytes, dtype="<u2").reshape((height, width))
        assert np.array_equal(actual, expected), (
            f"Pixel mismatch between png16.js and Python PIL for {asset_name}! "
            f"max_diff={int(np.max(np.abs(actual.astype(np.int32) - expected.astype(np.int32))))}"
        )


def test_sdb_metadata_schema_and_winter_dates() -> None:
    meta_path = SITE_DIR / "data" / "sdb_metadata.json"
    assert meta_path.exists(), "site/data/sdb_metadata.json missing"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    for key in ("aoi", "provenance", "stumpf", "noise_comparison", "scenes"):
        assert key in meta, f"Missing top-level key '{key}' in sdb_metadata.json"

    aoi = meta["aoi"]
    for k in ("label", "bbox_wgs84", "crs_epsg", "pixel_size_m", "width_px", "height_px", "width_m", "height_m", "sources"):
        assert k in aoi, f"Missing aoi.{k}"
    assert "approximate area, not the official boundary" in aoi["label"].lower()
    assert aoi["bbox_wgs84"] == [56.366, 25.321, 56.391, 25.344]
    assert aoi["crs_epsg"] == 32640
    assert aoi["pixel_size_m"] == 10

    synth_meta_path = SITE_DIR / "data" / "synthetic_seafloor.json"
    assert synth_meta_path.exists(), "site/data/synthetic_seafloor.json missing"
    synth_meta = json.loads(synth_meta_path.read_text(encoding="utf-8"))
    assert synth_meta.get("synthetic_only") is True
    assert "not measured field data" in str(synth_meta.get("disclaimer", "")).lower()
    assert int(synth_meta.get("outcrop_count", 0)) >= 100

    calib_path = SITE_DIR / "data" / "icesat2_calibration.json"
    assert calib_path.exists(), "site/data/icesat2_calibration.json missing"
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    assert calib.get("calibrated") is True
    reg = calib["regression"]
    assert float(reg["m1"]) > 0
    assert float(reg["r2"]) >= 0.60
    assert int(reg["n_inliers"]) >= 50
    assert float(reg["rmse_m"]) > 0
    for pt in calib["points"]:
        assert 56.366 <= float(pt["lon"]) <= 56.391
        assert 25.321 <= float(pt["lat"]) <= 25.344

    prov = meta["provenance"]
    for k in ("executed_source", "gee_script_status", "harmonization_note", "deterministic_only"):
        assert k in prov, f"Missing provenance.{k}"
    assert prov["deterministic_only"] is True

    stumpf = meta["stumpf"]
    for k in (
        "formula",
        "n",
        "units",
        "composite_min",
        "composite_max",
        "composite_p02",
        "composite_p98",
        "single_min",
        "single_max",
        "uint16_range",
        "uint16_nodata",
        "uint16_shallow_is_high",
        "coastal_sanity_check",
    ):
        assert k in stumpf, f"Missing stumpf.{k}"
    assert "relative depth, not metres" in stumpf["units"].lower()
    assert stumpf["n"] == 1000

    noise = meta["noise_comparison"]
    for k in (
        "single_date_id",
        "single_date_iso",
        "single_date_cloud_pct",
        "single_date_valid_pixels",
        "single_date_local_std",
        "composite_valid_pixels",
        "composite_local_std",
        "noise_reduction_pct",
    ):
        assert k in noise, f"Missing noise_comparison.{k}"
    assert noise["composite_valid_pixels"] > 0
    assert noise["single_date_valid_pixels"] > 0
    assert noise["composite_local_std"] < noise["single_date_local_std"]
    assert noise["noise_reduction_pct"] > 0

    scenes = meta["scenes"]
    assert isinstance(scenes, list) and len(scenes) >= 12, f"Expected >= 12 scenes, got {len(scenes)}"
    winters_seen: set[int] = set()
    for sc in scenes:
        for k in (
            "date",
            "scene_id",
            "platform",
            "cloud_cover_pct",
            "valid_water_pixels",
            "total_water_pixels",
            "hedley_b2_slope",
            "hedley_b3_slope",
            "hedley_b4_slope",
            "used_in_composite",
        ):
            assert k in sc, f"Missing scene.{k} in {sc}"
        d = date.fromisoformat(sc["date"][:10])
        assert d.month in {11, 12, 1, 2, 3}, f"Non-winter scene date found: {sc['date']}"
        matched_winter = [idx for idx, (start, end) in enumerate(WINTER_RANGES) if start <= d <= end]
        assert matched_winter, f"Scene date {sc['date']} outside last 3 winter windows"
        winters_seen.update(matched_winter)
        assert sc["valid_water_pixels"] > 0, f"Scene {sc['scene_id']} has 0 valid water pixels"
    assert len(winters_seen) == 3, f"Expected scenes spanning all 3 winters, only saw indices {winters_seen}"


def test_index_html_required_sections_and_content() -> None:
    index_html = SITE_DIR / "index.html"
    raw = index_html.read_text(encoding="utf-8")
    low = raw.lower()

    assert "approximate area, not the official boundary" in low
    assert "relative depth, not metres" in low
    assert "68 of 2025" in low
    assert "openstreetmap" in low

    # 7 sections
    for section_marker in (
        "viewer",
        "method",
        "data",
        "limits",
        "in-field",
        "icesat-2",
        "reproduc",
    ):
        assert section_marker in low, f"Missing section marker '{section_marker}' in index.html"

    # 4 required limits
    assert "coral head" in low
    assert "10 m" in low
    assert "relative" in low and "calibrat" in low
    assert "bleaching" in low and "live coral" in low and "dead coral" in low

    # 4 in-field data items
    assert "deep trekker revolution" in low
    assert "laser" in low
    assert "usbl" in low
    assert "diver transect" in low and "scale bar" in low and "gps" in low

    # ICESat-2 ATL24 / ATL03 + explicitly not run
    assert "atl24" in low and "atl03" in low
    assert "not run" in low or "did not run" in low

    # Working repro links
    for rel in (
        "repro/01_gee_sdb_export.py",
        "repro/01b_stac_sdb_export.py",
        "repro/02_geotiff_to_web_assets.py",
        "repro/03_generate_synthetic_seafloor.py",
        "repro/04_icesat2_calibration.py",
        "repro/aoi_al_qalqali.geojson",
    ):
        assert rel in raw, f"Missing repro link '{rel}' in index.html"
        assert (SITE_DIR / rel).exists(), f"Missing target file site/{rel}"
    assert "synthetic + generative ai concept" in low
    assert "7hqr89pg+4x5" in low


def test_asd_ste100_style_audit() -> None:
    index_html = SITE_DIR / "index.html"
    parser = _ProseExtractor()
    parser.feed(index_html.read_text(encoding="utf-8"))

    # Common passive-voice participles following be-verbs in technical prose.
    passive_re = re.compile(
        r"\b(?:is|are|was|were|be|been|being)\s+(?:not\s+|now\s+|only\s+|also\s+)?("
        r"[a-z]+ed|built|shown|made|done|run|set|kept|taken|given|written|drawn|"
        r"found|seen|held|split|put|cut|read|sent|known|chosen|broken|driven|"
        r"bound|brought|bought|caught|felt|fought|forgot|forgotten|gotten|"
        r"grown|heard|hidden|hit|hurt|laid|led|left|lent|let|lit|lost|meant|"
        r"met|paid|proven|quit|rid|risen|sought|sold|shaken|shone|shot|shut|"
        r"slid|spoken|spent|spun|spread|stood|stolen|stuck|struck|sworn|"
        r"swept|swum|taught|thought|thrown|told|understood|woken|worn|won|wound"
        r")\b",
        re.IGNORECASE,
    )
    # Predicate adjectives that legitimately follow "is/are" in active-voice statements
    allowed_predicates = {
        "valid",
        "relative",
        "high",
        "low",
        "clear",
        "shallow",
        "deep",
        "approximate",
        "calibrated",  # e.g. "depth is relative, not calibrated" -> wait, check context!
    }

    passive_hits: list[str] = []
    long_sentence_hits: list[str] = []

    for block in parser.prose_blocks:
        for match in passive_re.finditer(block):
            word = match.group(1).lower()
            # Allow "is not calibrated" / "not calibrated" only if predicate adjective in limit statement
            if word in allowed_predicates:
                continue
            passive_hits.append(f"Passive '{match.group(0)}' in: {block}")

        # Split sentences conservatively (avoid splitting on decimals like 0.5x or 25.3 N or No. 68)
        prose_for_len = re.sub(r"\([^)]*\d+\.\d+[^)]*\)", "", block)
        prose_for_len = re.sub(r"\bNo\.\s+\d+", "No 68", prose_for_len)
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", prose_for_len)
        for sent in sentences:
            words = re.findall(r"[A-Za-z][A-Za-z0-9'-]*", sent)
            if len(words) > 28:
                long_sentence_hits.append(f"Long sentence ({len(words)} words): {sent}")
            if sent.count(";") >= 2:
                long_sentence_hits.append(f"Multi-clause ';' run-on: {sent}")

    issues = passive_hits + long_sentence_hits
    assert not issues, "ASD-STE100 style issues found in site/index.html:\n" + "\n".join(issues)


def test_local_http_server_all_assets_200() -> None:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(SITE_DIR))

    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(SITE_DIR), **kwargs)

        def log_message(self, format: str, *args) -> None:
            pass

    class _ThreadingTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    with _ThreadingTCPServer(("127.0.0.1", 0), _QuietHandler) as httpd:
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}/"
            index_raw = urllib.request.urlopen(base + "index.html", timeout=5).read().decode("utf-8")
            parser = _ProseExtractor()
            parser.feed(index_raw)

            paths_to_check: set[str] = {
                "index.html",
                "styles.css",
                "js/png16.js",
                "js/viewer.js",
                "js/page.js",
                "data/sdb_metadata.json",
                "data/synthetic_seafloor.json",
                "data/icesat2_calibration.json",
                "assets/psdb_composite_16bit.png",
                "assets/psdb_single_16bit.png",
                "assets/psdb_synthetic_16bit.png",
                "assets/synthetic_zone_mask.png",
                "assets/genai_seafloor_texture.jpg",
                "assets/genai_underwater_concept.jpg",
                "assets/water_mask_composite.png",
                "assets/water_mask_single.png",
                "assets/true_color_composite.png",
                "assets/true_color_single.png",
                "repro/01_gee_sdb_export.py",
                "repro/01b_stac_sdb_export.py",
                "repro/02_geotiff_to_web_assets.py",
                "repro/03_generate_synthetic_seafloor.py",
                "repro/04_icesat2_calibration.py",
                "repro/aoi_al_qalqali.geojson",
            }
            for p in parser.hrefs + parser.srcs:
                if p.startswith(("http://", "https://", "#", "mailto:", "data:")):
                    continue
                paths_to_check.add(p.lstrip("./"))
            if parser.importmap_json:
                imap = json.loads("".join(parser.importmap_json))
                for val in imap.get("imports", {}).values():
                    if isinstance(val, str) and not val.startswith(("http://", "https://")):
                        paths_to_check.add(val.lstrip("./"))

            failures: list[str] = []
            for rel in sorted(paths_to_check):
                url = base + rel
                try:
                    with urllib.request.urlopen(url, timeout=5) as resp:
                        if resp.status != 200:
                            failures.append(f"{rel}: HTTP {resp.status}")
                        elif len(resp.read()) == 0:
                            failures.append(f"{rel}: empty body")
                except Exception as exc:
                    failures.append(f"{rel}: {exc}")
            assert not failures, "HTTP 200 asset check failures:\n" + "\n".join(failures)
        finally:
            httpd.shutdown()
