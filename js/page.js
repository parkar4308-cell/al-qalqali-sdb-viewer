import { initViewer } from './viewer.js';

function showFileProtocolNotice() {
  const noticeEl = document.getElementById('file-protocol-notice');
  if (noticeEl) {
    noticeEl.hidden = false;
  }
  const statusEl = document.getElementById('viewer-status');
  if (statusEl) {
    statusEl.textContent =
      'Your browser blocks local data requests over file://. Start a local server with: Set-Location site; python -m http.server 8000';
    statusEl.hidden = false;
    statusEl.dataset.state = 'error';
  }
}

function populateAoiSummary(metadata) {
  const aoi = metadata.aoi || {};
  const dimsEl = document.getElementById('aoi-dimensions');
  if (dimsEl && aoi.width_px && aoi.height_px) {
    const wKm = (Number(aoi.width_m || 0) / 1000).toFixed(2);
    const hKm = (Number(aoi.height_m || 0) / 1000).toFixed(2);
    dimsEl.textContent =
      `Grid: ${aoi.width_px} x ${aoi.height_px} pixels at ${aoi.pixel_size_m || 10} m resolution (${wKm} km x ${hKm} km, EPSG:${aoi.crs_epsg || 32640}).`;
  }
}

function populateNoiseComparison(metadata) {
  const summaryEl = document.getElementById('noise-comparison-summary');
  if (!summaryEl) {
    return;
  }
  const nc = metadata.noise_comparison || {};
  const singleStd = Number(nc.single_date_local_std);
  const compStd = Number(nc.composite_local_std);
  const reduction = Number(nc.noise_reduction_pct);
  const singleDate = nc.single_date_iso || nc.single_date_id || 'Single date';
  const sceneCount = Array.isArray(metadata.scenes)
    ? metadata.scenes.filter((s) => s.used_in_composite).length
    : 0;

  if (Number.isFinite(singleStd) && Number.isFinite(compStd) && Number.isFinite(reduction)) {
    summaryEl.textContent =
      `The ${sceneCount}-scene winter composite reduces local spatial noise by ${reduction.toFixed(1)}% (${compStd.toFixed(4)} vs ${singleStd.toFixed(4)} pSDB std on ${singleDate}).`;
  }
}

function populateSyntheticStats(synthMeta) {
  const el = document.getElementById('synthetic-zone-stats');
  if (!el || !synthMeta) {
    return;
  }
  const z = synthMeta.zone_shares_pct || {};
  el.textContent =
    `Synthetic 5 m grid (${synthMeta.width_px} x ${synthMeta.height_px} px, seed ${synthMeta.seed}) generates ` +
    `${Number(z.rocky_headland_wall_pct || 0).toFixed(1)}% rocky headland wall, ` +
    `${Number(z.shallow_coral_shelf_pct || 0).toFixed(1)}% shallow coral shelf, ` +
    `${Number(z.cove_sand_channel_pct || 0).toFixed(1)}% cove sand channel, ` +
    `${Number(z.offshore_drop_off_pct || 0).toFixed(1)}% offshore slope, and ` +
    `${Number(synthMeta.outcrop_count || 0)} 3D reef outcrops.`;
}

function renderIcesat2Scatter(calib) {
  const wrap = document.getElementById('icesat2-scatter-wrap');
  if (!wrap || !calib || !Array.isArray(calib.points) || calib.points.length === 0) {
    return;
  }
  const reg = calib.regression || {};
  const pts = calib.points;

  const xs = pts.map((p) => Number(p.psdb));
  const ys = pts.map((p) => Number(p.icesat2_depth_m));
  const xMin = Math.floor((Math.min(...xs) - 0.015) * 100) / 100;
  const xMax = Math.ceil((Math.max(...xs) + 0.015) * 100) / 100;
  const yMin = 0;
  const yMax = Math.max(12, Math.ceil(Math.max(...ys) + 1));

  const W = 680;
  const H = 330;
  const padL = 62;
  const padR = 26;
  const padT = 26;
  const padB = 48;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const sx = (x) => padL + ((x - xMin) / Math.max(xMax - xMin, 1e-6)) * plotW;
  // Depth increases downward (0 m at top)
  const sy = (y) => padT + ((y - yMin) / Math.max(yMax - yMin, 1e-6)) * plotH;

  const svgNs = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(svgNs, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.setAttribute('class', 'scatter-svg');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-labelledby', 'svg-calib-title svg-calib-desc');

  const titleEl = document.createElementNS(svgNs, 'title');
  titleEl.id = 'svg-calib-title';
  titleEl.textContent = 'Sentinel-2 pSDB vs NASA ICESat-2 ATL03 Depth Calibration';
  svg.appendChild(titleEl);

  const descEl = document.createElementNS(svgNs, 'desc');
  descEl.id = 'svg-calib-desc';
  descEl.textContent = `Scatter plot comparing Sentinel-2 composite pSDB against ${pts.length} refracted ICESat-2 ATL03 seabed points.`;
  svg.appendChild(descEl);

  const addEl = (tag, attrs, text = null) => {
    const el = document.createElementNS(svgNs, tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    if (text !== null) {
      el.textContent = text;
    }
    svg.appendChild(el);
    return el;
  };

  // Background panel
  addEl('rect', { x: padL, y: padT, width: plotW, height: plotH, fill: '#ffffff', stroke: '#cfd9e2', 'stroke-width': 1 });

  // Y-axis depth grid ticks
  for (let d = 0; d <= yMax; d += 2) {
    const yy = sy(d);
    addEl('line', { x1: padL, y1: yy, x2: W - padR, y2: yy, stroke: '#eef3f7', 'stroke-width': 1 });
    addEl('text', { x: padL - 8, y: yy + 4, 'text-anchor': 'end', 'font-size': 11, fill: '#425868' }, `${d} m`);
  }

  // X-axis pSDB ticks (5 ticks)
  for (let i = 0; i <= 4; i += 1) {
    const xv = xMin + ((xMax - xMin) * i) / 4;
    const xx = sx(xv);
    addEl('line', { x1: xx, y1: padT, x2: xx, y2: H - padB, stroke: '#eef3f7', 'stroke-width': 1 });
    addEl('text', { x: xx, y: H - padB + 18, 'text-anchor': 'middle', 'font-size': 11, fill: '#425868' }, xv.toFixed(2));
  }

  // 10 m valid optical depth ceiling line
  const y10 = sy(10);
  addEl('line', {
    x1: padL,
    y1: y10,
    x2: W - padR,
    y2: y10,
    stroke: '#a83c22',
    'stroke-width': 1.5,
    'stroke-dasharray': '5 4',
  });
  addEl('text', { x: padL + 8, y: y10 - 6, 'font-size': 11, 'font-weight': '700', fill: '#a83c22' }, '10 m optical depth ceiling');

  // Fitted regression line clipped geometrically to plot bounds [xMin..xMax, yMin..yMax]
  const m1 = Number(reg.m1 || 0);
  const m0 = Number(reg.m0 || 0);
  let xLine0 = xMin;
  let xLine1 = xMax;
  if (Math.abs(m1) > 1e-6) {
    const xAtYMin = (yMin - m0) / m1;
    const xAtYMax = (yMax - m0) / m1;
    xLine0 = Math.max(xMin, Math.min(xAtYMin, xAtYMax));
    xLine1 = Math.min(xMax, Math.max(xAtYMin, xAtYMax));
  }
  const yLine0 = m1 * xLine0 + m0;
  const yLine1 = m1 * xLine1 + m0;
  addEl('line', {
    x1: sx(xLine0),
    y1: sy(yLine0),
    x2: sx(xLine1),
    y2: sy(yLine1),
    stroke: '#0b6e84',
    'stroke-width': 2.4,
  });

  // Scatter points (outliers first, inliers on top)
  for (const pt of pts) {
    const cx = sx(Number(pt.psdb));
    const cy = sy(Number(pt.icesat2_depth_m));
    if (pt.inlier) {
      addEl('circle', {
        cx,
        cy,
        r: 3.6,
        fill: '#ff6b35',
        'fill-opacity': 0.85,
        stroke: '#7c2208',
        'stroke-width': 0.8,
      });
    } else {
      addEl('circle', {
        cx,
        cy,
        r: 3.2,
        fill: 'none',
        stroke: '#8a99a8',
        'stroke-width': 1.2,
      });
    }
  }

  // Axis titles
  addEl('text', { x: padL + plotW / 2, y: H - 10, 'text-anchor': 'middle', 'font-size': 12, 'font-weight': '700', fill: '#0f2230' }, 'Sentinel-2 Composite pSDB (relative ratio)');
  addEl('text', {
    x: 16,
    y: padT + plotH / 2,
    'text-anchor': 'middle',
    'font-size': 12,
    'font-weight': '700',
    fill: '#0f2230',
    transform: `rotate(-90 16 ${padT + plotH / 2})`,
  }, 'ICESat-2 ATL03 Depth (m)');

  wrap.replaceChildren(svg);
}

function populateIcesat2Calibration(calib) {
  const summaryEl = document.getElementById('icesat2-metrics-summary');
  const tbody = document.getElementById('icesat2-tracks-body');
  if (!calib || !calib.regression) {
    return;
  }
  const reg = calib.regression;
  const stats = calib.calibrated_raster_stats || {};

  if (summaryEl) {
    summaryEl.textContent =
      `Fit: depth = ${Number(reg.m1).toFixed(2)} * pSDB + (${Number(reg.m0).toFixed(2)}) m | ` +
      `R^2 = ${Number(reg.r2).toFixed(4)} | RMSE = ${Number(reg.rmse_m).toFixed(2)} m | ` +
      `5-fold CV RMSE = ${Number(reg.cv5_rmse_m).toFixed(2)} m | ` +
      `Inliers: ${reg.n_inliers}/${reg.n_points} | ` +
      `Valid <= 10 m pixels: ${Number(stats.pixels_within_10m_ceiling || 0).toLocaleString('en-US')}.`;
  }

  renderIcesat2Scatter(calib);

  if (!tbody) {
    return;
  }
  tbody.replaceChildren();
  const tracks = Array.isArray(calib.tracks) ? calib.tracks : [];
  if (tracks.length === 0) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 5;
    td.textContent = 'No ICESat-2 track records exist in icesat2_calibration.json.';
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  for (const t of tracks) {
    const tr = document.createElement('tr');

    const dtTh = document.createElement('th');
    dtTh.scope = 'row';
    dtTh.textContent = t.date || '—';
    tr.appendChild(dtTh);

    const trTd = document.createElement('td');
    trTd.className = 'num-cell';
    trTd.textContent = String(t.track_id || '—');
    tr.appendChild(trTd);

    const beamTd = document.createElement('td');
    beamTd.className = 'mono-cell';
    beamTd.textContent = t.beam_name || '—';
    tr.appendChild(beamTd);

    const surfTd = document.createElement('td');
    surfTd.className = 'num-cell';
    surfTd.textContent = `${Number(t.sea_surface_m || 0).toFixed(2)} m`;
    tr.appendChild(surfTd);

    const ptsTd = document.createElement('td');
    ptsTd.className = 'num-cell';
    ptsTd.textContent = String(t.candidate_points || 0);
    tr.appendChild(ptsTd);

    tbody.appendChild(tr);
  }
}

function populateDataTable(metadata) {
  const tbody = document.getElementById('scenes-table-body');
  const countSummaryEl = document.getElementById('scenes-count-summary');
  const provenanceEl = document.getElementById('provenance-dynamic-note');

  const scenes = Array.isArray(metadata.scenes) ? metadata.scenes : [];
  const compositeCount = scenes.filter((s) => s.used_in_composite).length;

  if (countSummaryEl) {
    countSummaryEl.textContent =
      `This dataset combines ${compositeCount} winter scenes across 2023 to 2026 and includes 1 single-date comparison scene.`;
  }

  if (provenanceEl && metadata.provenance) {
    const p = metadata.provenance;
    const parts = [];
    if (p.executed_source) {
      parts.push(`Source: ${p.executed_source}.`);
    }
    if (p.harmonization_note) {
      parts.push(String(p.harmonization_note));
    }
    if (parts.length > 0) {
      provenanceEl.textContent = parts.join(' ');
    }
  }

  if (!tbody) {
    return;
  }
  tbody.replaceChildren();

  if (scenes.length === 0) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 6;
    td.textContent = 'No scene records exist in sdb_metadata.json.';
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  for (const scene of scenes) {
    const tr = document.createElement('tr');

    const dateTh = document.createElement('th');
    dateTh.scope = 'row';
    dateTh.textContent = scene.date || '—';
    tr.appendChild(dateTh);

    const idTd = document.createElement('td');
    idTd.className = 'mono-cell';
    idTd.textContent = scene.scene_id || '—';
    tr.appendChild(idTd);

    const platformTd = document.createElement('td');
    platformTd.textContent = scene.platform || 'Sentinel-2';
    tr.appendChild(platformTd);

    const cloudTd = document.createElement('td');
    cloudTd.className = 'num-cell';
    cloudTd.textContent =
      scene.cloud_cover_pct !== undefined && scene.cloud_cover_pct !== null
        ? `${Number(scene.cloud_cover_pct).toFixed(2)}%`
        : '—';
    tr.appendChild(cloudTd);

    const validTd = document.createElement('td');
    validTd.className = 'num-cell';
    const validPx = Number(scene.valid_water_pixels || 0);
    const totalPx = Number(scene.total_water_pixels || 0);
    validTd.textContent =
      totalPx > 0
        ? `${validPx.toLocaleString('en-US')} / ${totalPx.toLocaleString('en-US')}`
        : validPx.toLocaleString('en-US');
    tr.appendChild(validTd);

    const roleTd = document.createElement('td');
    const isComp = Boolean(scene.used_in_composite);
    const isSingle = metadata.noise_comparison?.single_date_id === scene.scene_id;
    if (isComp && isSingle) {
      roleTd.textContent = 'Composite and single-date reference';
    } else if (isComp) {
      roleTd.textContent = 'Composite input';
    } else {
      roleTd.textContent = 'Single-date comparison';
    }
    tr.appendChild(roleTd);

    tbody.appendChild(tr);
  }
}

async function main() {
  if (window.location.protocol === 'file:') {
    showFileProtocolNotice();
    return;
  }

  try {
    const [resp, synthResp, calibResp] = await Promise.all([
      fetch('data/sdb_metadata.json'),
      fetch('data/synthetic_seafloor.json'),
      fetch('data/icesat2_calibration.json'),
    ]);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} while loading data/sdb_metadata.json`);
    }
    const metadata = await resp.json();
    const synthMeta = synthResp.ok ? await synthResp.json() : null;
    const calib = calibResp.ok ? await calibResp.json() : null;

    populateAoiSummary(metadata);
    populateNoiseComparison(metadata);
    populateDataTable(metadata);
    populateSyntheticStats(synthMeta);
    populateIcesat2Calibration(calib);

    await initViewer(metadata);
  } catch (err) {
    const statusEl = document.getElementById('viewer-status');
    if (statusEl) {
      statusEl.textContent = `Viewer could not load dataset files: ${err.message}`;
      statusEl.hidden = false;
      statusEl.dataset.state = 'error';
    }
  }
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', main);
} else {
  main();
}
