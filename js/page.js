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
    const [resp, synthResp] = await Promise.all([
      fetch('data/sdb_metadata.json'),
      fetch('data/synthetic_seafloor.json'),
    ]);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} while loading data/sdb_metadata.json`);
    }
    const metadata = await resp.json();
    const synthMeta = synthResp.ok ? await synthResp.json() : null;

    populateAoiSummary(metadata);
    populateNoiseComparison(metadata);
    populateDataTable(metadata);
    populateSyntheticStats(synthMeta);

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
