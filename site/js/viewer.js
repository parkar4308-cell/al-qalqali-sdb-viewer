import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { fetchPng16 } from './png16.js';

const DEPTH_STOPS = [
  { t: 0.0, rgb: [18, 64, 120] },
  { t: 0.3, rgb: [24, 110, 163] },
  { t: 0.65, rgb: [45, 178, 178] },
  { t: 1.0, rgb: [242, 206, 108] },
];

const LAND_RGB = [126, 134, 128];
const MASKED_WATER_RGB = [58, 71, 82];

function sampleDepthRamp(t) {
  const clamped = Math.max(0, Math.min(1, t));
  for (let i = 0; i < DEPTH_STOPS.length - 1; i += 1) {
    const a = DEPTH_STOPS[i];
    const b = DEPTH_STOPS[i + 1];
    if (clamped >= a.t && clamped <= b.t) {
      const f = (clamped - a.t) / (b.t - a.t);
      return [
        Math.round(a.rgb[0] + (b.rgb[0] - a.rgb[0]) * f),
        Math.round(a.rgb[1] + (b.rgb[1] - a.rgb[1]) * f),
        Math.round(a.rgb[2] + (b.rgb[2] - a.rgb[2]) * f),
      ];
    }
  }
  return DEPTH_STOPS[DEPTH_STOPS.length - 1].rgb;
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load image: ${url}`));
    img.src = url;
  });
}

function extractImageRgba(img, width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, width, height);
  return ctx.getImageData(0, 0, width, height).data;
}

function extractMaskChannel(img, width, height) {
  const rgba = extractImageRgba(img, width, height);
  const mask = new Uint8Array(width * height);
  for (let i = 0; i < mask.length; i += 1) {
    mask[i] = rgba[i * 4];
  }
  return mask;
}

function createTrueColorTexture(img) {
  const tex = new THREE.Texture(img);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

function buildGeneratedTexture({
  width,
  height,
  heightData,
  maskData,
  compositeMaskData,
  trueColorRgba,
  shallowIsHigh,
  mode,
}) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  const imageData = ctx.createImageData(width, height);
  const out = imageData.data;

  const pixelCount = width * height;
  for (let i = 0; i < pixelCount; i += 1) {
    const u16 = heightData[i];
    const isWater = maskData[i] >= 128 && u16 > 0;
    const isLand = compositeMaskData[i] < 128;
    const off = i * 4;

    if (mode === 'depth-ramp') {
      let rgb;
      if (isWater) {
        let t = (u16 - 1) / 65534;
        if (!shallowIsHigh) {
          t = 1 - t;
        }
        rgb = sampleDepthRamp(t);
      } else if (isLand) {
        rgb = LAND_RGB;
      } else {
        rgb = MASKED_WATER_RGB;
      }
      out[off] = rgb[0];
      out[off + 1] = rgb[1];
      out[off + 2] = rgb[2];
      out[off + 3] = 255;
    } else {
      // Blended view: 58% depth ramp + 42% true-colour on valid water; 100% true-colour elsewhere
      if (isWater) {
        let t = (u16 - 1) / 65534;
        if (!shallowIsHigh) {
          t = 1 - t;
        }
        const ramp = sampleDepthRamp(t);
        out[off] = Math.round(ramp[0] * 0.58 + trueColorRgba[off] * 0.42);
        out[off + 1] = Math.round(ramp[1] * 0.58 + trueColorRgba[off + 1] * 0.42);
        out[off + 2] = Math.round(ramp[2] * 0.58 + trueColorRgba[off + 2] * 0.42);
        out[off + 3] = 255;
      } else {
        out[off] = trueColorRgba[off];
        out[off + 1] = trueColorRgba[off + 1];
        out[off + 2] = trueColorRgba[off + 2];
        out[off + 3] = 255;
      }
    }
  }

  ctx.putImageData(imageData, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

export async function initViewer(providedMetadata = null) {
  const viewportEl = document.getElementById('viewer-viewport');
  const canvasEl = document.getElementById('seabed-canvas');
  const statusEl = document.getElementById('viewer-status');
  const sliderEl = document.getElementById('exaggeration-slider');
  const sliderOutputEl = document.getElementById('exaggeration-value');
  const resetBtn = document.getElementById('reset-camera-btn');
  const datasetInputs = document.querySelectorAll('input[name="dataset-source"]');
  const surfaceInputs = document.querySelectorAll('input[name="surface-mode"]');
  const activeStatsEl = document.getElementById('viewer-active-stats');

  if (!viewportEl || !canvasEl) {
    return null;
  }

  const setStatus = (text, isError = false) => {
    if (!statusEl) {
      return;
    }
    statusEl.textContent = text;
    statusEl.hidden = !text;
    statusEl.dataset.state = isError ? 'error' : 'info';
  };

  let metadata = providedMetadata;
  if (!metadata) {
    const metaResp = await fetch('data/sdb_metadata.json');
    if (!metaResp.ok) {
      throw new Error(`HTTP ${metaResp.status} while loading data/sdb_metadata.json`);
    }
    metadata = await metaResp.json();
  }

  setStatus('Loading 16-bit heightmaps and textures...');

  const [
    compHeight,
    singleHeight,
    compMaskImg,
    singleMaskImg,
    compTcImg,
    singleTcImg,
  ] = await Promise.all([
    fetchPng16('assets/psdb_composite_16bit.png'),
    fetchPng16('assets/psdb_single_16bit.png'),
    loadImage('assets/water_mask_composite.png'),
    loadImage('assets/water_mask_single.png'),
    loadImage('assets/true_color_composite.png'),
    loadImage('assets/true_color_single.png'),
  ]);

  const width = compHeight.width;
  const height = compHeight.height;
  if (singleHeight.width !== width || singleHeight.height !== height) {
    throw new Error('Composite and single-date heightmap dimensions do not match.');
  }

  const compMask = extractMaskChannel(compMaskImg, width, height);
  const singleMask = extractMaskChannel(singleMaskImg, width, height);
  const compTcRgba = extractImageRgba(compTcImg, width, height);
  const singleTcRgba = extractImageRgba(singleTcImg, width, height);

  const datasets = {
    composite: {
      label: 'Multi-date composite',
      heightData: compHeight.data,
      maskData: compMask,
      trueColorRgba: compTcRgba,
      trueColorTexture: createTrueColorTexture(compTcImg),
    },
    single: {
      label: 'Single date',
      heightData: singleHeight.data,
      maskData: singleMask,
      trueColorRgba: singleTcRgba,
      trueColorTexture: createTrueColorTexture(singleTcImg),
    },
  };

  const aoi = metadata.aoi || {};
  const widthM = Number(aoi.width_m) || width * 10;
  const heightM = Number(aoi.height_m) || height * 10;
  const maxDimM = Math.max(widthM, heightM);
  const worldW = (widthM / maxDimM) * 100;
  const worldH = (heightM / maxDimM) * 100;
  const baseRelief = 2.8;
  const shallowIsHigh = metadata?.stumpf?.uint16_shallow_is_high !== false;

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({
      canvas: canvasEl,
      antialias: true,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true,
    });
  } catch (err) {
    setStatus('WebGL failed to start in this browser. Enable hardware acceleration or WebGL2.', true);
    throw err;
  }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x091520);

  const camera = new THREE.PerspectiveCamera(42, 16 / 10, 0.2, 800);
  const defaultCamPos = new THREE.Vector3(52, 74, 88);
  const defaultTarget = new THREE.Vector3(0, 1.5, 0);
  camera.position.copy(defaultCamPos);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(defaultTarget);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.maxPolarAngle = Math.PI * 0.485;
  controls.minDistance = 14;
  controls.maxDistance = 240;
  controls.update();

  const hemiLight = new THREE.HemisphereLight(0xdff2ff, 0x1a2c3d, 0.95);
  scene.add(hemiLight);

  const sunLight = new THREE.DirectionalLight(0xfff5e4, 1.35);
  sunLight.position.set(60, 88, 45);
  scene.add(sunLight);

  const rimLight = new THREE.DirectionalLight(0x7cc4e0, 0.45);
  rimLight.position.set(-55, 36, -65);
  scene.add(rimLight);

  const geometry = new THREE.PlaneGeometry(worldW, worldH, width - 1, height - 1);
  const posAttr = geometry.attributes.position;
  const normHeights = new Float32Array(width * height);

  const material = new THREE.MeshStandardMaterial({
    map: datasets.composite.trueColorTexture,
    roughness: 0.86,
    metalness: 0.04,
  });

  const mesh = new THREE.Mesh(geometry, material);
  mesh.rotation.x = -Math.PI / 2;
  scene.add(mesh);

  let activeDatasetKey = 'composite';
  let activeSurfaceMode = 'depth-ramp';
  let exaggeration = Number(sliderEl?.value) || 2.5;
  let generatedTexture = null;

  function recomputeNormHeights(ds) {
    const hData = ds.heightData;
    const mData = ds.maskData;
    const total = width * height;
    for (let i = 0; i < total; i += 1) {
      const u16 = hData[i];
      const isWater = mData[i] >= 128 && u16 > 0;
      const isLand = compMask[i] < 128;
      if (isWater) {
        let t = (u16 - 1) / 65534;
        if (!shallowIsHigh) {
          t = 1 - t;
        }
        normHeights[i] = t;
      } else if (isLand) {
        normHeights[i] = 0.88;
      } else {
        normHeights[i] = 0.0;
      }
    }
  }

  function applyDisplacement() {
    const scale = baseRelief * exaggeration;
    const total = normHeights.length;
    for (let i = 0; i < total; i += 1) {
      posAttr.setZ(i, normHeights[i] * scale);
    }
    posAttr.needsUpdate = true;
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();
  }

  function applySurfaceTexture() {
    const ds = datasets[activeDatasetKey];
    if (generatedTexture) {
      generatedTexture.dispose();
      generatedTexture = null;
    }

    if (activeSurfaceMode === 'true-color') {
      material.map = ds.trueColorTexture;
    } else {
      generatedTexture = buildGeneratedTexture({
        width,
        height,
        heightData: ds.heightData,
        maskData: ds.maskData,
        compositeMaskData: compMask,
        trueColorRgba: ds.trueColorRgba,
        shallowIsHigh,
        mode: activeSurfaceMode,
      });
      material.map = generatedTexture;
    }
    material.needsUpdate = true;
  }

  function updateStatsReadout() {
    if (!activeStatsEl) {
      return;
    }
    const ds = datasets[activeDatasetKey];
    const noise = metadata.noise_comparison || {};
    if (activeDatasetKey === 'composite') {
      const validPx = Number(noise.composite_valid_pixels || 0).toLocaleString('en-US');
      const stdVal = Number(noise.composite_local_std || 0).toFixed(4);
      activeStatsEl.textContent =
        `${ds.label}: ${validPx} valid water pixels, local noise ${stdVal} pSDB units.`;
    } else {
      const validPx = Number(noise.single_date_valid_pixels || 0).toLocaleString('en-US');
      const stdVal = Number(noise.single_date_local_std || 0).toFixed(4);
      const dateIso = noise.single_date_iso || '';
      activeStatsEl.textContent =
        `${ds.label} (${dateIso}): ${validPx} valid water pixels, local noise ${stdVal} pSDB units.`;
    }
  }

  function syncSliderVisuals() {
    if (!sliderEl) {
      return;
    }
    sliderEl.style.setProperty('--attr-min', sliderEl.min || '0.5');
    sliderEl.style.setProperty('--attr-max', sliderEl.max || '8.0');
    sliderEl.style.setProperty('--control-value', sliderEl.value);
    sliderEl.setAttribute('aria-valuetext', `${Number(sliderEl.value).toFixed(1)} times`);
    if (sliderOutputEl) {
      sliderOutputEl.textContent = `${Number(sliderEl.value).toFixed(1)}x`;
    }
  }

  // Initial mesh build
  recomputeNormHeights(datasets[activeDatasetKey]);
  applyDisplacement();
  applySurfaceTexture();
  syncSliderVisuals();
  updateStatsReadout();
  setStatus('');

  canvasEl.dataset.meshReady = 'true';
  canvasEl.dataset.rasterWidth = String(width);
  canvasEl.dataset.rasterHeight = String(height);
  canvasEl.dataset.activeDataset = activeDatasetKey;
  canvasEl.dataset.activeSurface = activeSurfaceMode;

  let displacementRaf = 0;
  sliderEl?.addEventListener('input', () => {
    exaggeration = Number(sliderEl.value);
    syncSliderVisuals();
    if (!displacementRaf) {
      displacementRaf = requestAnimationFrame(() => {
        displacementRaf = 0;
        applyDisplacement();
      });
    }
  });

  datasetInputs.forEach((input) => {
    input.addEventListener('change', () => {
      if (!input.checked) {
        return;
      }
      activeDatasetKey = input.value === 'single' ? 'single' : 'composite';
      canvasEl.dataset.activeDataset = activeDatasetKey;
      recomputeNormHeights(datasets[activeDatasetKey]);
      applyDisplacement();
      applySurfaceTexture();
      updateStatsReadout();
    });
  });

  surfaceInputs.forEach((input) => {
    input.addEventListener('change', () => {
      if (!input.checked) {
        return;
      }
      activeSurfaceMode = input.value;
      canvasEl.dataset.activeSurface = activeSurfaceMode;
      applySurfaceTexture();
    });
  });

  resetBtn?.addEventListener('click', () => {
    camera.position.copy(defaultCamPos);
    controls.target.copy(defaultTarget);
    controls.update();
  });

  function updateRendererSize() {
    const rect = viewportEl.getBoundingClientRect();
    const w = Math.max(300, Math.floor(rect.width));
    const h = Math.max(320, Math.floor(rect.height));
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  }

  updateRendererSize();
  const resizeObserver = new ResizeObserver(updateRendererSize);
  resizeObserver.observe(viewportEl);

  let animFrameId = 0;
  function animate() {
    animFrameId = requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
  }
  animate();

  return {
    renderer,
    scene,
    camera,
    controls,
    dispose() {
      cancelAnimationFrame(animFrameId);
      resizeObserver.disconnect();
      geometry.dispose();
      material.dispose();
      datasets.composite.trueColorTexture.dispose();
      datasets.single.trueColorTexture.dispose();
      if (generatedTexture) {
        generatedTexture.dispose();
      }
      renderer.dispose();
    },
  };
}
