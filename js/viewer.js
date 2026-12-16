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

function extractTiledImageRgba(img, width, height, repeats = 5) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const tileW = Math.max(1, Math.ceil(width / repeats));
  const tileH = Math.max(1, Math.ceil(height / repeats));
  for (let ty = 0; ty < repeats; ty += 1) {
    for (let tx = 0; tx < repeats; tx += 1) {
      ctx.drawImage(img, tx * tileW, ty * tileH, tileW, tileH);
    }
  }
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
  landMaskData,
  trueColorRgba,
  genaiRgba,
  zoneRgba,
  shallowIsHigh,
  mode,
  isUnderwater,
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
    const isLand = landMaskData[i] < 128;
    const off = i * 4;

    if (isUnderwater) {
      if (isWater) {
        let t = (u16 - 1) / 65534;
        if (!shallowIsHigh) {
          t = 1 - t;
        }
        const rockW = zoneRgba ? zoneRgba[off] / 255 : 0.2;
        const coralW = zoneRgba ? zoneRgba[off + 1] / 255 : 0.2;
        const sandW = zoneRgba ? zoneRgba[off + 2] / 255 : 0.6;

        if (mode === 'depth-ramp') {
          const ramp = sampleDepthRamp(t);
          const gx = genaiRgba ? genaiRgba[off] : ramp[0];
          const gy = genaiRgba ? genaiRgba[off + 1] : ramp[1];
          const gz = genaiRgba ? genaiRgba[off + 2] : ramp[2];
          out[off] = Math.round(ramp[0] * 0.55 + gx * 0.45);
          out[off + 1] = Math.round(ramp[1] * 0.55 + gy * 0.45);
          out[off + 2] = Math.round(ramp[2] * 0.55 + gz * 0.45);
        } else {
          // Blend GenAI benthic texture with depth attenuation and synthetic zone hues
          const gx = genaiRgba ? genaiRgba[off] : 95;
          const gy = genaiRgba ? genaiRgba[off + 1] : 138;
          const gz = genaiRgba ? genaiRgba[off + 2] : 126;

          const zoneR = rockW * 74 + coralW * 158 + sandW * 204;
          const zoneG = rockW * 82 + coralW * 144 + sandW * 208;
          const zoneB = rockW * 86 + coralW * 102 + sandW * 184;

          const baseR = gx * 0.72 + zoneR * 0.28;
          const baseG = gy * 0.72 + zoneG * 0.28;
          const baseB = gz * 0.72 + zoneB * 0.28;

          // Optical water-column attenuation (red drops fastest with depth)
          const depthFactor = 1.0 - t;
          const attR = Math.max(0.24, 1.0 - depthFactor * 0.76);
          const attG = Math.max(0.55, 1.0 - depthFactor * 0.42);
          const attB = Math.max(0.72, 1.0 - depthFactor * 0.24);

          const blendTc = mode === 'blended' ? 0.22 : 0.08;
          out[off] = Math.min(255, Math.round(baseR * attR * (1 - blendTc) + trueColorRgba[off] * blendTc));
          out[off + 1] = Math.min(255, Math.round(baseG * attG * (1 - blendTc) + trueColorRgba[off + 1] * blendTc));
          out[off + 2] = Math.min(255, Math.round(baseB * attB * (1 - blendTc) + trueColorRgba[off + 2] * blendTc));
        }
        out[off + 3] = 255;
      } else {
        // Real Sentinel-2 rocky Hajar coastal mountains above waterline
        out[off] = trueColorRgba[off];
        out[off + 1] = trueColorRgba[off + 1];
        out[off + 2] = trueColorRgba[off + 2];
        out[off + 3] = 255;
      }
      continue;
    }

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
  const syntheticBadgeEl = document.getElementById('synthetic-canvas-badge');
  const sliderEl = document.getElementById('exaggeration-slider');
  const sliderOutputEl = document.getElementById('exaggeration-value');
  const visibilityGroupEl = document.getElementById('visibility-control-group');
  const visibilitySliderEl = document.getElementById('visibility-slider');
  const visibilityOutputEl = document.getElementById('visibility-value');
  const resetBtn = document.getElementById('reset-camera-btn');
  const diveBtn = document.getElementById('preset-dive-btn');
  const headlandBtn = document.getElementById('preset-headland-btn');
  const togglePinsEl = document.getElementById('toggle-icesat2-pins');
  const calibReadoutEl = document.getElementById('calibrated-range-readout');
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

  setStatus('Loading 16-bit heightmaps and underwater seafloor textures...');

  const [
    compHeight,
    singleHeight,
    synthHeight,
    compMaskImg,
    singleMaskImg,
    compTcImg,
    singleTcImg,
    genaiTexImg,
    zoneMaskImg,
    synthMeta,
    icesatCalib,
  ] = await Promise.all([
    fetchPng16('assets/psdb_composite_16bit.png'),
    fetchPng16('assets/psdb_single_16bit.png'),
    fetchPng16('assets/psdb_synthetic_16bit.png'),
    loadImage('assets/water_mask_composite.png'),
    loadImage('assets/water_mask_single.png'),
    loadImage('assets/true_color_composite.png'),
    loadImage('assets/true_color_single.png'),
    loadImage('assets/genai_seafloor_texture.jpg'),
    loadImage('assets/synthetic_zone_mask.png'),
    fetch('data/synthetic_seafloor.json').then((r) => {
      if (!r.ok) {
        throw new Error(`HTTP ${r.status} while loading data/synthetic_seafloor.json`);
      }
      return r.json();
    }),
    fetch('data/icesat2_calibration.json')
      .then((r) => (r.ok ? r.json() : null))
      .catch(() => null),
  ]);

  const width = compHeight.width;
  const height = compHeight.height;
  if (singleHeight.width !== width || singleHeight.height !== height) {
    throw new Error('Composite and single-date heightmap dimensions do not match.');
  }

  const synthW = synthHeight.width;
  const synthH = synthHeight.height;

  const compMask = extractMaskChannel(compMaskImg, width, height);
  const singleMask = extractMaskChannel(singleMaskImg, width, height);
  const synthMask = new Uint8Array(synthW * synthH);
  for (let i = 0; i < synthMask.length; i += 1) {
    synthMask[i] = synthHeight.data[i] > 0 ? 255 : 0;
  }

  const compTcRgba = extractImageRgba(compTcImg, width, height);
  const singleTcRgba = extractImageRgba(singleTcImg, width, height);
  const synthTcRgba = extractImageRgba(compTcImg, synthW, synthH);
  const genaiRgba = extractTiledImageRgba(genaiTexImg, synthW, synthH, 6);
  const zoneRgba = extractImageRgba(zoneMaskImg, synthW, synthH);

  const datasets = {
    composite: {
      label: 'Multi-date composite',
      width,
      height,
      heightData: compHeight.data,
      maskData: compMask,
      landMaskData: compMask,
      trueColorRgba: compTcRgba,
      trueColorTexture: createTrueColorTexture(compTcImg),
      isUnderwater: false,
    },
    single: {
      label: 'Single date',
      width,
      height,
      heightData: singleHeight.data,
      maskData: singleMask,
      landMaskData: compMask,
      trueColorRgba: singleTcRgba,
      trueColorTexture: createTrueColorTexture(singleTcImg),
      isUnderwater: false,
    },
    underwater: {
      label: 'Underwater seafloor (Synthetic + GenAI)',
      width: synthW,
      height: synthH,
      heightData: synthHeight.data,
      maskData: synthMask,
      landMaskData: synthMask,
      trueColorRgba: synthTcRgba,
      trueColorTexture: null,
      genaiRgba,
      zoneRgba,
      isUnderwater: true,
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
  const orbitalBg = new THREE.Color(0x091520);
  const underwaterBg = new THREE.Color(0x06384d);
  scene.background = orbitalBg;

  const camera = new THREE.PerspectiveCamera(42, 16 / 10, 0.2, 800);
  const defaultCamPos = new THREE.Vector3(46, 62, 74);
  const defaultTarget = new THREE.Vector3(0, 1.5, 0);
  camera.position.copy(defaultCamPos);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(defaultTarget);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.maxPolarAngle = Math.PI * 0.495;
  controls.minDistance = 4;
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

  const measuredGeo = new THREE.PlaneGeometry(worldW, worldH, width - 1, height - 1);
  const syntheticGeo = new THREE.PlaneGeometry(worldW, worldH, synthW - 1, synthH - 1);
  const measuredHeights = new Float32Array(width * height);
  const syntheticHeights = new Float32Array(synthW * synthH);

  const material = new THREE.MeshStandardMaterial({
    map: datasets.composite.trueColorTexture,
    roughness: 0.86,
    metalness: 0.04,
  });

  const mesh = new THREE.Mesh(measuredGeo, material);
  mesh.rotation.x = -Math.PI / 2;
  scene.add(mesh);

  // Translucent sunlit ocean surface above the cove (underwater mode only)
  const waterSurfaceGeo = new THREE.PlaneGeometry(worldW, worldH, 24, 24);
  const waterSurfaceMat = new THREE.MeshStandardMaterial({
    color: 0x3ec6d8,
    roughness: 0.15,
    metalness: 0.1,
    transparent: true,
    opacity: 0.22,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const waterSurfaceMesh = new THREE.Mesh(waterSurfaceGeo, waterSurfaceMat);
  waterSurfaceMesh.rotation.x = -Math.PI / 2;
  waterSurfaceMesh.visible = false;
  scene.add(waterSurfaceMesh);

  // Instanced 3D underwater boulders and coral bommies (underwater mode only)
  const outcrops = Array.isArray(synthMeta.outcrops) ? synthMeta.outcrops : [];
  const boulderItems = outcrops.filter((o) => o.kind === 'boulder');
  const coralItems = outcrops.filter((o) => o.kind !== 'boulder');

  const boulderGeo = new THREE.IcosahedronGeometry(1, 1);
  const boulderMat = new THREE.MeshStandardMaterial({
    color: 0x434a4d,
    roughness: 0.92,
    metalness: 0.04,
    flatShading: true,
  });
  const boulderInst = new THREE.InstancedMesh(boulderGeo, boulderMat, Math.max(1, boulderItems.length));
  boulderInst.count = boulderItems.length;
  boulderInst.visible = false;
  scene.add(boulderInst);

  const coralGeo = new THREE.DodecahedronGeometry(1, 1);
  const coralMat = new THREE.MeshStandardMaterial({
    color: 0x9b8257,
    roughness: 0.84,
    metalness: 0.02,
    flatShading: true,
  });
  const coralInst = new THREE.InstancedMesh(coralGeo, coralMat, Math.max(1, coralItems.length));
  coralInst.count = coralItems.length;
  coralInst.visible = false;
  scene.add(coralInst);

  // Real NASA ICESat-2 ATL03 seabed control points pinned onto the 3D surface
  const icesatPoints = Array.isArray(icesatCalib?.points)
    ? icesatCalib.points.filter((p) => p.inlier)
    : [];
  const pinGeo = new THREE.SphereGeometry(0.42, 10, 8);
  const pinMat = new THREE.MeshStandardMaterial({
    color: 0xff6b35,
    emissive: 0x7c2208,
    emissiveIntensity: 0.55,
    roughness: 0.35,
  });
  const icesatPinsInst = new THREE.InstancedMesh(pinGeo, pinMat, Math.max(1, icesatPoints.length));
  icesatPinsInst.count = icesatPoints.length;
  icesatPinsInst.visible = Boolean(icesatPoints.length > 0 && (togglePinsEl ? togglePinsEl.checked : true));
  scene.add(icesatPinsInst);

  if (calibReadoutEl && icesatCalib?.regression) {
    const reg = icesatCalib.regression;
    calibReadoutEl.textContent =
      `ATL03 fit: depth = ${Number(reg.m1).toFixed(2)} * pSDB + (${Number(reg.m0).toFixed(2)}) m | ` +
      `R^2 = ${Number(reg.r2).toFixed(3)} | RMSE = ${Number(reg.rmse_m).toFixed(2)} m (n=${reg.n_inliers}; valid 0 to 10 m).`;
  }

  // Subtle drifting marine-snow particles in the underwater volume
  const particleCount = 360;
  const particlePos = new Float32Array(particleCount * 3);
  for (let i = 0; i < particleCount; i += 1) {
    // Deterministic LCG-free pseudo-random spread
    const s1 = Math.sin(i * 12.9898) * 43758.5453;
    const s2 = Math.sin(i * 78.233 + 1.3) * 24634.6345;
    const s3 = Math.sin(i * 39.425 + 2.7) * 19534.2341;
    particlePos[i * 3] = ((s1 - Math.floor(s1)) - 0.5) * worldW * 0.9;
    particlePos[i * 3 + 1] = (s2 - Math.floor(s2)) * 18 + 0.5;
    particlePos[i * 3 + 2] = ((s3 - Math.floor(s3)) - 0.5) * worldH * 0.9;
  }
  const particleGeo = new THREE.BufferGeometry();
  particleGeo.setAttribute('position', new THREE.BufferAttribute(particlePos, 3));
  const particleMat = new THREE.PointsMaterial({
    color: 0xb7eef7,
    size: 0.32,
    transparent: true,
    opacity: 0.52,
    depthWrite: false,
  });
  const particles = new THREE.Points(particleGeo, particleMat);
  particles.visible = false;
  scene.add(particles);

  let activeDatasetKey = 'composite';
  let activeSurfaceMode = 'depth-ramp';
  let exaggeration = Number(sliderEl?.value) || 2.5;
  let fogDensity = Number(visibilitySliderEl?.value) || 0.012;
  let generatedTexture = null;

  const dummyObj = new THREE.Object3D();
  const metersToWorld = 100 / maxDimM;
  const sharedMinPsdb = Number(metadata?.stumpf?.shared_psdb_min || 0.8);
  const sharedMaxPsdb = Number(metadata?.stumpf?.shared_psdb_max || 1.2);

  function updateIcesatPinMatrices(scale, ds, normArr) {
    if (icesatPoints.length === 0) {
      return;
    }
    for (let i = 0; i < icesatPoints.length; i += 1) {
      const pt = icesatPoints[i];
      const col = Math.max(0, Math.min(ds.width - 1, Math.round(pt.x_norm * (ds.width - 1))));
      const row = Math.max(0, Math.min(ds.height - 1, Math.round(pt.y_norm * (ds.height - 1))));
      let t = normArr[row * ds.width + col];
      if (!Number.isFinite(t) || ds.maskData[row * ds.width + col] < 128) {
        t = Math.max(0, Math.min(1, (sharedMaxPsdb - Number(pt.psdb)) / Math.max(sharedMaxPsdb - sharedMinPsdb, 1e-9)));
      }
      const wx = (pt.x_norm - 0.5) * worldW;
      const wz = (pt.y_norm - 0.5) * worldH;
      const wy = t * scale + 0.35;
      dummyObj.position.set(wx, wy, wz);
      dummyObj.rotation.set(0, 0, 0);
      dummyObj.scale.set(1, 1, 1);
      dummyObj.updateMatrix();
      icesatPinsInst.setMatrixAt(i, dummyObj.matrix);
    }
    icesatPinsInst.instanceMatrix.needsUpdate = true;
  }

  function updateOutcropMatrices(scale) {
    if (!datasets.underwater.isUnderwater) {
      return;
    }
    const updateGroup = (items, instMesh) => {
      for (let i = 0; i < items.length; i += 1) {
        const item = items[i];
        let t = (item.z_u16 - 1) / 65534;
        if (!shallowIsHigh) {
          t = 1 - t;
        }
        const wx = (item.x_norm - 0.5) * worldW;
        const wz = (item.y_norm - 0.5) * worldH;
        const wy = t * scale;
        const radW = Math.max(0.28, Number(item.radius_m || 6) * metersToWorld * 1.45);
        const hW = Math.max(0.22, Number(item.height_m || 4) * metersToWorld * 0.85 * Math.sqrt(exaggeration));
        dummyObj.position.set(wx, wy + hW * 0.35, wz);
        dummyObj.rotation.set(0, Number(item.yaw_rad || 0), 0);
        if (item.kind === 'table_coral') {
          dummyObj.scale.set(radW * 1.2, hW * 0.48, radW * 1.1);
        } else {
          dummyObj.scale.set(radW, hW, radW * 0.88);
        }
        dummyObj.updateMatrix();
        instMesh.setMatrixAt(i, dummyObj.matrix);
      }
      instMesh.instanceMatrix.needsUpdate = true;
    };

    updateGroup(boulderItems, boulderInst);
    updateGroup(coralItems, coralInst);
    waterSurfaceMesh.position.y = scale * 1.04;
  }

  function recomputeNormHeights(ds) {
    const hData = ds.heightData;
    const mData = ds.maskData;
    const lData = ds.landMaskData;
    const outArr = ds.isUnderwater ? syntheticHeights : measuredHeights;
    const total = ds.width * ds.height;
    for (let i = 0; i < total; i += 1) {
      const u16 = hData[i];
      const isWater = mData[i] >= 128 && u16 > 0;
      const isLand = lData[i] < 128;
      if (isWater) {
        let t = (u16 - 1) / 65534;
        if (!shallowIsHigh) {
          t = 1 - t;
        }
        outArr[i] = t;
      } else if (isLand) {
        outArr[i] = 0.92;
      } else {
        outArr[i] = 0.0;
      }
    }
  }

  function applyDisplacement() {
    const ds = datasets[activeDatasetKey];
    const targetGeo = ds.isUnderwater ? syntheticGeo : measuredGeo;
    const normArr = ds.isUnderwater ? syntheticHeights : measuredHeights;
    if (mesh.geometry !== targetGeo) {
      mesh.geometry = targetGeo;
    }
    const posAttr = targetGeo.attributes.position;
    const scale = baseRelief * exaggeration;
    const total = normArr.length;
    for (let i = 0; i < total; i += 1) {
      posAttr.setZ(i, normArr[i] * scale);
    }
    posAttr.needsUpdate = true;
    targetGeo.computeVertexNormals();
    targetGeo.computeBoundingSphere();

    if (ds.isUnderwater) {
      updateOutcropMatrices(scale);
    }
    updateIcesatPinMatrices(scale, ds, normArr);
  }

  function applySurfaceTexture() {
    const ds = datasets[activeDatasetKey];
    if (generatedTexture) {
      generatedTexture.dispose();
      generatedTexture = null;
    }

    if (!ds.isUnderwater && activeSurfaceMode === 'true-color') {
      material.map = ds.trueColorTexture;
    } else {
      generatedTexture = buildGeneratedTexture({
        width: ds.width,
        height: ds.height,
        heightData: ds.heightData,
        maskData: ds.maskData,
        landMaskData: ds.landMaskData,
        trueColorRgba: ds.trueColorRgba,
        genaiRgba: ds.genaiRgba,
        zoneRgba: ds.zoneRgba,
        shallowIsHigh,
        mode: activeSurfaceMode,
        isUnderwater: ds.isUnderwater,
      });
      material.map = generatedTexture;
    }
    material.needsUpdate = true;
  }

  function syncUnderwaterEnvironment() {
    const isUw = datasets[activeDatasetKey].isUnderwater;
    scene.background = isUw ? underwaterBg : orbitalBg;
    scene.fog = isUw ? new THREE.FogExp2(0x06384d, fogDensity) : null;
    boulderInst.visible = isUw;
    coralInst.visible = isUw;
    waterSurfaceMesh.visible = isUw;
    particles.visible = isUw;
    if (syntheticBadgeEl) {
      syntheticBadgeEl.hidden = !isUw;
    }
    if (visibilityGroupEl) {
      visibilityGroupEl.hidden = !isUw;
    }
    hemiLight.intensity = isUw ? 1.15 : 0.95;
    sunLight.intensity = isUw ? 1.55 : 1.35;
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
    } else if (activeDatasetKey === 'single') {
      const validPx = Number(noise.single_date_valid_pixels || 0).toLocaleString('en-US');
      const stdVal = Number(noise.single_date_local_std || 0).toFixed(4);
      const dateIso = noise.single_date_iso || '';
      activeStatsEl.textContent =
        `${ds.label} (${dateIso}): ${validPx} valid water pixels, local noise ${stdVal} pSDB units.`;
    } else {
      const ocCount = Number(synthMeta.outcrop_count || 0);
      activeStatsEl.textContent =
        `Synthetic + GenAI mode (5 m grid): ${ocCount} procedural outcrops, NOT measured field data.`;
    }
  }

  function syncSliderVisuals() {
    if (sliderEl) {
      sliderEl.style.setProperty('--attr-min', sliderEl.min || '0.5');
      sliderEl.style.setProperty('--attr-max', sliderEl.max || '8.0');
      sliderEl.style.setProperty('--control-value', sliderEl.value);
      sliderEl.setAttribute('aria-valuetext', `${Number(sliderEl.value).toFixed(1)} times`);
      if (sliderOutputEl) {
        sliderOutputEl.textContent = `${Number(sliderEl.value).toFixed(1)}x`;
      }
    }
    if (visibilitySliderEl) {
      visibilitySliderEl.style.setProperty('--attr-min', visibilitySliderEl.min || '0.002');
      visibilitySliderEl.style.setProperty('--attr-max', visibilitySliderEl.max || '0.032');
      visibilitySliderEl.style.setProperty('--control-value', visibilitySliderEl.value);
      if (visibilityOutputEl) {
        visibilityOutputEl.textContent = fogDensity.toFixed(3);
      }
    }
  }

  function switchDataset(nextKey) {
    activeDatasetKey = datasets[nextKey] ? nextKey : 'composite';
    canvasEl.dataset.activeDataset = activeDatasetKey;
    datasetInputs.forEach((inp) => {
      inp.checked = inp.value === activeDatasetKey;
    });
    if (activeDatasetKey === 'underwater' && activeSurfaceMode === 'depth-ramp') {
      // Default to GenAI benthic view when entering underwater mode
      activeSurfaceMode = 'true-color';
      canvasEl.dataset.activeSurface = activeSurfaceMode;
      surfaceInputs.forEach((inp) => {
        inp.checked = inp.value === activeSurfaceMode;
      });
    }
    syncUnderwaterEnvironment();
    recomputeNormHeights(datasets[activeDatasetKey]);
    applyDisplacement();
    applySurfaceTexture();
    updateStatsReadout();
  }

  function focusUnderwaterDive() {
    if (activeDatasetKey !== 'underwater') {
      switchDataset('underwater');
    }
    const scale = baseRelief * exaggeration;
    // Focus near the Al Qalqali cove coral shelf looking toward the northern rocky headland
    const coralRef = coralItems.length > 0 ? coralItems[0] : { x_norm: 0.49, y_norm: 0.42, z_u16: 54000 };
    let t = (coralRef.z_u16 - 1) / 65534;
    if (!shallowIsHigh) {
      t = 1 - t;
    }
    const tx = (coralRef.x_norm - 0.5) * worldW;
    const tz = (coralRef.y_norm - 0.5) * worldH;
    const ty = t * scale + 0.6;
    controls.target.set(tx - 2.0, ty, tz - 2.5);
    camera.position.set(tx + 16.0, ty + 6.5, tz + 14.0);
    controls.update();
  }

  function focusHeadlandWall() {
    if (activeDatasetKey !== 'underwater') {
      switchDataset('underwater');
    }
    const scale = baseRelief * exaggeration;
    controls.target.set(1.0, scale * 0.55, -8.0);
    camera.position.set(28.0, scale * 2.2 + 8.0, 12.0);
    controls.update();
  }

  // Initial mesh build
  syncUnderwaterEnvironment();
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

  visibilitySliderEl?.addEventListener('input', () => {
    fogDensity = Number(visibilitySliderEl.value);
    syncSliderVisuals();
    if (scene.fog) {
      scene.fog.density = fogDensity;
    }
  });

  datasetInputs.forEach((input) => {
    input.addEventListener('change', () => {
      if (!input.checked) {
        return;
      }
      switchDataset(input.value);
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

  diveBtn?.addEventListener('click', focusUnderwaterDive);
  headlandBtn?.addEventListener('click', focusHeadlandWall);
  togglePinsEl?.addEventListener('change', () => {
    icesatPinsInst.visible = Boolean(icesatPoints.length > 0 && togglePinsEl.checked);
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

  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let animFrameId = 0;
  function animate(nowMs = 0) {
    animFrameId = requestAnimationFrame(animate);
    if (!reducedMotion && particles.visible) {
      particles.rotation.y = nowMs * 0.000015;
    }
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
      measuredGeo.dispose();
      syntheticGeo.dispose();
      waterSurfaceGeo.dispose();
      waterSurfaceMat.dispose();
      boulderGeo.dispose();
      boulderMat.dispose();
      coralGeo.dispose();
      coralMat.dispose();
      pinGeo.dispose();
      pinMat.dispose();
      particleGeo.dispose();
      particleMat.dispose();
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
