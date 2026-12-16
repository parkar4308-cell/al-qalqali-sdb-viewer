/**
 * Deterministic 16-bit grayscale PNG decoder using native DecompressionStream('deflate').
 * Preserves full 16-bit Uint16Array precision (65,536 levels) with no 8-bit downsampling.
 */

const PNG_SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];

function toUint8Array(input) {
  if (input instanceof Uint8Array) {
    return input;
  }
  if (input instanceof ArrayBuffer) {
    return new Uint8Array(input);
  }
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  throw new TypeError('decodePng16 requires an ArrayBuffer or TypedArray.');
}

function concatChunks(chunks, totalLength) {
  const out = new Uint8Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out;
}

async function inflateZlib(compressedBytes) {
  if (typeof DecompressionStream !== 'function') {
    throw new Error('This runtime does not support DecompressionStream.');
  }
  const stream = new DecompressionStream('deflate');
  const writer = stream.writable.getWriter();
  const reader = stream.readable.getReader();

  const writePromise = (async () => {
    await writer.write(compressedBytes);
    await writer.close();
  })();

  const parts = [];
  let total = 0;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      if (value && value.byteLength > 0) {
        parts.push(value);
        total += value.byteLength;
      }
    }
    await writePromise;
  } finally {
    reader.releaseLock();
  }

  return concatChunks(parts, total);
}

function paethPredictor(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) {
    return a;
  }
  if (pb <= pc) {
    return b;
  }
  return c;
}

/**
 * Decode a 16-bit grayscale PNG (colorType 0, bitDepth 16, non-interlaced).
 * Supports PNG scanline filter types 0..4 (None, Sub, Up, Average, Paeth).
 *
 * @param {ArrayBuffer | ArrayBufferView} input
 * @returns {Promise<{width: number, height: number, bitDepth: number, colorType: number, data: Uint16Array}>}
 */
export async function decodePng16(input) {
  const bytes = toUint8Array(input);
  if (bytes.byteLength < 8) {
    throw new Error('PNG file is too short.');
  }
  for (let i = 0; i < 8; i += 1) {
    if (bytes[i] !== PNG_SIGNATURE[i]) {
      throw new Error('Invalid PNG signature.');
    }
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let offset = 8;

  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = -1;
  let compressionMethod = -1;
  let filterMethod = -1;
  let interlaceMethod = -1;
  let seenIhdr = false;

  const idatChunks = [];
  let idatTotalLength = 0;

  while (offset + 12 <= bytes.byteLength) {
    const length = view.getUint32(offset, false);
    const typeOffset = offset + 4;
    const dataOffset = offset + 8;
    const nextOffset = dataOffset + length + 4;

    if (nextOffset > bytes.byteLength) {
      throw new Error('Truncated PNG chunk.');
    }

    const chunkType = String.fromCharCode(
      bytes[typeOffset],
      bytes[typeOffset + 1],
      bytes[typeOffset + 2],
      bytes[typeOffset + 3]
    );

    if (chunkType === 'IHDR') {
      if (length < 13) {
        throw new Error('Invalid IHDR chunk length.');
      }
      width = view.getUint32(dataOffset, false);
      height = view.getUint32(dataOffset + 4, false);
      bitDepth = bytes[dataOffset + 8];
      colorType = bytes[dataOffset + 9];
      compressionMethod = bytes[dataOffset + 10];
      filterMethod = bytes[dataOffset + 11];
      interlaceMethod = bytes[dataOffset + 12];
      seenIhdr = true;
    } else if (chunkType === 'IDAT') {
      const slice = bytes.subarray(dataOffset, dataOffset + length);
      idatChunks.push(slice);
      idatTotalLength += slice.byteLength;
    } else if (chunkType === 'IEND') {
      break;
    }

    offset = nextOffset;
  }

  if (!seenIhdr || width <= 0 || height <= 0) {
    throw new Error('Missing or invalid PNG IHDR header.');
  }
  if (bitDepth !== 16 || colorType !== 0) {
    throw new Error(
      `Expected 16-bit grayscale PNG (bitDepth=16, colorType=0); got bitDepth=${bitDepth}, colorType=${colorType}.`
    );
  }
  if (compressionMethod !== 0 || filterMethod !== 0 || interlaceMethod !== 0) {
    throw new Error(
      `Unsupported PNG encoding flags (compression=${compressionMethod}, filter=${filterMethod}, interlace=${interlaceMethod}).`
    );
  }
  if (idatTotalLength === 0) {
    throw new Error('PNG contains no IDAT chunks.');
  }

  const compressed = concatChunks(idatChunks, idatTotalLength);
  const rawScanlines = await inflateZlib(compressed);

  const bpp = 2; // 16-bit single grayscale channel = 2 bytes per pixel
  const stride = width * bpp;
  const expectedLength = height * (1 + stride);
  if (rawScanlines.byteLength !== expectedLength) {
    throw new Error(
      `Unexpected decompressed PNG size: expected ${expectedLength} bytes, got ${rawScanlines.byteLength}.`
    );
  }

  const pixels = new Uint16Array(width * height);
  let prevRow = null;
  let currRow = new Uint8Array(stride);

  for (let y = 0; y < height; y += 1) {
    const rowStart = y * (1 + stride);
    const filterType = rawScanlines[rowStart];
    const srcOffset = rowStart + 1;

    switch (filterType) {
      case 0: {
        // None
        currRow.set(rawScanlines.subarray(srcOffset, srcOffset + stride));
        break;
      }
      case 1: {
        // Sub
        for (let i = 0; i < stride; i += 1) {
          const left = i >= bpp ? currRow[i - bpp] : 0;
          currRow[i] = (rawScanlines[srcOffset + i] + left) & 0xff;
        }
        break;
      }
      case 2: {
        // Up
        for (let i = 0; i < stride; i += 1) {
          const up = prevRow ? prevRow[i] : 0;
          currRow[i] = (rawScanlines[srcOffset + i] + up) & 0xff;
        }
        break;
      }
      case 3: {
        // Average
        for (let i = 0; i < stride; i += 1) {
          const left = i >= bpp ? currRow[i - bpp] : 0;
          const up = prevRow ? prevRow[i] : 0;
          currRow[i] = (rawScanlines[srcOffset + i] + ((left + up) >> 1)) & 0xff;
        }
        break;
      }
      case 4: {
        // Paeth
        for (let i = 0; i < stride; i += 1) {
          const left = i >= bpp ? currRow[i - bpp] : 0;
          const up = prevRow ? prevRow[i] : 0;
          const upLeft = prevRow && i >= bpp ? prevRow[i - bpp] : 0;
          currRow[i] = (rawScanlines[srcOffset + i] + paethPredictor(left, up, upLeft)) & 0xff;
        }
        break;
      }
      default:
        throw new Error(`Unsupported PNG filter type ${filterType} on row ${y}.`);
    }

    const pixelRowOffset = y * width;
    for (let x = 0; x < width; x += 1) {
      const byteIdx = x * 2;
      pixels[pixelRowOffset + x] = (currRow[byteIdx] << 8) | currRow[byteIdx + 1];
    }

    if (!prevRow) {
      prevRow = new Uint8Array(stride);
    }
    const swap = prevRow;
    prevRow = currRow;
    currRow = swap;
  }

  return {
    width,
    height,
    bitDepth,
    colorType,
    data: pixels,
  };
}

/**
 * Fetch and decode a 16-bit grayscale PNG from a URL.
 *
 * @param {string} url
 * @returns {Promise<{width: number, height: number, bitDepth: number, colorType: number, data: Uint16Array}>}
 */
export async function fetchPng16(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`HTTP ${response.status} while loading ${url}`);
  }
  const buffer = await response.arrayBuffer();
  return decodePng16(buffer);
}
