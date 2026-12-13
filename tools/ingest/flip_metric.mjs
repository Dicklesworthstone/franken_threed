/**
 * Offline Perceptual FLIP-Inspired Image Distance & Visual-Quality Provenance Validator
 * (Bead `F3D-VQ2.2`).
 *
 * Strictly offline / test-harness tooling (0 bytes in shipping browser Wasm/JS bundles).
 * Computes perceptual color + local-contrast edge distance in Oklab space between a
 * candidate RGBA8 image and an INDEPENDENT reference (supersampled, path-traced, or
 * Blender Cycles — NEVER regenerated from the candidate per AGENTS.md Honesty Rule #5).
 */

const srgbToLinear = (u8) => {
  if (!Number.isFinite(u8)) return 0;
  const c = Math.max(0, Math.min(255, u8)) / 255;
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
};

// Björn Ottosson Oklab (perceptually uniform, smooth hue linearity for HDR/AgX comparison)
function linearRgbToOklab(r, g, b) {
  const l = Math.cbrt(Math.max(0, 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b));
  const m = Math.cbrt(Math.max(0, 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b));
  const s = Math.cbrt(Math.max(0, 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b));
  return [
    0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
  ];
}

function lumaBuffer(rgba, width, height) {
  const n = width * height;
  const L = new Float32Array(n);
  const A = new Float32Array(n);
  const B = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const [l, a, b] = linearRgbToOklab(
      srgbToLinear(rgba[o]),
      srgbToLinear(rgba[o + 1]),
      srgbToLinear(rgba[o + 2]),
    );
    L[i] = l;
    A[i] = a;
    B[i] = b;
  }
  return {L, A, B};
}

function sobelMagnitude(ch, w, h, x, y) {
  const at = (ix, iy) => ch[Math.max(0, Math.min(h - 1, iy)) * w + Math.max(0, Math.min(w - 1, ix))];
  const gx =
    -at(x - 1, y - 1) - 2 * at(x - 1, y) - at(x - 1, y + 1) +
    at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1);
  const gy =
    -at(x - 1, y - 1) - 2 * at(x, y - 1) - at(x + 1, y - 1) +
    at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1);
  return Math.hypot(gx, gy) * 0.25;
}

/**
 * Computes FLIP-inspired perceptual distance in `[0, 1]` between two RGBA8 buffers
 * of identical dimensions `(width, height)`, plus exact `maxPixelDiff` and `rmse`.
 */
export function computePerceptualFlipMetrics(referenceRgba, candidateRgba, width, height) {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    throw new Error(`Invalid image dimensions: ${width}x${height}`);
  }
  const expectedLen = width * height * 4;
  if (referenceRgba.length !== expectedLen || candidateRgba.length !== expectedLen) {
    throw new Error(`Expected RGBA8 length ${expectedLen}, got ref=${referenceRgba.length}, cand=${candidateRgba.length}`);
  }

  const refLab = lumaBuffer(referenceRgba, width, height);
  const candLab = lumaBuffer(candidateRgba, width, height);

  let maxPixelDiff = 0;
  let sqErrSum = 0;
  let flipSum = 0;
  let flipMax = 0;
  let nonFiniteCount = 0;
  const n = width * height;
  const errors = new Float32Array(n);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const o = idx * 4;
      for (let c = 0; c < 4; c++) {
        const rv = referenceRgba[o + c];
        const cv = candidateRgba[o + c];
        if (!Number.isFinite(rv) || !Number.isFinite(cv)) {
          nonFiniteCount++;
          continue;
        }
        const diff = Math.abs(rv - cv);
        if (diff > maxPixelDiff) maxPixelDiff = diff;
        if (c < 3) sqErrSum += (diff / 255) ** 2;
      }

      const dL = refLab.L[idx] - candLab.L[idx];
      const dA = refLab.A[idx] - candLab.A[idx];
      const dB = refLab.B[idx] - candLab.B[idx];
      // Color perceptual delta normalized to [0, 1]
      const colorDelta = Math.min(1.0, Math.hypot(dL, dA * 1.4, dB * 1.4));
      // Spatial edge-contrast feature delta (captures aliasing, sharpening, and haloing)
      const edgeDelta = Math.min(
        1.0,
        Math.abs(sobelMagnitude(refLab.L, width, height, x, y) - sobelMagnitude(candLab.L, width, height, x, y)) * 1.5,
      );
      // FLIP-style power combination of color + feature contrast error
      const flip = Math.min(1.0, Math.pow(colorDelta, 0.85) * 0.75 + Math.pow(edgeDelta, 0.85) * 0.25);
      errors[idx] = flip;
      flipSum += flip;
      if (flip > flipMax) flipMax = flip;
    }
  }

  const sorted = Float32Array.from(errors).sort();
  const p95 = sorted[Math.min(n - 1, Math.floor(n * 0.95))];
  const p99 = sorted[Math.min(n - 1, Math.floor(n * 0.99))];

  return Object.freeze({
    width,
    height,
    meanFlip: +(flipSum / n).toFixed(6),
    p95Flip: +p95.toFixed(6),
    p99Flip: +p99.toFixed(6),
    maxFlip: +flipMax.toFixed(6),
    rmseRgb: +Math.sqrt(sqErrSum / (n * 3)).toFixed(6),
    maxPixelDiff,
    nonFiniteCount,
  });
}

/**
 * Downsamples a 2x-supersampled RGBA8 buffer `(2*w, 2*h)` into `(w, h)` in linear light
 * for use as an independent anti-aliased reference image.
 */
export function downsample2xLinearRgba(srcRgba, dstWidth, dstHeight) {
  if (!Number.isInteger(dstWidth) || !Number.isInteger(dstHeight) || dstWidth <= 0 || dstHeight <= 0) {
    throw new Error(`Invalid downsample destination dimensions: ${dstWidth}x${dstHeight}`);
  }
  const srcW = dstWidth * 2;
  const expectedSrcLen = srcW * (dstHeight * 2) * 4;
  if (!srcRgba || srcRgba.length !== expectedSrcLen) {
    throw new Error(`Expected 2x RGBA8 source length ${expectedSrcLen}, got ${srcRgba?.length}`);
  }
  const out = new Uint8ClampedArray(dstWidth * dstHeight * 4);
  const linToSrgb = (v) => {
    const c = Math.max(0, Math.min(1, v));
    const s = c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
    return Math.round(s * 255);
  };
  for (let y = 0; y < dstHeight; y++) {
    for (let x = 0; x < dstWidth; x++) {
      let r = 0, g = 0, b = 0, a = 0;
      for (let dy = 0; dy < 2; dy++) {
        for (let dx = 0; dx < 2; dx++) {
          const o = ((y * 2 + dy) * srcW + (x * 2 + dx)) * 4;
          r += srgbToLinear(srcRgba[o]);
          g += srgbToLinear(srcRgba[o + 1]);
          b += srgbToLinear(srcRgba[o + 2]);
          a += srcRgba[o + 3] / 255;
        }
      }
      const dst = (y * dstWidth + x) * 4;
      out[dst] = linToSrgb(r * 0.25);
      out[dst + 1] = linToSrgb(g * 0.25);
      out[dst + 2] = linToSrgb(b * 0.25);
      out[dst + 3] = Math.round((a * 0.25) * 255);
    }
  }
  return out;
}

/**
 * Validates that archived visual-quality harness provenance honors AGENTS.md Four Promises:
 * non-parity lanes must NEVER claim `isParity: true` or `allowParityBenchmarkClaim: true`.
 */
export function assertVisualQualityEvidenceProvenance(record) {
  if (!record || typeof record !== 'object') {
    throw new Error('VQ_EVIDENCE_INVALID: expected evidence object');
  }
  if (typeof record.browser !== 'string' || !record.browser.length) {
    throw new Error('VQ_EVIDENCE_INVALID: missing browser fingerprint');
  }
  if (!record.honesty || record.honesty.isParity !== false || record.honesty.allowParityBenchmarkClaim !== false) {
    throw new Error('VQ_EVIDENCE_HONESTY_VIOLATION: enhanced visual evidence must assert isParity=false and allowParityBenchmarkClaim=false');
  }
  if (!record.parityNonInterference || record.parityNonInterference.maxPixelDiff !== 0) {
    throw new Error(`VQ_EVIDENCE_PARITY_DRIFT: parity non-interference maxPixelDiff must be 0, got ${record.parityNonInterference?.maxPixelDiff}`);
  }
  return true;
}
