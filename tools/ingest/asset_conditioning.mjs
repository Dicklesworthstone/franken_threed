/**
 * Opt-in texture conditioning (`--visual-preset studio|cinematic`, `F3D-VQ2.19`).
 * The live uploader also runs these filters on eligible source updates.
 * Offline defaults mirror `crates/f3d-assets/src/texture_conditioning.rs`
 * (with offline MikkTSpace tangent generation in `crates/f3d-assets/src/mesh_opt.rs`):
 * - Toksvig / vMF normal-map variance folding into roughness mips `1..N`
 * - Coverage-preserving alpha-test (`MASK`) mipmaps across mips `1..N`
 * - sRGB-correct Kaiser-windowed mipmap filtering (linear light, optional alpha-weighted RGB)
 *
 * Honesty & Parity Contract:
 * Strictly inactive under `--visual-preset parity` (untouched source bytes & digests).
 */

export const ASSET_CONDITIONING_POLICY = Object.freeze({
  optInOnly: true,
  isParity: false,
  allowParityBenchmarkClaim: false,
  presets: Object.freeze(['studio', 'cinematic']),
});

export function srgbToLinear(c) {
  const s = Math.max(0, Math.min(1, c));
  return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
}

export function linearToSrgb(c) {
  const l = Math.max(0, Math.min(1, c));
  return l <= 0.0031308 ? l * 12.92 : 1.055 * Math.pow(l, 1 / 2.4) - 0.055;
}

export function srgbU8ToLinear(v) {
  return srgbToLinear(v / 255);
}

export function linearToSrgbU8(v) {
  if (!Number.isFinite(v)) return 0;
  return Math.max(0, Math.min(255, Math.round(linearToSrgb(v) * 255)));
}

function roundU8(v) {
  if (!Number.isFinite(v)) return 0;
  return Math.max(0, Math.min(255, Math.round(Math.max(0, Math.min(1, v)) * 255)));
}

export function besselI0(x) {
  const half = x * 0.5;
  const half2 = half * half;
  let sum = 1.0;
  let term = 1.0;
  for (let k = 1; k <= 16; k++) {
    term *= half2 / (k * k);
    sum += term;
    if (term < 1e-8 * sum) break;
  }
  return sum;
}

export function kaiserSincWeight(x, radius = 3.0, alpha = 4.0) {
  const ax = Math.abs(x);
  if (ax >= radius || radius <= 0) return 0;
  const sinc = ax < 1e-6 ? 1.0 : Math.sin(Math.PI * ax) / (Math.PI * ax);
  const r = ax / radius;
  const inside = Math.max(0, 1 - r * r);
  return (sinc * besselI0(alpha * Math.sqrt(inside))) / Math.max(besselI0(alpha), 1e-6);
}

export function downsampleKaiserOnce(src, {
  alpha = 4.0,
  radius = 3.0,
  isSrgb = true,
  wrapX = true,
  wrapY = true,
  alphaWeightedRgb = false,
} = {}) {
  const sw = src.width;
  const sh = src.height;
  const dw = Math.max(1, sw >> 1);
  const dh = Math.max(1, sh >> 1);
  const data = src.data;
  const lin = new Float32Array(sw * sh * 4);
  for (let i = 0; i < sw * sh; i++) {
    const o = i * 4;
    const a = data[o + 3] / 255;
    const r = isSrgb ? srgbU8ToLinear(data[o]) : data[o] / 255;
    const g = isSrgb ? srgbU8ToLinear(data[o + 1]) : data[o + 1] / 255;
    const b = isSrgb ? srgbU8ToLinear(data[o + 2]) : data[o + 2] / 255;
    lin[o] = alphaWeightedRgb ? r * a : r;
    lin[o + 1] = alphaWeightedRgb ? g * a : g;
    lin[o + 2] = alphaWeightedRgb ? b * a : b;
    lin[o + 3] = a;
  }

  const scaleX = sw / dw;
  const supX = radius * Math.max(1, scaleX);
  const horiz = new Float32Array(dw * sh * 4);
  for (let y = 0; y < sh; y++) {
    const rowSrc = y * sw;
    const rowDst = y * dw;
    for (let dx = 0; dx < dw; dx++) {
      const center = (dx + 0.5) * scaleX - 0.5;
      const kMin = Math.floor(center - supX) - 1;
      const kMax = Math.ceil(center + supX) + 1;
      let r = 0, g = 0, b = 0, a = 0, wSum = 0;
      for (let sx = kMin; sx <= kMax; sx++) {
        const w = kaiserSincWeight((sx - center) / Math.max(1, scaleX), radius, alpha);
        if (w === 0) continue;
        const cx = wrapX ? ((sx % sw) + sw) % sw : Math.max(0, Math.min(sw - 1, sx));
        const o = (rowSrc + cx) * 4;
        r += lin[o] * w;
        g += lin[o + 1] * w;
        b += lin[o + 2] * w;
        a += lin[o + 3] * w;
        wSum += w;
      }
      const inv = Math.abs(wSum) > 1e-6 ? 1 / wSum : 0;
      const doff = (rowDst + dx) * 4;
      horiz[doff] = r * inv;
      horiz[doff + 1] = g * inv;
      horiz[doff + 2] = b * inv;
      horiz[doff + 3] = a * inv;
    }
  }

  const scaleY = sh / dh;
  const supY = radius * Math.max(1, scaleY);
  const out = new Uint8Array(dw * dh * 4);
  for (let dy = 0; dy < dh; dy++) {
    const center = (dy + 0.5) * scaleY - 0.5;
    const kMin = Math.floor(center - supY) - 1;
    const kMax = Math.ceil(center + supY) + 1;
    for (let dx = 0; dx < dw; dx++) {
      let r = 0, g = 0, b = 0, a = 0, wSum = 0;
      for (let sy = kMin; sy <= kMax; sy++) {
        const w = kaiserSincWeight((sy - center) / Math.max(1, scaleY), radius, alpha);
        if (w === 0) continue;
        const cy = wrapY ? ((sy % sh) + sh) % sh : Math.max(0, Math.min(sh - 1, sy));
        const o = (cy * dw + dx) * 4;
        r += horiz[o] * w;
        g += horiz[o + 1] * w;
        b += horiz[o + 2] * w;
        a += horiz[o + 3] * w;
        wSum += w;
      }
      const inv = Math.abs(wSum) > 1e-6 ? 1 / wSum : 0;
      const aClamped = Math.max(0, Math.min(1, a * inv));
      let rf = r * inv, gf = g * inv, bf = b * inv;
      if (alphaWeightedRgb) {
        if (aClamped > 1e-4) { rf /= aClamped; gf /= aClamped; bf /= aClamped; }
        else { rf = gf = bf = 0; }
      }
      const doff = (dy * dw + dx) * 4;
      out[doff] = isSrgb ? linearToSrgbU8(rf) : roundU8(rf);
      out[doff + 1] = isSrgb ? linearToSrgbU8(gf) : roundU8(gf);
      out[doff + 2] = isSrgb ? linearToSrgbU8(bf) : roundU8(bf);
      out[doff + 3] = roundU8(aClamped);
    }
  }
  return { width: dw, height: dh, data: out };
}

export function generateKaiserMipChain(base, opts = {}) {
  const levels = [{ width: base.width, height: base.height, data: new Uint8Array(base.data) }];
  const maxLevels = opts.maxLevels ?? 32;
  while (levels.length < maxLevels) {
    const prev = levels[levels.length - 1];
    if (prev.width === 1 && prev.height === 1) break;
    levels.push(downsampleKaiserOnce(prev, opts));
  }
  return levels;
}

export function foldToksvigRoughnessScalar(baseRoughness, nAvgLen) {
  const r = Math.max(0, Math.min(1, baseRoughness));
  const len = Math.max(0, Math.min(1, nAvgLen));
  if (len >= 1 - 1e-6) return r;
  const sigma2 = Math.max(0, Math.min(4, (1 - len) / Math.max(len, 1e-4)));
  const r2 = r * r;
  return Math.pow(Math.max(0, Math.min(1, r2 * r2 + 2 * sigma2)), 0.25);
}

/**
 * Folds sub-texel normal-map variance from `normalBase` into glTF metallic-roughness
 * mips `1..N` (Green channel), leaving mip 0 and flat-normal maps bit-identical.
 */
export function foldToksvigNormalVarianceMips(normalBase, roughnessBase, { wrapX = true, wrapY = true } = {}) {
  const levels = generateKaiserMipChain(roughnessBase, { isSrgb: false, wrapX, wrapY });
  const nw = normalBase.width;
  const nh = normalBase.height;
  const unitN = new Float32Array(nw * nh * 3);
  for (let i = 0; i < nw * nh; i++) {
    const o = i * 4;
    const x = (normalBase.data[o] / 255) * 2 - 1;
    const y = (normalBase.data[o + 1] / 255) * 2 - 1;
    const z = (normalBase.data[o + 2] / 255) * 2 - 1;
    const l = Math.hypot(x, y, z);
    unitN[i * 3] = l > 1e-6 ? x / l : 0;
    unitN[i * 3 + 1] = l > 1e-6 ? y / l : 0;
    unitN[i * 3 + 2] = l > 1e-6 ? z / l : 1;
  }

  for (let lvl = 1; lvl < levels.length; lvl++) {
    const mip = levels[lvl];
    const mw = mip.width;
    const mh = mip.height;
    for (let y = 0; y < mh; y++) {
      const y0 = Math.floor((y * nh) / mh);
      const y1 = Math.min(nh, Math.max(y0 + 1, Math.floor(((y + 1) * nh) / mh)));
      for (let x = 0; x < mw; x++) {
        const x0 = Math.floor((x * nw) / mw);
        const x1 = Math.min(nw, Math.max(x0 + 1, Math.floor(((x + 1) * nw) / mw)));
        let sx = 0, sy = 0, sz = 0, cnt = 0;
        for (let py = y0; py < y1; py++) {
          for (let px = x0; px < x1; px++) {
            const ni = (py * nw + px) * 3;
            sx += unitN[ni];
            sy += unitN[ni + 1];
            sz += unitN[ni + 2];
            cnt++;
          }
        }
        if (cnt === 0) continue;
        const avgLen = Math.min(1, Math.hypot(sx / cnt, sy / cnt, sz / cnt));
        if (avgLen >= 1 - 1e-5) continue;
        const idx = (y * mw + x) * 4;
        const rU8 = mip.data[idx + 1];
        const folded = roundU8(foldToksvigRoughnessScalar(rU8 / 255, avgLen));
        mip.data[idx + 1] = Math.max(rU8, folded);
      }
    }
  }
  return levels;
}

export function measureAlphaCoverage(img, alphaTest = 0.5) {
  const n = img.width * img.height;
  if (n === 0) return 0;
  const thresh = roundU8(alphaTest);
  let cov = 0;
  for (let i = 0; i < n; i++) {
    if (img.data[i * 4 + 3] >= thresh) cov++;
  }
  return cov / n;
}

/**
 * Generates coverage-preserving alpha-test (`MASK`) mipmaps with alpha-weighted
 * sRGB Kaiser RGB filtering and bisection alpha scaling per mip `1..N`.
 */
export function generateCoveragePreservingAlphaMips(base, {
  alphaTest = 0.5,
  shaderCutoff = false,
  isSrgb = true,
  wrapX = true,
  wrapY = true,
} = {}) {
  const levels = generateKaiserMipChain(base, { isSrgb, wrapX, wrapY, alphaWeightedRgb: true });
  // The live shader discards sampled alpha below its f32 cutoff. Use the
  // first passing UNORM8 value, including exact ties and opaque-only masks.
  const cutoff = Math.fround(alphaTest);
  const lower = Math.floor(cutoff * 255);
  const thresh = shaderCutoff ? lower + Number(Math.fround(lower / 255) < cutoff)
    : roundU8(Math.max(1 / 255, Math.min(254 / 255, alphaTest)));
  const targetCov = measureAlphaCoverage(base, thresh / 255);
  if (targetCov <= 0 || targetCov >= 1) return levels;

  for (let lvl = 1; lvl < levels.length; lvl++) {
    const mip = levels[lvl];
    const n = mip.width * mip.height;
    const rawA = new Float32Array(n);
    for (let i = 0; i < n; i++) rawA[i] = mip.data[i * 4 + 3] / 255;
    const evalCov = (s) => {
      let c = 0;
      for (let i = 0; i < n; i++) if (roundU8(rawA[i] * s) >= thresh) c++;
      return c / n;
    };
    let lo = 0.0625, hi = 16.0, bestScale = 1.0, bestErr = Math.abs(evalCov(1.0) - targetCov);
    for (let it = 0; it < 24; it++) {
      const mid = 0.5 * (lo + hi);
      const cov = evalCov(mid);
      const err = Math.abs(cov - targetCov);
      if (err < bestErr) { bestErr = err; bestScale = mid; }
      if (cov < targetCov) lo = mid; else hi = mid;
    }
    for (let i = 0; i < n; i++) {
      mip.data[i * 4 + 3] = roundU8(rawA[i] * bestScale);
    }
  }
  return levels;
}

/**
 * Deterministic 128-bit hex digest of raw bytes or mip chain for parity-untouched provenance checks.
 */
export function hashConditioningBytesHex128(bytesOrLevels) {
  let h0 = 0xcbf29ce484222325n;
  let h1 = 0x84222325cbf29ce4n;
  const MASK = 0xffffffffffffffffn;
  const P0 = 0x00000100000001b3n;
  const P1 = 0x00000100000001d5n;
  const absorb = (arr) => {
    for (let i = 0; i < arr.length; i++) {
      const b = BigInt(arr[i] & 0xff);
      h0 = ((h0 ^ b) * P0) & MASK;
      const x1 = ((h1 ^ (b + 0x9en)) * P1) & MASK;
      h1 = (((x1 << 7n) | (x1 >> 57n)) & MASK);
    }
  };
  if (Array.isArray(bytesOrLevels)) {
    for (const lvl of bytesOrLevels) absorb(lvl.data);
  } else {
    absorb(bytesOrLevels);
  }
  return h0.toString(16).padStart(16, '0') + h1.toString(16).padStart(16, '0');
}
