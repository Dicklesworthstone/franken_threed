/**
 * Studio and Cinematic texture conditioning (`F3D-VQ2.19`).
 * The live uploader includes eligible automatic Forward Studio builds.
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
  optInOnly: false,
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

// Standalone callers use booleans for repeat and clamp. The texture
// owner also supplies WebGPU address modes, independently on each axis.
const repeats = mode => mode === true || mode === 'repeat';

// Every row uses the same horizontal filter and every column the same
// vertical filter. Keep duplicate edge taps in source order and normalize
// after summing, just as in the scalar filter.
function kaiserAxis(size, count, wrap, radius, alpha) {
  const scale = size / count, support = radius * Math.max(1, scale);
  const period = wrap === 'mirror-repeat' ? 2 * size : repeats(wrap) ? size : 0;
  const starts = new Uint32Array(count + 1), inverse = new Float64Array(count);
  const indices = [], weights = [];
  for (let i = 0; i < count; i++) {
    const center = (i + 0.5) * scale - 0.5;
    const last = Math.ceil(center + support) + 1;
    let sum = 0;
    for (let j = Math.floor(center - support) - 1; j <= last; j++) {
      const w = kaiserSincWeight((j - center) / Math.max(1, scale), radius, alpha);
      if (w === 0) continue;
      // Reflect around the half-texel border. Both sides of a mirrored
      // seam sample the same edge texel, even for kernels wider than a tile.
      const index = period ? ((j % period) + period) % period : Math.max(0, Math.min(size - 1, j));
      indices.push(index < size ? index : period - 1 - index);
      weights.push(w);
      sum += w;
    }
    starts[i + 1] = indices.length;
    inverse[i] = Math.abs(sum) > 1e-6 ? 1 / sum : 0;
  }
  return { starts, indices, weights, inverse };
}

let srgbTable;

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
  const x = kaiserAxis(sw, dw, wrapX, radius, alpha);
  const vertical = sw === sh && wrapX === wrapY ? x : kaiserAxis(sh, dh, wrapY, radius, alpha);
  // Convert only the current row. Preserve the f64 color * alpha product
  // before the f32 store, including the transfer curve's toe.
  if (isSrgb) srgbTable ??= Float64Array.from({length: 256}, (_, i) => srgbU8ToLinear(i));
  const lin = new Float32Array(sw * 4);
  function filterRow(y, horiz) {
    for (let j = 0; j < lin.length; j += 4) {
      const o = y * lin.length + j, a = data[o + 3] / 255;
      const weight = alphaWeightedRgb ? a : 1;
      lin[j] = (isSrgb ? srgbTable[data[o]] : data[o] / 255) * weight;
      lin[j + 1] = (isSrgb ? srgbTable[data[o + 1]] : data[o + 1] / 255) * weight;
      lin[j + 2] = (isSrgb ? srgbTable[data[o + 2]] : data[o + 2] / 255) * weight;
      lin[j + 3] = a;
    }
    for (let dx = 0; dx < dw; dx++) {
      let r = 0, g = 0, b = 0, a = 0;
      for (let k = x.starts[dx]; k < x.starts[dx + 1]; k++) {
        const w = x.weights[k], o = x.indices[k] * 4;
        r += lin[o] * w;
        g += lin[o + 1] * w;
        b += lin[o + 2] * w;
        a += lin[o + 3] * w;
      }
      const inv = x.inverse[dx];
      const doff = dx * 4;
      horiz[doff] = r * inv;
      horiz[doff + 1] = g * inv;
      horiz[doff + 2] = b * inv;
      horiz[doff + 3] = a * inv;
    }
  }

  // A wrapped border can use the same row at both ends of the image.
  // Recycle after its last tap, even when several taps hit one edge.
  const lastTap = new Uint32Array(sh);
  for (let k = 0; k < vertical.indices.length; k++) lastTap[vertical.indices[k]] = k;
  const rows = new Array(sh), spare = [];
  const out = new Uint8Array(dw * dh * 4);
  for (let dy = 0; dy < dh; dy++) {
    const begin = vertical.starts[dy], end = vertical.starts[dy + 1];
    for (let k = begin; k < end; k++) {
      const sy = vertical.indices[k];
      if (rows[sy]) continue;
      const row = spare.pop() ?? new Float32Array(dw * 4);
      filterRow(sy, row);
      rows[sy] = row;
    }
    const inv = vertical.inverse[dy];
    for (let dx = 0; dx < dw; dx++) {
      let r = 0, g = 0, b = 0, a = 0;
      const o = dx * 4;
      for (let k = begin; k < end; k++) {
        const w = vertical.weights[k], horiz = rows[vertical.indices[k]];
        r += horiz[o] * w;
        g += horiz[o + 1] * w;
        b += horiz[o + 2] * w;
        a += horiz[o + 3] * w;
      }
      const filteredAlpha = a * inv;
      let rf = r * inv, gf = g * inv, bf = b * inv;
      if (alphaWeightedRgb) {
        // Kaiser lobes can push the sum above one. Divide by the actual
        // weight so a constant foreground stays constant along the edge.
        if (filteredAlpha > 1e-4) { rf /= filteredAlpha; gf /= filteredAlpha; bf /= filteredAlpha; }
        else { rf = gf = bf = 0; }
      }
      const doff = (dy * dw + dx) * 4;
      out[doff] = isSrgb ? linearToSrgbU8(rf) : roundU8(rf);
      out[doff + 1] = isSrgb ? linearToSrgbU8(gf) : roundU8(gf);
      out[doff + 2] = isSrgb ? linearToSrgbU8(bf) : roundU8(bf);
      out[doff + 3] = roundU8(filteredAlpha);
    }
    for (let k = begin; k < end; k++) {
      const sy = vertical.indices[k];
      if (lastTap[sy] !== k) continue;
      spare.push(rows[sy]);
      rows[sy] = null;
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

export function foldToksvigRoughnessScalar(baseRoughness, nAvgLen, spread = 1) {
  const r = Math.max(0, Math.min(1, baseRoughness));
  const len = Math.max(0, Math.min(1, nAvgLen));
  if (len >= 1 - 1e-6) return r;
  const sigma2 = Math.max(0, Math.min(4, (1 - len) / Math.max(len, 1e-4)));
  const r2 = r * r;
  return Math.pow(Math.max(0, Math.min(1, r2 * r2 + 2 * sigma2 * spread)), 0.25);
}

/**
 * Folds sub-texel normal-map variance from `normalBase` into glTF metallic-roughness
 * mips `1..N`, leaving mip 0 and flat-normal maps bit-identical. When the
 * owner proves alpha is opaque and unused, store 1 - variance^(1/4) there
 * so a draw can apply the material factor to the original green first.
 * Two-channel normals store tangent XY and imply a positive Z hemisphere.
 */
export function foldToksvigNormalVarianceMips(normalBase, roughnessBase, {
  wrapX = true, wrapY = true, directional = false, separateVariance = false,
} = {}) {
  const levels = generateKaiserMipChain(roughnessBase, { isSrgb: false, wrapX, wrapY });
  const {width, height} = normalBase;
  if (levels.length === 1) return levels;
  // Only nested footprints can reuse sums. Uneven partitions must keep
  // their original boundaries in mip zero, including the last row/column.
  const nested = width === roughnessBase.width && height === roughnessBase.height &&
    (width & (width - 1)) === 0 && (height & (height - 1)) === 0;
  const stride = directional ? 5 : 3;
  // Sweep across the short dimension of thin strips. For mismatched
  // shapes avoid visiting every roughness column for every normal row
  // when the transposed grid is smaller. The tangent axes stay fixed.
  const transpose = height * roughnessBase.width > width * roughnessBase.height ||
    (height < 8 && width > height && roughnessBase.width >= roughnessBase.height);
  const nw = transpose ? height : width, nh = transpose ? width : height;
  const rows = levels.map((mip, i) => {
    if (!i) return null;
    const w = transpose ? mip.height : mip.width, h = transpose ? mip.width : mip.height;
    return {w, h, sums: new Float64Array(stride * w * (nested ? Math.min(2, h) : 1))};
  });
  const packedRG = normalBase.channels === 2;
  const lane = new Float32Array(3);
  function unpack(i) {
    const o = i * (packedRG ? 2 : 4);
    const x = (normalBase.data[o] / 255) * 2 - 1;
    const y = (normalBase.data[o + 1] / 255) * 2 - 1;
    const z = packedRG ? Math.sqrt(Math.max(0, 1 - (x*x + y*y))) : (normalBase.data[o + 2] / 255) * 2 - 1;
    const l = Math.hypot(x, y, z);
    lane[0] = l > 1e-6 ? x / l : 0;
    lane[1] = l > 1e-6 ? y / l : 0;
    lane[2] = l > 1e-6 ? z / l : 1;
  }
  function fold(mip, x, y, sums, at, area) {
    const u = sums[at] / area, v = sums[at + 1] / area;
    const avgLen = Math.min(1, Math.hypot(u, v, sums[at + 2] / area));
    if (avgLen >= 1 - 1e-5) return;
    // A scalar roughness widens both axes. Taper that correction for
    // grooves using the rotationally invariant covariance eigenvalue gap.
    let spread = 1;
    if (directional) {
      const gap2 = (sums[at + 3] / area - u*u + v*v) ** 2 + (sums[at + 4] / area - 2*u*v) ** 2;
      spread -= 0.75 * Math.min(1, gap2 / (1 - avgLen * avgLen) ** 2);
    }
    const idx = (transpose ? x * mip.width + y : y * mip.width + x) * 4;
    if (separateVariance) {
      mip.data[idx + 3] = 255 - roundU8(foldToksvigRoughnessScalar(0, avgLen, spread));
    } else {
      const r = mip.data[idx + 1];
      mip.data[idx + 1] = Math.max(r, roundU8(foldToksvigRoughnessScalar(r / 255, avgLen, spread)));
    }
  }

  if (!nested) {
    // Share one row of horizontal prefix sums among all levels. Each
    // destination column is the difference between two area integrals.
    // Keep only the unfinished row at each level, even for tall images.
    const prefix = new Float64Array((nw + 1) * stride);
    const left = new Float64Array(stride);
    for (let py = 0; py < nh; py++) {
      for (let px = 0; px < nw; px++) {
        unpack(transpose ? px * width + py : py * width + px);
        const a = px * stride, b = a + stride, u = lane[0], v = lane[1];
        prefix[b] = prefix[a] + u;
        prefix[b+1] = prefix[a+1] + v;
        prefix[b+2] = prefix[a+2] + lane[2];
        if (directional) {
          prefix[b+3] = prefix[a+3] + (u*u - v*v);
          prefix[b+4] = prefix[a+4] + 2*u*v;
        }
      }
      for (let lvl = 1; lvl < levels.length; lvl++) {
        const {w: mw, h: mh, sums} = rows[lvl];
        // In units of 1/mw by 1/mh every box has area nw*nh. A source
        // row crossing an output boundary contributes on both sides.
        const start = py * mh, end = start + mh;
        for (let y = Math.floor(start / nh); y * nh < end; y++) {
          const bottom = (y + 1) * nh;
          const dy = Math.min(end, bottom) - Math.max(start, y * nh);
          left.fill(0);
          for (let x = 0; x < mw; x++) {
            const edge = (x + 1) * nw, col = Math.floor(edge / mw), rem = edge - col * mw;
            const at = x * stride;
            for (let j = 0; j < stride; j++) {
              const k = col * stride + j;
              const right = prefix[k] * (mw - rem) + (rem ? prefix[k + stride] * rem : 0);
              sums[at+j] += (right - left[j]) * dy;
              left[j] = right;
            }
            if (bottom <= end) fold(levels[lvl], x, y, sums, at, nw * nh);
          }
          if (bottom <= end) sums.fill(0);
        }
      }
    }
    return levels;
  }

  // Each completed pair of rows can feed its parent immediately. Carry
  // the sums, even for flat children that need no roughness adjustment.
  for (let row = 0; row < rows[1].h; row++) {
    let y = row;
    for (let lvl = 1; lvl < levels.length; lvl++) {
      const {w: mw, h: mh, sums} = rows[lvl], child = rows[lvl - 1];
      const sw = child ? child.w : nw, sh = child ? child.h : nh;
      const dx = sw / mw, dy = sh / mh, area = (nw / mw) * (nh / mh);
      const y0 = child ? 0 : y * dy, y1 = y0 + dy;
      for (let x = 0; x < mw; x++) {
        const x0 = x * dx, x1 = x0 + dx;
        let sx = 0, sy = 0, sz = 0, diff = 0, cross = 0;
        for (let py = y0; py < y1; py++) {
          for (let px = x0; px < x1; px++) {
            if (child) {
              const at = (py * sw + px) * stride, src = child.sums;
              sx += src[at]; sy += src[at + 1]; sz += src[at + 2];
              if (directional) { diff += src[at + 3]; cross += src[at + 4]; }
            } else {
              unpack(transpose ? px * width + py : py * width + px);
              const u = lane[0], v = lane[1];
              sx += u; sy += v; sz += lane[2];
              if (directional) { diff += u*u - v*v; cross += 2*u*v; }
            }
          }
        }
        const at = ((y % 2) * mw + x) * stride;
        sums[at] = sx; sums[at + 1] = sy; sums[at + 2] = sz;
        if (directional) { sums[at + 3] = diff; sums[at + 4] = cross; }
        fold(levels[lvl], x, y, sums, at, area);
      }
      if (mh > 1 && y % 2 === 0) break;
      y = Math.floor(y / 2);
    }
  }
  return levels;
}

// A sampled UNORM8 byte is compared to a float32 uniform. In particular
// 191/255 fails a cutoff of 0.75, while equality at any byte still passes.
function firstPassingAlpha(alphaTest) {
  const cutoff = Math.fround(Math.max(0, Math.min(1, alphaTest))) || 0;
  const code = roundU8(cutoff);
  return code + Number(Math.fround(code / 255) < cutoff);
}

export function measureAlphaCoverage(img, alphaTest = 0.5) {
  const n = img.width * img.height;
  if (n === 0) return 0;
  const thresh = firstPassingAlpha(alphaTest);
  let cov = 0;
  for (let i = 0; i < n; i++) {
    if (img.data[i * 4 + 3] >= thresh) cov++;
  }
  return cov / n;
}

// Signed corner distances to the cutoff. Split at the two possible vertical
// edge crossings. Inside each strip a row is full, empty, or has passing
// width n(y)/d(y), where both n and d are linear. Integrating the ratio
// avoids biasing thin horizontal features with a fixed number of rows.
function passingArea(a,b,c,d) {
  const left = a*c < 0 ? a/(a-c) : 1;
  const right = b*d < 0 ? b/(b-d) : 1;
  let sum = 0, y = 0, l = a, r = b;
  for (const end of [Math.min(left,right), Math.max(left,right), 1]) {
    if (end === y) continue;
    const u = end === 1 ? c : end === left ? 0 : a+(c-a)*end;
    const v = end === 1 ? d : end === right ? 0 : b+(d-b)*end;
    if (l+u >= 0 && r+v >= 0) {
      sum += end-y;
    } else if (l+u > 0 || r+v > 0) {
      const n0 = Math.max(l,r), n1 = Math.max(u,v);
      const d0 = Math.abs(l-r), d1 = Math.abs(u-v), delta = d1-d0;
      // At a saddle endpoint the ratio is constant. For nearly parallel
      // edges the midpoint gives the same limit without cancellation.
      const mean = d0 === 0 || d1 === 0 || Math.abs(delta) <= 1e-6*(d0+d1)
        ? (n0+n1)/(d0+d1)
        : (n1-n0)/delta + (n0*d1-n1*d0)*Math.log(d1/d0)/(delta*delta);
      sum += (end-y)*mean;
    }
    y = end; l = u; r = v;
  }
  return sum;
}

// Repeat includes the last-to-first seam. For bilinear sampling both clamp
// and mirror extend the edge value through the two half-texel strips.
function filteredCoverage({width: w, height: h, data}, codes, cut, modeX, modeY) {
  const wrapX = repeats(modeX), wrapY = repeats(modeY);
  let sum = 0;
  for (let y = wrapY ? 0 : -1; y < h; y++) {
    const top = Math.max(y, 0) * w;
    const bottom = (y + 1 < h ? y + 1 : wrapY ? 0 : h - 1) * w;
    const dy = !wrapY && (y < 0 || y === h - 1) ? 0.5 : 1;
    for (let x = wrapX ? 0 : -1; x < w; x++) {
      const left = Math.max(x, 0), right = x + 1 < w ? x + 1 : wrapX ? 0 : w - 1;
      const a = codes[data[4*(top + left) + 3]], b = codes[data[4*(top + right) + 3]];
      const c = codes[data[4*(bottom + left) + 3]], d = codes[data[4*(bottom + right) + 3]];
      if (Math.max(a,b,c,d) < cut) continue;
      const area = !wrapX && (x < 0 || x === w - 1) ? dy * 0.5 : dy;
      if (Math.min(a,b,c,d) >= cut) { sum += area; continue; }
      sum += area * passingArea(a-cut,b-cut,c-cut,d-cut);
    }
  }
  return sum / (w*h);
}

/**
 * Generates coverage-preserving alpha-test (`MASK`) mipmaps with alpha-weighted
 * sRGB Kaiser RGB filtering and bisection alpha scaling per mip `1..N`.
 */
export function generateCoveragePreservingAlphaMips(base, {
  alphaTest = 0.5,
  shaderCutoff = false,
  bilinear = shaderCutoff,
  isSrgb = true,
  wrapX = true,
  wrapY = true,
} = {}) {
  // Both sampling modes use the same alpha comparison. They differ in
  // whether coverage includes the area between adjacent texel centers.
  const cutoff = Math.fround(alphaTest);
  const thresh = firstPassingAlpha(cutoff);
  const centerTarget = measureAlphaCoverage(base, cutoff);
  // A fully passing mask has no background color to exclude. Filtering
  // its RGB directly also avoids dividing by a near-zero Kaiser sum
  // where the coverage clamp below will make the texel visible.
  const levels = generateKaiserMipChain(base, { isSrgb, wrapX, wrapY, alphaWeightedRgb: centerTarget !== 1 });
  if (centerTarget === 0 || centerTarget === 1) {
    // Negative Kaiser lobes can cross the cutoff even if every source
    // texel was on the same side. Limit only the overshooting alpha bytes.
    for (let lvl = 1; lvl < levels.length; lvl++) {
      const {data} = levels[lvl];
      for (let i = 3; i < data.length; i += 4)
        data[i] = centerTarget === 1 ? Math.max(thresh, data[i]) : Math.min(thresh - 1, data[i]);
    }
    return levels;
  }
  const cut = Math.fround(thresh / 255) === cutoff ? thresh : cutoff * 255;
  const codes = Uint8Array.from({length: 256}, (_, i) => i);
  const target = bilinear ? filteredCoverage(base, codes, cut, wrapX, wrapY) : centerTarget;

  for (let lvl = 1; lvl < levels.length; lvl++) {
    const mip = levels[lvl];
    const n = mip.width * mip.height;
    // A single texel has no filter footprint. Keep the discrete decision
    // there and for nearest sampling, including exact UNORM cutoff ties.
    const filtered = bilinear && n > 1;
    const targetCov = filtered ? target : centerTarget;
    const counts = new Uint32Array(256);
    for (let i = 3; i < mip.data.length; i += 4) counts[mip.data[i]]++;
    let last;
    const evalCov = (s) => {
      let changed = false, passing = 0;
      for (let i = 0; i < 256; i++) if (counts[i]) {
        const q = roundU8(Math.fround(i / 255) * s);
        if (codes[i] !== q) { codes[i] = q; changed = true; }
        if (!filtered && q >= thresh) passing += counts[i];
      }
      if (!changed && last !== undefined) return last;
      if (filtered) return last = filteredCoverage(mip, codes, cut, wrapX, wrapY);
      return last = passing / n;
    };
    const initial = evalCov(1);
    if (initial === targetCov) continue;
    // Coverage is monotone after quantization. Zero clears every byte,
    // and by 256 even a single surviving code has saturated.
    let lo = 0, hi = 1, bestScale = 1, bestErr = Math.abs(initial - targetCov);
    while (hi < 256 && evalCov(hi) < targetCov) {
      lo = hi;
      hi *= 2;
    }
    // The f32 codes for odd bytes can round upward at slightly different
    // scales near 0.5. The closest distinct transitions are ~1.17e-10
    // apart on [0,1]. Unchanged codes reuse the last coverage above.
    for (let it = 0; it < 34 && bestErr > 0; it++) {
      const mid = 0.5 * (lo + hi);
      const cov = evalCov(mid);
      const err = Math.abs(cov - targetCov);
      if (err < bestErr) { bestErr = err; bestScale = mid; }
      if (cov < targetCov) lo = mid; else hi = mid;
    }
    if (bestScale === 1) continue;
    for (let i = 0; i < n; i++) {
      const j = i * 4 + 3;
      mip.data[j] = roundU8(Math.fround(mip.data[j] / 255) * bestScale);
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
