/** The cutout figure. Run both filters at build time so the page only needs the resulting pictures. */
import { generateCoveragePreservingAlphaMips, generateKaiserMipChain } from "../../tools/ingest/asset_conditioning.mjs";
import { encodeAnimationPNG } from "../../tools/ingest/animation_png.mjs";
import { figure, section, seg } from "./parts";

type Level = { width: number; height: number; data: Uint8Array };
const side = 512;
const cutoff = 0.5;

// One curved stem with alternating, tapered leaflets. Draw it directly into a square RGBA8 map.
function fern(width = 128): Level {
  const data = new Uint8Array(width * width * 4).fill(255);
  for (let y = 0; y < width; y++) {
    for (let x = 0; x < width; x++) {
      const u = (x + 0.5) / width - 0.5, v = 0.5 - (y + 0.5) / width;
      const t = 0.6 * u + 0.8 * v + 0.5;
      const across = 0.8 * u - 0.6 * v + 0.07 * Math.sin(Math.PI * t);
      let inside = t > 0 && t < 1 && Math.abs(across) < 0.012 - 0.009 * t;
      for (let i = 0; !inside && i < 17; i++) {
        const start = 0.13 + i * 0.05;
        const length = 0.29 * Math.sin(Math.PI * (start + 0.04)) ** 0.8;
        const s = (i % 2 ? across : -across) / length;
        if (s < 0 || s >= 1) continue;
        const mid = start + s * (0.19 - 0.12 * start) + 0.022 * Math.sin(Math.PI * s);
        inside = Math.abs(t - mid) < (0.009 + 0.04 * length) * (1 - s) ** 0.65 * (0.45 + Math.sin(Math.PI * s));
      }
      data[(y * width + x) * 4 + 3] = inside ? 255 : 0;
    }
  }
  return { width, height: width, data };
}

// Independently sample each mip with bilinear filtering and clamped edges. The readout counts
// exactly the pixels in the enlarged mask, including the half-texel borders.
function sample({ width, height, data }: Level) {
  const pixels = new Uint8Array(side * side * 4).fill(255);
  const alpha = (x: number, y: number) => data[4 * (y * width + x) + 3]!;
  let hits = 0;
  for (let y = 0; y < side; y++) {
    const v = Math.max(0, (y + 0.5) * height / side - 0.5);
    const top = Math.floor(v), bottom = Math.min(height - 1, top + 1), fy = v - top;
    for (let x = 0; x < side; x++) {
      const u = Math.max(0, (x + 0.5) * width / side - 0.5);
      const left = Math.floor(u), right = Math.min(width - 1, left + 1), fx = u - left;
      const a = alpha(left, top) * (1 - fx) + alpha(right, top) * fx;
      const b = alpha(left, bottom) * (1 - fx) + alpha(right, bottom) * fx;
      if (a * (1 - fy) + b * fy >= cutoff * 255) hits++;
      else pixels[(y * side + x) * 4 + 3] = 0;
    }
  }
  return { pixels, coverage: hits / (side * side) };
}

export function fernLevels() {
  const base = fern();
  const wrap = { wrapX: false, wrapY: false };
  const plain = generateKaiserMipChain(base, { ...wrap, alphaWeightedRgb: true });
  const studio = generateCoveragePreservingAlphaMips(base, { ...wrap, shaderCutoff: true, alphaTest: cutoff });
  return {
    original: { size: base.width, ...sample(base) },
    levels: plain.slice(1, 5).map((mip: Level, i: number) => ({
      size: mip.width, plain: sample(mip), studio: sample(studio[i + 1]!),
    })),
  };
}

export async function coverageSection(publish: (png: Uint8Array) => string) {
  const { original, levels } = fernLevels();
  const initial = 32;
  const tile = async (kind: string, label: string, size: number, mask: ReturnType<typeof sample>) => {
    const src = publish(await encodeAnimationPNG({ width: side, height: side, data: mask.pixels, colorSpace: "srgb", alpha: "straight" }));
    return `<div class="leaf ${kind}"${kind === "original" ? "" : ` data-size="${size}"${size === initial ? "" : " hidden"}`}>
      <div class="leaf-plate" style="--cells:${size}"><img src="${src}" width="${side}" height="${side}" loading="lazy" decoding="async" alt="">${mask.coverage ? "" : '<span class="micro">No pixels pass</span>'}</div>
      <p><span>${label}<small class="num">${size} × ${size}</small></span><b class="num">${(100 * mask.coverage).toFixed(2)}%</b></p>
    </div>`;
  };
  const pairs = [];
  for (const level of levels) {
    pairs.push(await tile("plain", "Uncorrected", level.size, level.plain), await tile("corrected", "Studio", level.size, level.studio));
  }
  return section({
    id: "coverage",
    title: "How much of a *fern* survives?",
    kicker: "As the camera pulls back, the GPU uses smaller copies of a texture, called mipmaps. A thin leaf can disappear below the opacity threshold. Pick a size to see how Studio keeps the visible area close to the original.",
    body: figure({
      name: "coverage", live: true, badge: "interactive",
      title: "Visible area of one cutout, enlarged",
      body: `<div class="leaf-tools"><span class="micro">Texture size</span>${seg("mip", "Texture size in pixels", levels.map(({ size }) => [String(size), `${size} × ${size}`]), String(initial))}</div>
        <div class="leaves" aria-live="polite" aria-atomic="true">${await tile("original", "Original", original.size, original)}${pairs.join("")}</div>`,
      note: `Both copies use the same Kaiser filter. Each percentage measures the area that passes \`alphaTest = ${cutoff}\` on a ${side} × ${side} grid with bilinear filtering. Studio adjusts alpha on eligible RGBA8 data textures and small images like this 128 × 128 fern. On larger images the GPU keeps the usual alpha and filters out stray colour from transparent pixels along the edges.`,
    }),
  });
}
