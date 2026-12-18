import { $, $$, clamp, seg } from "./lib";

// One planar receiver with constant uploaded normals and no added grain.
// Match plane_reflection and createPropViews.encode in gpu_surface_light.mjs.
export function floorSample(roughness: number) {
  const r = Math.max(0.0525, Math.fround(roughness));
  const lod = Math.log2(1 + r * r * 512 * 0.22 / Math.sqrt(3));
  const fade = clamp((r - 0.2) / 0.2, 0, 1);
  return { levels: Math.min(3, Math.ceil(lod + 1e-4)), coverage: 1 - fade * fade * (3 - 2 * fade) };
}

// Two-dimensional slice of indirect_visibility in animation_render.mjs.
// The viewing direction lies 3° behind the interpolated normal's horizon.
// A normal tilt rotates the reflected direction by twice that angle.
export function rimVisibility(tilt: number) {
  const cos = (degrees: number) => Math.cos(degrees * Math.PI / 180);
  const width = 0.14 + (0.65 - 0.14) * 0.2 ** 2;
  const t = clamp(1 + (cos(93 + 2 * tilt) - cos(93)) / width, 0, 1);
  return t * t * (3 - 2 * t);
}

export default function highlights(root: HTMLElement) {
  const panels = $$(root, "[data-optic]");
  const show = (mode: string) => {
    root.dataset.mode = mode;
    for (const panel of panels) panel.inert = panel.dataset.optic !== mode;
  };
  show(seg(root, "optic", show).value);

  const rough = $<HTMLInputElement>(root, "#floor-finish");
  const tilt = $<HTMLInputElement>(root, "#rim-tilt");
  const blur = $<SVGFEGaussianBlurElement>(root, "#floor-soften feGaussianBlur");
  const reflection = $(root, "[data-reflection]");
  const glint = $(root, "[data-glint]");
  const levels = $$(root, "[data-resolution]");
  const updateFloor = () => {
    const r = rough.valueAsNumber;
    const { levels: count, coverage } = floorSample(r);
    blur.setAttribute("stdDeviation", String(110 * r * r));
    reflection.setAttribute("opacity", String(0.78 * coverage));
    for (const [i, tile] of levels.entries()) tile.classList.toggle("lit", i <= count);
    $(root, "[data-finish]").textContent = r.toFixed(2);
    $(root, "[data-levels]").textContent = `${count} of 3 filters`;
    rough.setAttribute("aria-valuetext", `${r.toFixed(2)}, ${count} of 3 filters`);
  };
  const updateRim = () => {
    const angle = tilt.valueAsNumber;
    const visibility = rimVisibility(angle);
    glint.setAttribute("opacity", String(visibility));
    $(root, "[data-tilt]").textContent = angle.toFixed(1) + "°";
    $(root, "[data-reflected]").textContent = Math.round(visibility * 100) + "%";
    tilt.setAttribute("aria-valuetext", `${angle.toFixed(1)} degrees, ${Math.round(visibility * 100)}% reflected`);
  };
  rough.addEventListener("input", updateFloor);
  tilt.addEventListener("input", updateRim);
  updateFloor();
  updateRim();
}
