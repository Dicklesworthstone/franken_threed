/**
 * "Will your app qualify?" The rules come from tools/ingest/renderer_route_build.test.mjs and the
 * fallback order in build_application.mjs: a refusal keeps the source renderer; a look fallback keeps
 * the route but drops Studio, first match wins.
 */
import { $, $$ } from "./lib";

export const REFUSE: [rule: string, reason: string, why: string][] = [
  ["context", "construction-site-not-general-webgpu", "Your code holds the raw WebGL context, which the new renderer can’t stand in for, so the build keeps your renderer."],
  ["maxTextures", "gl-context-state-read", "This reads live WebGL state, so the build keeps your renderer."],
  ["picking", "webgl-integer-render-target", "Integer render targets stay on WebGL, so the build keeps your renderer."],
  ["inspector", "inspector-bundle-cost", "The Inspector would pull a second renderer into the page, so the build keeps yours."],
];
export const LOOK: [rule: string, fallback: string, why: string][] = [
  ["copy", "framebuffer-copy", "The new renderer takes over, but your code copies the frame it drew, so the build keeps the look you wrote."],
  ["composer", "authored-postprocessing", "The new renderer takes over and runs your passes, without Studio on top of them."],
  ["hud", "manual-composition", "The new renderer takes over and composes your layers the way you do, without Studio."],
];

/** What the build decides for a set of ticked rules. Exported for the test. */
export function decide(on: Set<string>) {
  const refused = REFUSE.find(([r]) => on.has(r));
  if (refused) return { routed: false, studio: false, reason: `"reason": "${refused[1]}"`, why: refused[2] };
  const fallback = LOOK.find(([r]) => on.has(r));
  if (fallback) return { routed: true, studio: false, reason: `"visualFallback": "${fallback[1]}"`, why: fallback[2] };
  return {
    routed: true,
    studio: true,
    reason: `"reason": "routed"`,
    why: on.has("anisotropy")
      ? "Asking for the anisotropy limit is fine: the new renderer answers it. The build routes the renderer and Studio relights the scene."
      : "Nothing stands in the way, so the build routes the renderer and Studio relights the scene.",
  };
}

export default function route(root: HTMLElement) {
  const boxes = $$<HTMLInputElement>(root, "[data-rule]");
  const out = {
    verdict: $(root, "[data-verdict]"),
    renderer: $(root, "[data-renderer]"),
    look: $(root, "[data-look]"),
    reason: $(root, "[data-reason]"),
    explain: $(root, "[data-explain]"),
    dst: $(root, "[data-dst]"),
  };
  const update = () => {
    const d = decide(new Set(boxes.filter((b) => b.checked).map((b) => b.dataset.rule!)));
    out.renderer.textContent = d.routed ? "FrankenThreeD WebGPU" : "Your original renderer";
    out.look.textContent = d.studio ? "Studio" : "As you wrote it";
    out.dst.textContent = d.routed ? "FrankenThreeD" : "WebGLRenderer";
    // The report line, coloured the way the code blocks are: key, then value.
    const [, key, value] = d.reason.match(/^("[^"]+"): (".*")$/)!;
    out.reason.replaceChildren(
      Object.assign(document.createElement("span"), { className: "t-key", textContent: `${key}:` }),
      " ",
      Object.assign(document.createElement("span"), { className: "t-str", textContent: value }),
    );
    out.explain.textContent = d.why;
    out.verdict.dataset.state = d.studio ? "studio" : d.routed ? "routed" : "kept";
  };
  root.addEventListener("change", update);
  update();
}
