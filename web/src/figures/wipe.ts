/**
 * The hero comparison: stock Three.js left of the seam, the FrankenThreeD build right of it.
 * Stills by default; "Run both live" loads both real pages into frames behind the same seam.
 */
import { $, $$, clamp, reduced, seg } from "./lib";

interface Scene {
  name: string;
  views: string[];
  live: string;
  shots: Record<string, string>[];
}

const phone = matchMedia("(max-width: 699px)");

export default function wipe(root: HTMLElement) {
  const scenes: Record<string, Scene> = JSON.parse($(root, "[data-scenes]").textContent!);
  const stage = $(root, ".stage");
  const seam = $(root, ".seam");
  const status = $(root, "[data-status]");
  const liveBox = $(root, ".live");
  const liveButton = $<HTMLButtonElement>(root, "[data-live]");
  const viewGroup = $(root, '[data-seg="view"]');
  let scene = "high-street";
  let view = 1;
  let cut = 50;
  status.textContent = "Drag the seam. These are stills; running live needs WebGPU.";

  /* ---------- The seam ---------- */
  const place = (v: number) => {
    cut = clamp(v, 0, 100);
    stage.style.setProperty("--cut", `${cut}%`);
    seam.setAttribute("aria-valuenow", String(Math.round(cut)));
    seam.setAttribute(
      "aria-valuetext",
      cut < 3 ? "All FrankenThreeD" : cut > 97 ? "All stock Three.js" : `${Math.round(cut)}% stock Three.js, the rest FrankenThreeD`,
    );
  };
  const fromPointer = (x: number) => {
    const box = stage.getBoundingClientRect();
    place(((x - box.left) / box.width) * 100);
  };
  let dragging = false;
  stage.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || (e.target as Element).closest("button")) return;
    dragging = true;
    stage.setPointerCapture(e.pointerId);
    stage.classList.add("dragging");
    fromPointer(e.clientX);
  });
  stage.addEventListener("pointermove", (e) => dragging && fromPointer(e.clientX));
  const stop = () => {
    dragging = false;
    stage.classList.remove("dragging");
  };
  stage.addEventListener("pointerup", stop);
  stage.addEventListener("pointercancel", stop);
  seam.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 20 : 5;
    const to = { ArrowLeft: cut - step, ArrowRight: cut + step, Home: 0, End: 100, PageDown: cut - 20, PageUp: cut + 20 }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    place(to);
  });

  // One slow sweep on first sight says "this moves" better than any label.
  if (!reduced) {
    const seen = new IntersectionObserver(([e]) => {
      if (!e?.isIntersecting) return;
      seen.disconnect();
      const start = performance.now();
      const tick = (t: number) => {
        const p = Math.min(1, (t - start) / 1800);
        if (dragging) return;
        place(50 + Math.sin(p * Math.PI * 2) * 14 * (1 - p));
        if (p < 1) requestAnimationFrame(tick);
      };
      setTimeout(() => requestAnimationFrame(tick), 500);
    });
    seen.observe(stage);
  }

  /* ---------- Stills ---------- */
  const imgs = (side: "before" | "after") => ({
    img: $<HTMLImageElement>(stage, `.${side} img`),
    source: $<HTMLSourceElement>(stage, `.${side} source`),
  });
  const before = imgs("before");
  const after = imgs("after");
  let painting = 0;
  async function paint() {
    const job = ++painting;
    const shots = scenes[scene]!.shots[view - 1]!;
    const shape = phone.matches ? "tall" : "wide";
    // Decode both first, then swap together, so the halves never show different views.
    const load = (src: string) => {
      const i = new Image();
      i.src = src;
      return i.decode().catch(() => undefined);
    };
    stage.classList.add("loading");
    await Promise.all([load(shots[`stock-${shape}`]!), load(shots[`studio-${shape}`]!)]);
    if (job !== painting) return;
    for (const [side, v] of [[before, "stock"], [after, "studio"]] as const) {
      side.source.srcset = shots[`${v}-tall`]!;
      side.img.src = shots[`${v}-wide`]!;
      side.img.alt = side.img.alt.replace(/^[^,]+/, scenes[scene]!.name);
    }
    stage.classList.remove("loading");
  }

  /* ---------- Live ---------- */
  let frames: HTMLIFrameElement[] = [];
  const say = (text: string) => (status.textContent = text);
  const key = (frame: HTMLIFrameElement, k: string) => {
    const w = frame.contentWindow as (Window & typeof globalThis) | null;
    w?.dispatchEvent(new w.KeyboardEvent("keydown", { key: k }));
  };
  function stopLive(message?: string) {
    for (const f of frames) f.remove();
    frames = [];
    liveBox.hidden = true;
    stage.classList.remove("is-live");
    liveButton.querySelector("span")!.textContent = "Run both live";
    liveButton.querySelector("small")!.hidden = false;
    liveButton.setAttribute("aria-pressed", "false");
    say(message ?? "Stopped. Drag the seam to compare the stills.");
  }
  async function startLive() {
    liveButton.disabled = true;
    say("Checking for WebGPU…");
    const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
    const adapter = gpu ? await gpu.requestAdapter().catch(() => null) : null;
    liveButton.disabled = false;
    if (!adapter) {
      say(
        gpu
          ? "This browser has WebGPU but no usable GPU adapter, so the Studio half can’t run here. The stills are real captures."
          : "This browser doesn’t offer WebGPU, so the Studio half can’t run here. Recent Chrome, Edge and Safari do. The stills are real captures.",
      );
      return;
    }
    say(`Loading ${scenes[scene]!.name} twice, about ${scenes[scene]!.live}…`);
    liveBox.hidden = false;
    let ready = 0;
    frames = (["studio", "stock"] as const).map((v) => {
      const f = document.createElement("iframe");
      f.className = v === "stock" ? "before" : "after";
      f.title = `${scenes[scene]!.name}, ${v === "stock" ? "stock Three.js" : "after f3d build"}, running live`;
      f.tabIndex = -1;
      f.src = `/scenes/${scene}/${v}.html`;
      f.addEventListener("load", () => {
        for (let i = 1; i < view; i++) key(f, "ArrowRight");
        if (++ready === 2) {
          stage.classList.add("is-live");
          say(`Live: both pages are running in your browser. Studio’s lighting settles over the first few seconds.`);
        }
      });
      liveBox.append(f);
      return f;
    });
    liveButton.querySelector("span")!.textContent = "Stop";
    liveButton.querySelector("small")!.hidden = true;
    liveButton.setAttribute("aria-pressed", "true");
  }
  liveButton.addEventListener("click", () => (frames.length ? stopLive() : void startLive()));

  // Off screen, the frames are hidden so neither renderer keeps drawing.
  new IntersectionObserver(([e]) => {
    if (frames.length) liveBox.style.display = e?.isIntersecting ? "" : "none";
  }).observe(stage);

  /* ---------- Controls ---------- */
  const views = seg(root, "view", (v) => {
    const next = Number(v);
    for (const f of frames) for (let i = 0; i < (next - view + 4) % 4; i++) key(f, "ArrowRight");
    view = next;
    void paint();
  });
  seg(root, "scene", (s) => {
    scene = s;
    view = 1;
    $$<HTMLButtonElement>(viewGroup, "button").forEach((b, i) => (b.textContent = scenes[s]!.views[i]!));
    views.set("1");
    $(root, "[data-size]").textContent = scenes[s]!.live;
    if (frames.length) stopLive(`Switched to ${scenes[s]!.name}. Press Run both live to load it.`);
    void paint();
  });
  phone.addEventListener("change", () => void paint());
}
