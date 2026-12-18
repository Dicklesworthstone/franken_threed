/**
 * The examples viewer: one example at a time, stock Three.js under the seam and Studio beside it.
 * Wipe, side by side or flip; ← and → step through all forty; #slug opens one; Full screen fills the window.
 */
import { $, $$, clamp, reduced, seg } from "./lib";

interface Pair {
  stock: string;
  studio: string;
}
interface Scene {
  slug: string;
  title: string;
  route: string;
  changed: number;
  href: string;
  main: Pair;
  orbit?: Pair;
}

export default function gallery(root: HTMLElement) {
  const scenes: Scene[] = JSON.parse($(root, "[data-scenes]").textContent!);
  const stage = $(root, ".stage");
  const seam = $(root, ".seam");
  const flipHit = $<HTMLButtonElement>(root, ".flip-hit");
  const before = $<HTMLImageElement>(stage, ".before img");
  const after = $<HTMLImageElement>(stage, ".after img");
  const status = $(root, "[data-status]");
  const angles = $(root, "[data-angles]");
  const expand = $<HTMLButtonElement>(root, "[data-expand]");
  const film = $(root, ".film");
  const picks = $$<HTMLButtonElement>(film, "[data-pick]");
  const out = { count: $(root, "[data-count]"), route: $(root, "[data-route]"), title: $(root, "[data-title]"), link: $<HTMLAnchorElement>(root, "[data-link]") };

  let at = Math.max(0, picks.findIndex((p) => p.getAttribute("aria-current") === "true"));
  let angle: "main" | "orbit" = "main";
  let mode = "wipe";
  let showingStudio = true;
  let cut = 50;

  /* ---------- The seam ---------- */
  const place = (v: number) => {
    cut = clamp(v, 0, 100);
    stage.style.setProperty("--cut", `${cut}%`);
    seam.setAttribute("aria-valuenow", String(Math.round(cut)));
    seam.setAttribute("aria-valuetext", cut < 3 ? "All Studio" : cut > 97 ? "All stock Three.js" : `${Math.round(cut)}% stock Three.js, the rest Studio`);
  };
  let dragging = false;
  const fromPointer = (x: number) => {
    const box = stage.getBoundingClientRect();
    place(((x - box.left) / box.width) * 100);
  };
  stage.addEventListener("pointerdown", (e) => {
    if (mode !== "wipe" || e.button !== 0) return;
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
    e.stopPropagation();
    place(to);
  });

  /* ---------- Modes ---------- */
  const say = (text: string) => (status.textContent = text);
  const flipLabel = () => (showingStudio ? "Studio" : "Stock Three.js r186");
  const modes = seg(root, "mode", (v) => setMode(v));
  function setMode(v: string) {
    mode = v;
    modes.set(v);
    stage.dataset.mode = v;
    flipHit.hidden = v !== "flip";
    seam.hidden = v !== "wipe";
    // Touch screens have no keys to mention, and a phone stacks the pair instead of setting it side by side.
    const touch = matchMedia("(hover: none)").matches;
    if (v === "flip") {
      stage.dataset.showing = showingStudio ? "studio" : "stock";
      say(`Showing ${flipLabel()}. ${touch ? "Tap the picture to switch." : "Click the picture or press F to switch."}`);
    } else if (v === "pair") say(matchMedia("(max-width: 699px)").matches ? "Stock Three.js on top, Studio below." : "Stock Three.js on the left, Studio on the right.");
    else say(touch ? "Drag the seam, or use the arrows to move through the examples." : "Drag the seam, or press ← and → to move through the examples.");
  }
  const flip = () => {
    showingStudio = !showingStudio;
    stage.dataset.showing = showingStudio ? "studio" : "stock";
    say(`Showing ${flipLabel()}.`);
  };
  flipHit.addEventListener("click", flip);

  const angleSeg = seg(root, "angle", (v) => {
    angle = v as "main" | "orbit";
    void paint();
  });

  /* ---------- Pictures ---------- */
  const decoded = new Map<string, Promise<void>>();
  const load = (src: string) => {
    if (!decoded.has(src)) {
      const i = new Image();
      i.decoding = "async";
      i.src = src;
      decoded.set(src, i.decode().catch(() => undefined));
    }
    return decoded.get(src)!;
  };
  const pair = (s: Scene) => (angle === "orbit" && s.orbit ? s.orbit : s.main);
  let painting = 0;
  async function paint() {
    const job = ++painting;
    const s = scenes[at]!;
    const p = pair(s);
    stage.classList.add("loading");
    // Decode both first, then swap together, so the halves never show different examples.
    await Promise.all([load(p.stock), load(p.studio)]);
    if (job !== painting) return;
    before.src = p.stock;
    after.src = p.studio;
    const view = angle === "orbit" && s.orbit ? ", orbit view" : "";
    before.alt = `${s.title}${view}, drawn by stock Three.js r186`;
    after.alt = `${s.title}${view}, after f3d build with Studio`;
    stage.classList.remove("loading");
    // The next and previous examples are the likeliest to be wanted.
    for (const d of [1, -1]) {
      const n = scenes[(at + d + scenes.length) % scenes.length]!;
      void load(n.main.stock);
      void load(n.main.studio);
    }
  }

  function show(i: number, how: { scroll?: boolean; history?: boolean } = {}) {
    at = (i + scenes.length) % scenes.length;
    const s = scenes[at]!;
    out.count.textContent = `${String(at + 1).padStart(2, "0")} / ${scenes.length}`;
    out.route.textContent = s.route;
    out.title.textContent = s.title;
    out.link.firstChild!.textContent = `${s.slug}.html`;
    out.link.href = s.href;
    angles.hidden = !s.orbit;
    if (!s.orbit && angle === "orbit") {
      angle = "main";
      angleSeg.set("main");
    }
    for (const [k, p] of picks.entries()) {
      if (k === at) {
        p.setAttribute("aria-current", "true");
        const box = film.getBoundingClientRect();
        const b = p.getBoundingClientRect();
        if (b.left < box.left || b.right > box.right) film.scrollBy({ left: b.left - box.left - (box.width - b.width) / 2, behavior: reduced ? "auto" : "smooth" });
      } else p.removeAttribute("aria-current");
    }
    if (how.history) history.replaceState(null, "", `#${s.slug}`);
    if (how.scroll && !document.body.classList.contains("expanded")) root.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "start" });
    void paint();
  }

  for (const b of $$<HTMLButtonElement>(root, "[data-step]")) b.addEventListener("click", () => show(at + Number(b.dataset.step), { history: true }));
  film.addEventListener("click", (e) => {
    const b = (e.target as Element).closest<HTMLButtonElement>("[data-pick]");
    if (b) show(scenes.findIndex((s) => s.slug === b.dataset.pick), { history: true });
  });

  /* ---------- Keys ---------- */
  const visible = () => {
    const box = root.getBoundingClientRect();
    return box.bottom > innerHeight * 0.25 && box.top < innerHeight * 0.75;
  };
  document.addEventListener("keydown", (e) => {
    if (e.altKey || e.ctrlKey || e.metaKey || e.defaultPrevented) return;
    const target = e.target as HTMLElement;
    if (target.closest("input, textarea, select, [contenteditable]")) return;
    const expanded = document.body.classList.contains("expanded");
    if (e.key === "Escape" && expanded) return setExpanded(false);
    if (!expanded && !visible()) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      show(at + (e.key === "ArrowLeft" ? -1 : 1), { history: true });
    } else if (e.key.toLowerCase() === "f" && mode === "flip") flip();
  });

  /* ---------- Full screen ---------- */
  // A fixed layer rather than the Fullscreen API: iPhone Safari only gives that to video.
  // While it covers the page, everything behind it leaves the tab order and the accessibility tree.
  let behind: HTMLElement[] = [];
  function setExpanded(on: boolean) {
    document.body.classList.toggle("expanded", on);
    root.classList.toggle("is-expanded", on);
    expand.setAttribute("aria-pressed", String(on));
    expand.querySelector("span")!.textContent = on ? "Close" : "Full screen";
    for (const el of behind) el.inert = false;
    behind = [];
    if (on) {
      for (let at: HTMLElement = root; at.parentElement; at = at.parentElement)
        for (const sib of at.parentElement.children) if (sib !== at && sib instanceof HTMLElement && !sib.inert) behind.push(sib);
      for (const el of behind) el.inert = true;
      expand.focus();
    }
  }
  expand.addEventListener("click", () => setExpanded(!document.body.classList.contains("expanded")));

  /* ---------- Links from cards and other pages ---------- */
  const fromHash = (scroll: boolean) => {
    const i = scenes.findIndex((s) => `#${s.slug}` === location.hash);
    if (i >= 0) show(i, { scroll });
  };
  addEventListener("hashchange", () => fromHash(true));
  addEventListener("f3d:show", (e) => {
    const i = scenes.findIndex((s) => s.slug === (e as CustomEvent<string>).detail);
    if (i >= 0) show(i, { scroll: true, history: true });
  });
  // Arriving from a card on the front page: the browser has jumped to that card, so bring the viewer back.
  fromHash(true);
  setMode("wipe");
  place(50);
}
