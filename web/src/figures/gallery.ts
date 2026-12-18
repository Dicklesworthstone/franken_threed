/**
 * The examples viewer: one example at a time, stock Three.js under the seam and Studio beside it.
 * Wipe, side by side or flip; ← and → step through all forty; #slug opens one; Full screen fills the window.
 * Live runs both real pages in frames behind the same seam, and a drag in the picture turns both cameras.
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
  /** `steer`: the example has camera controls, so a drag turns its camera. */
  live?: Pair & { steer: boolean; size: string; mb: number };
}
/** Above this, an example waits for Run live instead of loading as the viewer steps onto it. */
const HEAVY_MB = 40;
type Frame = HTMLIFrameElement & { held?: Element | null };
type FrameWindow = Window & typeof globalThis;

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
  // Stills: a press anywhere moves the seam. Live: only the seam does, and the rest of the picture turns the scenes.
  let dragging = false;
  let turning: { x: number; y: number; moved: boolean } | null = null;
  const fromPointer = (x: number) => {
    const box = stage.getBoundingClientRect();
    place(((x - box.left) / box.width) * 100);
  };
  stage.addEventListener("pointerdown", (e) => {
    const onSeam = !!(e.target as Element).closest(".seam");
    if (isLive() && !onSeam) {
      turning = { x: e.clientX, y: e.clientY, moved: false };
      stage.setPointerCapture(e.pointerId);
      relay(e);
      return;
    }
    if (mode !== "wipe" || e.button !== 0) return;
    dragging = true;
    stage.setPointerCapture(e.pointerId);
    stage.classList.add("dragging");
    fromPointer(e.clientX);
  });
  stage.addEventListener("pointermove", (e) => {
    if (dragging) fromPointer(e.clientX);
    else if (turning) {
      if (Math.hypot(e.clientX - turning.x, e.clientY - turning.y) > 6) turning.moved = true;
      relay(e);
    }
  });
  const stop = (e: PointerEvent) => {
    if (turning) {
      relay(e);
      // A tap in Flip still switches sides; a drag only turns the cameras.
      if (e.type === "pointerup" && !turning.moved && mode === "flip") flip();
      turning = null;
    }
    dragging = false;
    stage.classList.remove("dragging");
  };
  stage.addEventListener("pointerup", stop);
  stage.addEventListener("pointercancel", stop);
  stage.addEventListener("contextmenu", (e) => isLive() && e.preventDefault());
  // The wheel zooms only in full screen, so it never takes the page's scroll.
  stage.addEventListener("wheel", (e) => {
    if (!isLive() || !document.body.classList.contains("expanded")) return;
    e.preventDefault();
    relay(e);
  }, { passive: false });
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
  // Touch screens have no keys to mention, and a phone stacks the pair instead of setting it side by side.
  function howTo() {
    const touch = matchMedia("(hover: none)").matches;
    const turn = isLive() && scenes[at]!.live?.steer ? " Drag the scene to turn both cameras." : "";
    if (mode === "flip") return `Showing ${flipLabel()}. ${touch ? "Tap the picture to switch." : "Click the picture or press F to switch."}${turn}`;
    if (mode === "pair") return `${matchMedia("(max-width: 699px)").matches ? "Stock Three.js on top, Studio below." : "Stock Three.js on the left, Studio on the right."}${turn}`;
    if (isLive()) return `Drag the seam to compare.${turn}`;
    return touch ? "Drag the seam, or use the arrows to move through the examples." : "Drag the seam, or press ← and → to move through the examples.";
  }
  function setMode(v: string) {
    mode = v;
    modes.set(v);
    stage.dataset.mode = v;
    flipHit.hidden = v !== "flip";
    seam.hidden = v !== "wipe";
    if (v === "flip") stage.dataset.showing = showingStudio ? "studio" : "stock";
    say(isLive() ? `Live. ${howTo()}` : howTo());
  }
  const flip = () => {
    showingStudio = !showingStudio;
    stage.dataset.showing = showingStudio ? "studio" : "stock";
    say(`Showing ${flipLabel()}.`);
  };
  // Live, the picture's own taps go through the stage handler above; this button still answers the keyboard.
  flipHit.addEventListener("click", (e) => (isLive() && e.detail > 0 ? undefined : flip()));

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

  /* ---------- Live ---------- */
  const liveBox = $(stage, ".live");
  const liveButton = $<HTMLButtonElement>(root, "[data-live]");
  const studioLink = $<HTMLAnchorElement>(root, "[data-studio]");
  let frames: Frame[] = [];
  let anchor: Frame | undefined;
  let wanted = false;
  let job = 0;
  function isLive() {
    return stage.classList.contains("is-live");
  }
  let adapter: Promise<boolean> | undefined;
  const gpu = () =>
    (adapter ??= (async () => {
      const g = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
      return !!(g && (await g.requestAdapter().catch(() => null)));
    })());
  const button = (state: "off" | "loading" | "on") => {
    liveButton.setAttribute("aria-pressed", String(state !== "off"));
    liveButton.querySelector("span")!.textContent = state === "off" ? "Run live" : state === "loading" ? "Loading…" : "Stop live";
  };

  // Leaving a pair blanks both frames first, so their GPU devices go before the next pair asks for one.
  function drop() {
    job++;
    for (const f of frames) {
      f.src = "about:blank";
      f.remove();
    }
    frames = [];
    liveBox.hidden = true;
    stage.classList.remove("is-live", "warming", "steer");
    angles.hidden = !scenes[at]!.orbit;
  }

  // `auto` is any start the visitor did not ask for by pressing Run live: arriving, or stepping while live.
  async function goLive(auto = false) {
    drop();
    const mine = job;
    const s = scenes[at]!;
    if (!wanted || !s.live) {
      button("off");
      if (wanted) say(`${s.title} shows its captures here. The next example runs live again.`);
      return;
    }
    if (auto && s.live.mb > HEAVY_MB) {
      button("off");
      say(`${s.title} fetches about ${s.live.size} to run live, so it waits for Run live.`);
      return;
    }
    button("loading");
    if (!(await gpu())) {
      wanted = false;
      drop();
      button("off");
      if (!auto)
        say(
          "gpu" in navigator
            ? "This browser has WebGPU but no usable GPU adapter, so the live pages can’t run here. The pictures are real captures."
            : "Running live needs WebGPU, which recent Chrome, Edge and Safari have. The pictures are real captures.",
        );
      return;
    }
    if (mine !== job) return;
    if (angle === "orbit") {
      angle = "main";
      angleSeg.set("main");
      void paint();
    }
    angles.hidden = true;
    say(`Loading both pages, about ${s.live.size}…`);
    liveBox.hidden = false;
    stage.classList.add("warming");
    let loaded = 0;
    frames = (["studio", "stock"] as const).map((v) => {
      const f: Frame = document.createElement("iframe");
      f.className = v === "stock" ? "before" : "after";
      f.title = `${s.title}, ${v === "stock" ? "stock Three.js r186" : "after f3d build with Studio"}, running live`;
      f.tabIndex = -1;
      f.src = s.live![v];
      f.addEventListener(
        "load",
        () => {
          if (mine !== job) return;
          guard(f);
          if (++loaded === 2) void settle(mine);
        },
        { once: true },
      );
      liveBox.append(f);
      return f;
    });
  }

  // Shows the frames once both have stopped fetching for a moment, so the pictures cover the wait.
  async function settle(mine: number) {
    const count = () => frames.reduce((n, f) => n + (f.contentWindow?.performance.getEntriesByType("resource").length ?? 0), 0);
    let last = -1;
    for (let quiet = 0, waited = 0; quiet < 800 && waited < 15_000; waited += 200) {
      await new Promise((r) => setTimeout(r, 200));
      if (mine !== job) return;
      const n = count();
      quiet = n === last ? quiet + 200 : 0;
      last = n;
    }
    // A phone docks each example's control panel along the bottom; folding it, as a tap on its title would, frees the picture.
    if (matchMedia("(max-width: 699px)").matches)
      for (const f of frames) f.contentDocument?.querySelector<HTMLElement>(".lil-gui.root:not(.closed) > .title")?.click();
    stage.classList.remove("warming");
    stage.classList.add("is-live");
    stage.classList.toggle("steer", !!scenes[at]!.live?.steer);
    button("on");
    say(`Live: both pages are running in your browser. ${howTo()}`);
  }

  // A relayed pointer is not a real one inside the frame, so capturing it would throw and stop the page's controls.
  function guard(f: Frame) {
    const w = f.contentWindow as FrameWindow | null;
    if (!w) return;
    const proto = w.Element.prototype;
    for (const name of ["setPointerCapture", "releasePointerCapture"] as const) {
      const real = proto[name];
      proto[name] = function (this: Element, id: number) {
        try {
          real.call(this, id);
        } catch {}
      };
    }
  }

  // Sends a pointer or wheel event to both pages at the same spot in each picture, so both cameras turn together.
  function relay(e: PointerEvent | WheelEvent) {
    if (e.type === "pointerdown" || e.type === "wheel" || !anchor)
      anchor = frames.find((f) => {
        const b = f.getBoundingClientRect();
        return e.clientX >= b.left && e.clientX <= b.right && e.clientY >= b.top && e.clientY <= b.bottom;
      }) ?? frames[0];
    if (!anchor) return;
    const from = anchor.getBoundingClientRect();
    // Frames scrolled out of sight are hidden and have no size until the observer shows them again.
    if (!from.width || !from.height) return;
    const u = (e.clientX - from.left) / from.width;
    const v = (e.clientY - from.top) / from.height;
    for (const f of frames) {
      const w = f.contentWindow as FrameWindow | null;
      const doc = f.contentDocument;
      if (!w || !doc) continue;
      const x = u * w.innerWidth;
      const y = v * w.innerHeight;
      if (e.type === "pointerdown") f.held = doc.elementFromPoint(x, y);
      const target = f.held ?? doc.elementFromPoint(x, y) ?? doc.body;
      const init = { bubbles: true, cancelable: true, composed: true, clientX: x, clientY: y, screenX: x, screenY: y, button: e.button, buttons: e.buttons, ctrlKey: e.ctrlKey, shiftKey: e.shiftKey, altKey: e.altKey, metaKey: e.metaKey };
      if (e instanceof PointerEvent)
        target.dispatchEvent(new w.PointerEvent(e.type, { ...init, pointerId: e.pointerId, pointerType: e.pointerType, isPrimary: e.isPrimary, pressure: e.pressure, width: e.width, height: e.height }));
      else target.dispatchEvent(new w.WheelEvent("wheel", { ...init, deltaX: e.deltaX, deltaY: e.deltaY, deltaZ: e.deltaZ, deltaMode: e.deltaMode }));
      if (e.type === "pointerup" || e.type === "pointercancel") f.held = null;
    }
    if (e.type === "pointerup" || e.type === "pointercancel") anchor = undefined;
  }

  // Set below on a roomy desktop; the visitor's own choice on the button ends it.
  let sight: IntersectionObserver | undefined;
  liveButton.addEventListener("click", () => {
    sight?.disconnect();
    if (!frames.length) {
      wanted = true;
      return void goLive();
    }
    wanted = false;
    drop();
    button("off");
    say(`Stopped. ${howTo()}`);
  });
  // Off screen, the frames are hidden so neither page keeps drawing.
  new IntersectionObserver(([e]) => {
    liveBox.style.display = e?.isIntersecting || !frames.length ? "" : "none";
  }).observe(stage);
  // A desktop with room to spare starts live as soon as the viewer comes into sight; phones and saved data wait for the button.
  const roomy = matchMedia("(hover: hover) and (pointer: fine) and (min-width: 900px)").matches;
  const saving = (navigator as Navigator & { connection?: { saveData?: boolean } }).connection?.saveData;
  if (roomy && !saving && !reduced) {
    sight = new IntersectionObserver(
      ([e], seen) => {
        if (!e?.isIntersecting) return;
        seen.disconnect();
        wanted = true;
        void goLive(true);
      },
      { threshold: 0.3 },
    );
    sight.observe(stage);
  }

  function show(i: number, how: { scroll?: boolean; history?: boolean } = {}) {
    at = (i + scenes.length) % scenes.length;
    const s = scenes[at]!;
    out.count.textContent = `${String(at + 1).padStart(2, "0")} / ${scenes.length}`;
    out.route.textContent = s.route;
    out.title.textContent = s.title;
    out.link.firstChild!.textContent = `${s.slug}.html`;
    out.link.href = s.href;
    studioLink.hidden = !s.live;
    if (s.live) studioLink.href = s.live.studio;
    angles.hidden = !s.orbit || wanted;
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
    if (wanted) void goLive(true);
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
  // While the viewer is out of the flow, scroll anchoring moves the page under it; closing puts the page back.
  let scrolled = 0;
  function setExpanded(on: boolean) {
    if (on) scrolled = scrollY;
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
    } else scrollTo({ top: scrolled, behavior: "instant" });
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
