import { $$, seg } from "./lib";

export default function rendering(root: HTMLElement) {
  const spreads = $$(root, "[data-topic]");
  const show = (topic: string) => {
    for (const spread of spreads) spread.hidden = spread.dataset.topic !== topic;
  };
  const picker = seg(root, "topic", show);
  show(picker.value);

  for (const name of ["angle", "glance", "history"]) {
    const steps = $$<SVGGElement>(root, `[data-study="${name}"]`);
    const legends = $$(root, `[data-legend="${name}"]`);
    seg(root, name, (step) => {
      for (const g of steps) g.setAttribute("display", g.dataset.step === step ? "inline" : "none");
      for (const p of legends) p.hidden = p.dataset.step !== step;
    });
  }

  const frames = $$<SVGGElement>(root, "[data-frame]");
  const captions = $$(root, "[data-caption]");
  seg(root, "frame", (frame) => {
    for (const group of frames) group.setAttribute("display", group.dataset.frame === frame ? "inline" : "none");
    for (const p of captions) p.hidden = p.dataset.caption !== frame;
  });
}
