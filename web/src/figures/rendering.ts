import { $$, seg } from "./lib";

export default function rendering(root: HTMLElement) {
  const spreads = $$(root, "[data-topic]");
  const show = (topic: string) => {
    for (const spread of spreads) spread.hidden = spread.dataset.topic !== topic;
  };
  const picker = seg(root, "topic", show);
  show(picker.value);

  const frames = $$<SVGGElement>(root, "[data-frame]");
  const captions = $$(root, "[data-caption]");
  seg(root, "frame", (frame) => {
    for (const group of frames) group.setAttribute("display", group.dataset.frame === frame ? "inline" : "none");
    for (const p of captions) p.hidden = p.dataset.caption !== frame;
  });
}
