import { $$, seg } from "./lib";

export default function coverage(root: HTMLElement) {
  const tiles = $$(root, "[data-size]");
  seg(root, "mip", (size) => {
    for (const tile of tiles) tile.hidden = tile.dataset.size !== size;
  });
}
