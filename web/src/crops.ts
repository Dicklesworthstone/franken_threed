/**
 * Cuts the close-ups for the Studio pattern cards out of the 1920×1080 stills in media/scenes.
 * Run after `bun run shots`. Each crop is taken at the same place in the stock and the Studio picture.
 */
import { mkdirSync } from "node:fs";
import { join, resolve } from "node:path";

const root = resolve(import.meta.dir, "..");

/** key → still, then the crop as width×height+left+top in the full frame. */
export const CROPS = {
  // The doors and sconces along the side: lit by the room, away from the pool's caustics.
  room: ["winter-baths-1", "720x450+1200+150"],
  floor: ["winter-baths-1", "960x600+0+480"],
  water: ["winter-baths-2", "1120x700+420+0"],
  tile: ["winter-baths-3", "960x600+880+480"],
  street: ["high-street-1", "1120x700+200+380"],
} as const;

if (import.meta.main) {
  const out = join(root, "media/crops");
  mkdirSync(out, { recursive: true });
  for (const [key, [still, rect]] of Object.entries(CROPS)) {
    for (const version of ["stock", "studio"]) {
      const from = join(root, "media/scenes", `${still}-${version}-wide.webp`);
      const to = join(out, `${key}-${version}.webp`);
      const run = Bun.spawnSync(["magick", from, "-crop", rect, "+repage", "-resize", "800x500", "-quality", "82", to]);
      if (run.exitCode !== 0) throw Error(`magick failed on ${from}: ${run.stderr.toString()}`);
    }
    console.log(`${key}: ${still} at ${rect}`);
  }
}
