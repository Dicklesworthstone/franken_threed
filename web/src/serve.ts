/**
 * Serves the built site locally the way the Worker does: index.html for directories and the 404 page
 * otherwise. PORT and OUT_DIR choose the port and folder.
 */
import { existsSync, statSync } from "node:fs";
import { join, normalize, resolve, sep } from "node:path";

const out = resolve(import.meta.dir, "..", process.env.OUT_DIR ?? "out");

const file = (path: string) => {
  const target = normalize(join(out, decodeURIComponent(path)));
  if (target !== out && !target.startsWith(out + sep)) return undefined;
  if (existsSync(target) && statSync(target).isFile()) return target;
  const index = join(target, "index.html");
  return existsSync(index) ? index : undefined;
};

/** Port 0 takes any free port, which is what the smoke test wants. */
export const serve = (port: number) =>
  Bun.serve({
    port,
    hostname: "127.0.0.1",
    fetch(request) {
      const found = file(new URL(request.url).pathname);
      if (!found)
        return new Response(Bun.file(join(out, "404.html")), {
          status: 404,
          headers: { "content-type": "text/html; charset=utf-8" },
        });
      return new Response(Bun.file(found), { headers: { "cache-control": "no-store" } });
    },
  });

if (import.meta.main) {
  const server = serve(Number(process.env.PORT ?? 8791));
  console.log(`serving ${out} at ${server.url}`);
}
