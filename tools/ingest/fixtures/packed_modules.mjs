import { resolveObjectURL } from "node:buffer";
import { createContext, runInContext } from "node:vm";

// Read one packed entry and its resolved imports for native Node ESM tests.
export async function packedModules(html) {
  let map = /<script type="importmap">([\s\S]*?)<\/script>/.exec(html)?.[1];
  if (!map) {
    // Large modules install the map and entry at parser time. Run the emitted
    // bootstrap and writer for these single-entry fixtures before starting ESM.
    const context = createContext({Blob, URL, atob, document: {
      createElement: () => ({}), currentScript: {after(tag) { map = tag.textContent; }, remove() {}},
      write(tag) { html += tag; },
    }});
    for (const [, script] of html.matchAll(/<script>([\s\S]*?)<\/script>/g)) runInContext(script, context);
  }
  const imports = JSON.parse(map).imports;
  let url = /<script type="module" src="([^"]+)"/.exec(html)[1];
  // Node's Blob registry is thread-local and its ESM loader accepts data:
  // URLs. Keep aliases identical and byte-equal, distinct modules separate.
  for (const key of new Set([url, ...Object.values(imports)])) {
    if (!key.startsWith("blob:")) continue;
    const blob = resolveObjectURL(key);
    const target = `data:${blob.type};base64,${Buffer.from(await blob.arrayBuffer()).toString("base64")}#${key}`;
    URL.revokeObjectURL(key);
    if (url === key) url = target;
    for (const name of Object.keys(imports)) if (imports[name] === key) imports[name] = target;
  }
  return { imports, url };
}
