/** Serve emitted applications without upstream aliases. */
import { createHash, randomBytes } from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { resolveStaticFile, serveStaticFile } from "../compat-facade/static-files.mjs";
import { documentRelativePath, normalizeDocumentRoot } from "./document_urls.mjs";
import { htmlContextTags } from "./html_parser.mjs";

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8", ".htm": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8", ".json": "application/json",
  ".wasm": "application/wasm", ".wgsl": "text/plain; charset=utf-8",
  ".glsl": "text/plain; charset=utf-8", ".gltf": "model/gltf+json", ".glb": "model/gltf-binary",
  ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
  ".webp": "image/webp", ".avif": "image/avif", ".gif": "image/gif", ".ico": "image/x-icon",
  ".ktx2": "image/ktx2", ".woff": "font/woff", ".woff2": "font/woff2", ".ttf": "font/ttf",
  ".mp4": "video/mp4", ".webm": "video/webm", ".mp3": "audio/mpeg", ".wav": "audio/wav",
};

// Only accept the expressions the packer emits. Never splice free-form report
// text into a header, even when the sibling report came with the right HTML.
const CSP_SOURCES = new Map([
  ["script-src", ["data:", "blob:", "'wasm-unsafe-eval'"]], ["worker-src", ["blob:", "data:"]],
  ["style-src-attr", ["'unsafe-hashes'"]],
  ["img-src", ["data:", "blob:"]], ["connect-src", ["data:", "blob:"]],
  ...["style", "font", "media"].map(kind => [kind + "-src", ["data:"]]),
]);

function readStandalone(root, entry) {
  if (!entry) throw new Error("--csp requires a single standalone HTML entry");
  const filename = path.join(root, entry);
  const report = resolveStaticFile(root, filename.slice(0, -path.extname(filename).length) + ".f3d-report.json");
  if (!report) throw new Error("--csp requires the sibling .f3d-report.json from f3d build --standalone");
  let app;
  try {
    app = JSON.parse(fs.readFileSync(report, "utf8"))?.application;
  } catch (error) {
    throw new Error(`Cannot read --csp report ${report}: ${error.message}`, {cause: error});
  }
  const pack = app?.single_html;
  if (app?.deployment !== "standalone" || !pack || pack.deployment === "networked-html")
    throw new Error("--csp requires a standalone build without live imports");
  // Keep the verified bytes for the lifetime of the listener. Reopening the
  // path per request could apply a stale policy after a rebuild.
  const bytes = fs.readFileSync(resolveStaticFile(root, filename));
  if (pack.outputBytes !== bytes.length || pack.outputSha256 !== createHash("sha256").update(bytes).digest("hex"))
    throw new Error("--csp report does not match the HTML bytes. Rebuild with f3d build --standalone");
  return {bytes, pack};
}

function standalonePolicy(sources) {
  if (!sources || typeof sources !== "object" || Array.isArray(sources))
    throw new Error("--csp requires a report with cspSources");
  // The packer preserves local <base href> elements for URL reflection.
  const policy = ["default-src 'none'", "base-uri 'self'"];
  for (const [name, values] of Object.entries(sources)) {
    const allowed = CSP_SOURCES.get(name);
    const hashes = name === "script-src" || name === "style-src" || name === "style-src-attr";
    if (!allowed || !Array.isArray(values) || !values.length || !values.every(value =>
      allowed.includes(value) || (hashes && typeof value === "string" && /^'sha256-[a-zA-Z0-9+/]{43}='$/.test(value))))
      throw new Error("Invalid --csp source in standalone report");
    if (name !== "script-src") policy.push(name + " " + values.join(" "));
  }
  // Keep script-src last for the per-response nonce.
  const scripts = sources["script-src"] ?? [];
  if (scripts.length) policy.push("script-src " + scripts.join(" "));
  return policy.join("; ");
}

function bootstrapOffset(bytes, pack) {
  const scripts = pack.cspSources["script-src"] ?? [];
  const bootstrap = pack.importMapBootstrap;
  if (!bootstrap && !pack.blobModules && !scripts.includes("blob:")) return -1;
  if (!pack.blobModules || bootstrap?.requiresResponseNonce !== true || !scripts.includes("blob:") ||
      !scripts.includes(bootstrap.scriptHash))
    throw new Error("Incomplete --csp import map bootstrap report");
  const html = bytes.toString("utf8");
  let offset = -1;
  for (const tag of htmlContextTags(html)) {
    if (tag.name !== "script" || tag.closing || tag.attributes || !tag.body) continue;
    const hash = createHash("sha256").update(tag.body.replace(/\r\n?/g, "\n")).digest("base64");
    if ("'sha256-" + hash + "'" !== bootstrap.scriptHash) continue;
    if (offset !== -1) throw new Error("Ambiguous --csp import map bootstrap");
    offset = Buffer.byteLength(html.slice(0, tag.bodyStart - 1));
  }
  if (offset === -1) throw new Error("Missing --csp import map bootstrap");
  return offset;
}

function standaloneResponder(root, entry) {
  const {bytes, pack} = readStandalone(root, entry);
  const header = standalonePolicy(pack.cspSources);
  const offset = bootstrapOffset(bytes, pack);
  return (request, response) => {
    const nonce = offset === -1 ? "" : randomBytes(24).toString("base64");
    const attribute = nonce ? ` nonce="${nonce}"` : "";
    response.writeHead(200, {
      "Content-Type": MIME_TYPES[".html"],
      "Content-Length": bytes.length + attribute.length,
      "Content-Security-Policy": nonce ? header + ` 'nonce-${nonce}'` : header,
    });
    if (request.method === "HEAD") return response.end();
    if (!nonce) return response.end(bytes);
    response.write(bytes.subarray(0, offset));
    response.write(attribute);
    response.end(bytes.subarray(offset));
  };
}

export async function startApplicationServer(target, { port = 8080, isolate = false, csp = false, documentRoot = null } = {}) {
  if (!Number.isInteger(port) || port < 0 || port > 65535)
    throw new RangeError("Port must be an integer from 0 to 65535");
  const absolute = path.resolve(target), stat = fs.statSync(absolute);
  if (!stat.isDirectory() && (!stat.isFile() || !/\.html?$/i.test(absolute)))
    throw new Error("Serve expects an application directory or an HTML file");
  const declaredRoot = normalizeDocumentRoot(documentRoot);
  const relativeTarget = declaredRoot ? documentRelativePath(absolute, declaredRoot) : null;
  const root = fs.realpathSync(declaredRoot ?? (stat.isDirectory() ? absolute : path.dirname(absolute)));
  const directory = stat.isDirectory() ? relativeTarget ?? "" : "";
  let entry = stat.isFile() ? relativeTarget ?? path.basename(absolute) : null;
  if (entry && !resolveStaticFile(root, path.join(root, entry)))
    throw new Error("The HTML entry is unavailable");
  if (!entry) {
    const index = path.posix.join(directory, "index.html");
    if (resolveStaticFile(root, path.join(root, index))) entry = index;
    else {
      const html = fs.readdirSync(path.join(root, directory), { withFileTypes: true })
        .filter(item => item.isFile() && /\.html?$/i.test(item.name)).map(item => item.name);
      if (html.length === 1) entry = path.posix.join(directory, html[0]);
    }
  }
  const encodePath = value => value.split("/").map(encodeURIComponent).join("/");
  const entryPath = entry ? "/" + encodePath(entry) : directory ? "/" + encodePath(directory) + "/" : "/";
  const respond = csp ? standaloneResponder(root, entry) : null;
  const server = http.createServer((request, response) => {
    response.setHeader("Cache-Control", "no-store");
    if (isolate) {
      response.setHeader("Cross-Origin-Opener-Policy", "same-origin");
      response.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
    }
    if (request.method !== "GET" && request.method !== "HEAD") {
      response.writeHead(405, { Allow: "GET, HEAD" });
      response.end("Method not allowed");
      return;
    }
    let url, pathname;
    try {
      url = new URL(request.url, "http://127.0.0.1");
      pathname = decodeURIComponent(url.pathname);
      if (pathname.includes("\\") || /[\u0000-\u001f\u007f]/.test(pathname)) throw new URIError();
    } catch {
      response.writeHead(400, { "Content-Type": "text/plain; charset=utf-8" });
      response.end("Invalid request URL");
      return;
    }
    // A named build entry keeps its own document URL, including reload queries.
    if (pathname === "/" && entry && entry !== "index.html") {
      response.writeHead(302, { Location: entryPath + url.search });
      response.end();
      return;
    }
    if (pathname.endsWith("/")) pathname += "index.html";
    if (respond) {
      if (pathname === "/" + entry) return respond(request, response);
    } else {
      const filename = path.resolve(root, pathname.replace(/^\/+/, ""));
      if (serveStaticFile(request, response, filename, root, root, MIME_TYPES)) return;
    }
    response.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
    response.end("File not found; select an HTML entry explicitly if this directory has multiple pages");
  });
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, "127.0.0.1", () => {
      server.off("error", reject);
      resolve();
    });
  });
  const baseUrl = `http://127.0.0.1:${server.address().port}`;
  let closing;
  return {
    root, server, port: server.address().port, url: baseUrl + entryPath,
    close() {
      return closing ??= new Promise((resolve, reject) => {
        server.close(error => error ? reject(error) : resolve());
        server.closeAllConnections();
      });
    },
  };
}

export async function serveApplicationCommand(args, { format = "text" } = {}) {
  let target, port = 8080, isolate = false, csp = false, documentRoot = null;
  for (let index = 0; index < args.length; index++) {
    const arg = args[index];
    if (arg === "--help" || arg === "-h") {
      console.log("Usage: node tools/ingest/cli.mjs serve <directory-or-html> [--document-root directory] [--port 8080] [--isolate] [--csp]");
      return;
    }
    if (arg === "--isolate") isolate = true;
    else if (arg === "--csp") csp = true;
    else if (arg === "--port" && /^\d+$/.test(args[index + 1] ?? "")) port = Number(args[++index]);
    else if (arg === "--document-root" && args[index + 1] && !args[index + 1].startsWith("-")) documentRoot = args[++index];
    else if (!arg.startsWith("-") && !target) target = arg;
    else throw new Error(`Invalid serve argument: ${arg}`);
  }
  if (!target) throw new Error("serve requires an application directory or HTML file");
  const running = await startApplicationServer(target, { port, isolate, csp, documentRoot });
  const stop = async () => {
    process.off("SIGINT", stop);
    process.off("SIGTERM", stop);
    await running.close();
  };
  process.once("SIGINT", stop);
  process.once("SIGTERM", stop);
  if (format === "json") {
    console.log(JSON.stringify({ schema_version: "1.0.0", command: "serve", url: running.url, isolate, ...(csp && {csp}) }));
    return;
  }
  console.log(`Serving application at ${running.url}`);
  if (csp) console.log("Content Security Policy enabled for the standalone page.");
  if (isolate) console.log("Cross-origin isolation enabled (COOP same-origin; COEP require-corp).");
}
