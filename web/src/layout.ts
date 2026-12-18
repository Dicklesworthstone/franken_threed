import { icon } from "./parts";

export const origin = "https://frankenthreed.com";
export const repo = "https://github.com/Dicklesworthstone/franken_threed";
export const plan = `${repo}/blob/main/COMPREHENSIVE_PLAN_FOR_THE_DESIGN_OF_FRANKENTHREED.md`;
export const escape = (s: string) =>
  s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");

/** Three.js's own axis colours inside a cube, with the left edge sewn shut. */
export const mark = `<svg class="mark" viewBox="0 0 34 34" aria-hidden="true"><path class="cube" d="M17 3 29.100 10v14L17 31 4.900 24V10z"/><path class="y" d="M17 17V3"/><path class="x" d="m17 17 12.100 7"/><path class="z" d="M17 17 4.900 24"/><path class="stitch" d="M2.300 13.200h5.200M2.300 17h5.200M2.300 20.800h5.200"/></svg>`;

export interface Shell {
  title: string;
  path: string;
  body: string;
  description?: string;
  nav?: string;
  head?: string;
  solid?: boolean;
  /** The 1200×630 card for most sites, and the 1200×600 one for X. */
  share: { src: string; x: string; alt: string };
  version: (file: string) => string;
}

const siblings: [name: string, to: string][] = [
  ["FrankenRobotics", "https://frankenrobotics.com"],
  ["FrankenMining", "https://frankenmining.com"],
  ["FrankenAccounting", "https://frankenaccounting.com"],
];

export function shell(o: Shell) {
  const description =
    o.description ??
    "One build command moves an unmodified Three.js r186 page onto FrankenThreeD’s WebGPU renderer. Keep the frame you wrote, or let Studio relight the scenes it recognises.";
  const full = o.path === "/" ? o.title : `${o.title} · FrankenThreeD`;
  const nav = o.nav ?? `<a href="/">Front page</a>`;
  // Every page but the examples page itself points there from the header.
  const elsewhere = o.path !== "/examples/";
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"><meta name="theme-color" content="#07080b"><title>${escape(full)}</title><meta name="description" content="${escape(description)}"><link rel="canonical" href="${origin + o.path}"><meta property="og:type" content="website"><meta property="og:site_name" content="FrankenThreeD"><meta property="og:title" content="${escape(full)}"><meta property="og:description" content="${escape(description)}"><meta property="og:url" content="${origin + o.path}"><meta property="og:image" content="${origin + o.share.src}"><meta property="og:image:type" content="image/jpeg"><meta property="og:image:width" content="1200"><meta property="og:image:height" content="630"><meta property="og:image:alt" content="${escape(o.share.alt)}"><meta name="twitter:card" content="summary_large_image"><meta name="twitter:title" content="${escape(full)}"><meta name="twitter:description" content="${escape(description)}"><meta name="twitter:image" content="${origin + o.share.x}"><meta name="twitter:image:alt" content="${escape(o.share.alt)}"><link rel="icon" href="/icon.svg" type="image/svg+xml"><link rel="preload" href="/fonts/inter-latin.woff2" as="font" type="font/woff2" crossorigin><link rel="stylesheet" href="${o.version("/site.css")}">${o.head ?? ""}<script type="module" src="${o.version("/site.js")}"></script></head>
<body${o.solid ? ' class="solid"' : ""}><a class="skip" href="#main">Skip to content</a><header class="top"><div class="bar"><a href="/" class="brand">${mark}FrankenThreeD</a><nav class="chapters" aria-label="Chapters">${nav}</nav><div class="tools">${elsewhere ? `<a class="btn sm ex" href="/examples/">Examples</a>` : ""}<a class="btn sm plan" href="${plan}">The plan</a><a class="btn go sm" href="${repo}">GitHub${icon("out")}</a><details class="menu"><summary aria-label="Menu">${icon("menu")}</summary><nav aria-label="Menu">${nav}${elsewhere ? `<a href="/examples/">Examples</a>` : ""}<a href="${plan}">The plan</a><a class="btn go" href="${repo}">GitHub${icon("out")}</a></nav></details></div></div><span class="progress" aria-hidden="true"><i></i></span></header>
<main id="main">${o.body}</main><footer class="end"><div class="wrap"><div class="end-top"><a href="/" class="brand">${mark}FrankenThreeD</a><nav aria-label="Project"><a href="/examples/">Examples</a><a href="${repo}">Source</a><a href="${plan}">Design plan</a><a href="${repo}/blob/main/LICENSE">License</a></nav><nav aria-label="Sibling projects">${siblings.map(([name, to]) => `<a href="${to}">${name}</a>`).join("")}</nav></div><p>FrankenThreeD is an independent project by Jeffrey Emanuel, released under the MIT license with a rider that excludes OpenAI and Anthropic. <a class="txt" href="https://threejs.org">Three.js</a> is the work of its own authors, who aren’t involved in this project. The panorama, granite and cedar in Winter Baths come from <a class="txt" href="https://polyhaven.com">Poly Haven</a>.</p></div></footer></body></html>`;
}
