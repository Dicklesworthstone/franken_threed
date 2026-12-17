import { escape } from "./layout";

const ICONS = {
  down: '<path d="M12 5v14M6 13l6 6 6-6"/>',
  right: '<path d="M5 12h14M13 6l6 6-6 6"/>',
  left: '<path d="M19 12H5M11 6l-6 6 6 6"/>',
  out: '<path d="M8 6h10v10M18 6 6 18"/>',
  play: '<path d="M8 5.500v13l10.500-6.500z"/>',
  stop: '<path d="M7 7h10v10H7z"/>',
  menu: '<path d="M4 8h16M4 16h16"/>',
  check: '<path d="m5 12.500 4.500 4.500L19 7.500"/>',
  cross: '<path d="M6 6l12 12M18 6 6 18"/>',
  copy: '<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M15 9V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v7a2 2 0 0 0 2 2h3"/>',
  save: '<path d="M12 4v11M7 11l5 5 5-5M5 20h14"/>',
  star: '<path d="m12 3.600 2.600 5.300 5.800.800-4.200 4.100 1 5.800-5.200-2.700-5.200 2.700 1-5.800-4.200-4.100 5.800-.800z"/>',
} as const;
export type Icon = keyof typeof ICONS;
export const icon = (name: Icon) =>
  `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name]}</svg>`;

/** A heading with one phrase picked out: `Your scene, *relit*.` */
export const title = (s: string) => escape(s).replace(/\*(.+?)\*/g, '<em class="g">$1</em>');

/** Inline copy: `code`, **bold** and [links](url). */
export const copy = (s: string) =>
  escape(s)
    .replace(/`(.+?)`/g, "<code>$1</code>")
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\[(.+?)\]\((.+?)\)/g, '<a class="txt" href="$2">$1</a>');

export interface Chapter {
  id: string;
  label: string;
  short: string;
  colour: string;
  title: string;
  thesis: string;
}

export const chapter = (c: Chapter, body: string) => `
<div class="chapter" data-chapter="${c.id}" style="--chapter:${c.colour}">
<section class="opener" id="${c.id}" aria-labelledby="${c.id}-title"><div class="wrap"><div class="reveal">
<p class="kick"><span class="joint on" aria-hidden="true"></span>${escape(c.label)}</p>
<h2 class="d2" id="${c.id}-title">${title(c.title)}</h2><p class="lede">${copy(c.thesis)}</p></div></div></section>${body}</div>`;

export const section = (o: { id: string; title: string; kicker?: string; body: string }) => `
<section class="sec" id="${o.id}" aria-labelledby="${o.id}-title"><div class="wrap"><div class="sec-head reveal"><h3 class="d3" id="${o.id}-title">${title(o.title)}</h3>${o.kicker ? `<p class="kicker">${copy(o.kicker)}</p>` : ""}</div>${o.body}</div></section>`;

/** A figure: one line that says what to do with it, the thing itself, and a footnote where one helps. */
export const figure = (o: { name: string; todo: string; tag?: string; note?: string; body: string; className?: string }) => `
<figure class="fig reveal ${o.className ?? ""}" id="fig-${o.name}" data-fig="${o.name}"><header class="fig-head"><p class="todo">${copy(o.todo)}</p>${o.tag ? `<span class="tagged">${escape(o.tag)}</span>` : ""}</header><div class="fig-body">${o.body}</div>${o.note ? `<figcaption class="fig-foot">${copy(o.note)}</figcaption>` : ""}</figure>`;

export const seg = (name: string, label: string, options: [value: string, text: string][], on: string) =>
  `<div class="seg" role="group" aria-label="${escape(label)}" data-seg="${name}">${options
    .map(([v, text]) => `<button type="button" data-v="${v}" aria-pressed="${v === on}">${escape(text)}</button>`)
    .join("")}</div>`;
