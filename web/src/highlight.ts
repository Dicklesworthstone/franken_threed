/**
 * Syntax highlighting for every code block on the site, done once at build time with Shiki.
 *
 * The theme uses the site's own colours. Shell sessions get a small tokenizer of their own, because the
 * bash grammar leaves flags and paths uncoloured and a session's output should read quieter than its commands.
 */
import { createHighlighter, type ShikiTransformer } from "shiki";
import { escape } from "./layout";

const P = {
  fg: "#d9deea",
  dim: "#7f889b",
  comment: "#6a7387",
  keyword: "#ff6f8b",
  fn: "#7fb2ff",
  type: "#4fd8ea",
  prop: "#c3cce0",
  string: "#a3e27f",
  number: "#ffb45e",
  param: "#ffd7a8",
  regex: "#4fd8ea",
  tag: "#ff6f8b",
  attr: "#ffb45e",
  key: "#9cc2ff",
};

const theme = {
  name: "frankenthreed",
  type: "dark" as const,
  colors: { "editor.background": "#00000000", "editor.foreground": P.fg },
  tokenColors: [
    { settings: { foreground: P.fg } },
    { scope: ["comment", "punctuation.definition.comment"], settings: { foreground: P.comment, fontStyle: "italic" } },
    {
      scope: ["keyword", "storage", "storage.type", "storage.modifier", "keyword.operator.new", "keyword.control", "keyword.operator.expression", "variable.language.this"],
      settings: { foreground: P.keyword },
    },
    { scope: ["keyword.operator", "punctuation", "meta.brace", "punctuation.separator", "punctuation.terminator"], settings: { foreground: P.dim } },
    { scope: ["entity.name.function", "support.function", "meta.function-call entity.name.function", "variable.function"], settings: { foreground: P.fn } },
    { scope: ["entity.name.type", "entity.name.class", "support.class", "new.expr entity.name.type", "meta.class entity.name"], settings: { foreground: P.type } },
    { scope: ["variable.other.property", "meta.property.object", "variable.other.object.property", "support.variable.property"], settings: { foreground: P.prop } },
    { scope: ["meta.object-literal.key", "meta.object-literal.key string"], settings: { foreground: P.key } },
    { scope: ["variable.parameter", "meta.parameters variable"], settings: { foreground: P.param, fontStyle: "italic" } },
    { scope: ["variable.other.constant", "variable.other.readwrite.alias"], settings: { foreground: P.fg } },
    { scope: ["string", "punctuation.definition.string"], settings: { foreground: P.string } },
    { scope: ["string.regexp", "constant.other.character-class.regexp"], settings: { foreground: P.regex } },
    { scope: ["constant.numeric", "constant.language", "constant.character", "support.constant"], settings: { foreground: P.number } },
    { scope: ["punctuation.definition.template-expression", "punctuation.section.embedded"], settings: { foreground: P.keyword } },
    { scope: ["entity.name.tag", "punctuation.definition.tag"], settings: { foreground: P.tag } },
    { scope: ["entity.other.attribute-name"], settings: { foreground: P.attr } },
    { scope: ["support.type.property-name.json", "support.type.property-name"], settings: { foreground: P.key } },
    { scope: ["constant.language.json"], settings: { foreground: P.keyword } },
  ],
};

const highlighter = await createHighlighter({ themes: [theme], langs: ["javascript", "html", "json"] });

export interface CodeOptions {
  /** 1-based line numbers to pick out, each with an optional note shown beside it. */
  mark?: Record<number, string>;
  /** Lines tagged so a figure can light them up: 1-based line → space-separated keys. */
  groups?: Record<number, string>;
  numbers?: boolean;
  label?: string;
  className?: string;
}

/** Highlighted, accessible code: a `<pre>` whose lines are spans, ready for numbering and marking. */
export function code(source: string, lang: "javascript" | "html" | "json", o: CodeOptions = {}) {
  const transformer: ShikiTransformer = {
    pre(node) {
      node.properties.class = ["code", o.numbers ? "numbered" : "", o.className ?? ""].filter(Boolean).join(" ");
      delete node.properties.style;
      node.properties.tabindex = "0";
      if (o.label) node.properties["aria-label"] = o.label;
    },
    // Lines are blocks, so the newlines between them would only add blank rows.
    code(node) {
      node.children = node.children.filter((c) => !(c.type === "text" && c.value === "\n"));
    },
    line(node, line) {
      const note = o.mark?.[line];
      const groups = o.groups?.[line];
      if (note !== undefined) {
        this.addClassToHast(node, "hl");
        if (note) node.properties["data-note"] = note;
      }
      if (groups) node.properties["data-group"] = groups;
    },
  };
  return highlighter.codeToHtml(source.replace(/\n$/, ""), { lang, theme: "frankenthreed", transformers: [transformer] });
}

/** A terminal session. Lines starting with `$ ` are commands; anything else is output, and `!` marks output to stress. */
export function session(text: string, o: { label: string; groups?: Record<number, string> } = { label: "Terminal" }) {
  const lines = text.split("\n").map((raw, i) => {
    const groups = o.groups?.[i + 1];
    const attr = groups ? ` data-group="${groups}"` : "";
    if (raw.startsWith("$ ")) return `<span class="line cmd"${attr}><span class="p" aria-hidden="true">$ </span>${command(raw.slice(2))}</span>`;
    if (raw.startsWith("! ")) return `<span class="line out strong"${attr}>${escape(raw.slice(2))}</span>`;
    if (/^\s*[{}\[\]"]/.test(raw)) return `<span class="line out"${attr}>${json(raw)}</span>`;
    return `<span class="line out"${attr}>${escape(raw)}</span>`;
  });
  return `<pre class="code session" tabindex="0" aria-label="${escape(o.label)}"><code>${lines.join("")}</code></pre>`;
}

const tok = (cls: string, s: string) => `<span class="t-${cls}">${escape(s)}</span>`;

function command(line: string) {
  // Words, quoted strings and the spaces between them, kept in order.
  const parts = line.match(/'[^']*'|"[^"]*"|\s+|[^\s]+/g) ?? [];
  let word = 0;
  return parts
    .map((p) => {
      if (/^\s+$/.test(p)) return p;
      word++;
      if (p.startsWith("'") || p.startsWith('"')) return tok("str", p);
      if (word === 1) return tok("cmd", p);
      if (p.startsWith("--") || /^-[a-z]$/.test(p)) return tok("flag", p);
      if (word === 2 && /^[a-z][a-z-]*$/.test(p)) return tok("sub", p);
      if (p === "|" || p === "&&") return tok("op", p);
      if (/^\d+$/.test(p)) return tok("num", p);
      return tok("path", p);
    })
    .join("");
}

function json(line: string) {
  return line
    .split(/("(?:[^"\\]|\\.)*"\s*:?|\btrue\b|\bfalse\b|\bnull\b|-?\d+(?:\.\d+)?)/)
    .map((p) => {
      if (!p) return "";
      if (/^".*"\s*:$/.test(p)) return tok("key", p);
      if (p.startsWith('"')) return tok("str", p);
      if (/^(true|false|null)$/.test(p)) return tok("bool", p);
      if (/^-?\d/.test(p)) return tok("num", p);
      return tok("punc", p);
    })
    .join("");
}
