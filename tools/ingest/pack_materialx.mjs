/** Bounded MaterialX texture metadata discovery. Material compilation stays in
 * the pinned loader. File inputs inherit the nearest fileprefix, including an
 * explicitly empty prefix; prefixes are not accumulated or URL-normalized.
 * Discover all possible file inputs so runtime material selection stays live.
 */
const error = (code, message) => { throw Object.assign(new Error(`${code}: ${message}`), {code}); };
const NAME = '[A-Za-z_:][A-Za-z0-9_.:-]*';
const opening = new RegExp(`^(${NAME})([\\s\\S]*)$`);
const attribute = new RegExp(`\\s+(${NAME})\\s*=\\s*(?:"([^"]*)"|'([^']*)')`, 'y');
const predefined = {amp: '&', lt: '<', gt: '>', quot: '"', apos: "'"};

export function materialxAssetUris(bytes, fail = error) {
  if (bytes.length > 64 * 1024 * 1024) fail('MATERIALX_BUDGET', 'MaterialX resource discovery exceeds 64 MiB');
  // Native archives keep their original bytes and source-owned Blob resources.
  if (bytes[0] === 0x50 && bytes[1] === 0x4b) return [];
  const text = new TextDecoder().decode(bytes).replace(/\r\n?/g, '\n');
  const uris = new Set(), stack = [];
  let offset = 0, nodes = 0, roots = 0;
  const invalid = message => fail('MATERIALX_XML', message);
  function decode(value) {
    return value.replace(/&([^;]*);|&/g, (_match, name) => {
      if (Object.hasOwn(predefined, name)) return predefined[name];
      const number = /^#x[\da-f]+$/i.test(name) ? parseInt(name.slice(2), 16)
        : /^#\d+$/.test(name) ? Number(name.slice(1)) : NaN;
      if (!(number === 9 || number === 10 || number === 13 ||
          number >= 0x20 && number <= 0xd7ff || number >= 0xe000 && number <= 0xfffd ||
          number >= 0x10000 && number <= 0x10ffff)) invalid('Unresolved or invalid XML attribute entity');
      return String.fromCodePoint(number);
    });
  }
  while (offset < text.length) {
    if (text[offset] !== '<') {
      const next = text.indexOf('<', offset), end = next < 0 ? text.length : next;
      if (!stack.length && text.slice(offset, end).trim()) invalid('Text outside the document element');
      offset = end; continue;
    }
    if (text.startsWith('<!--', offset) || text.startsWith('<?', offset) || text.startsWith('<![CDATA[', offset)) {
      const prefix = text.startsWith('<![CDATA[', offset) ? 9 : text.startsWith('<!--', offset) ? 4 : 2;
      const suffix = prefix === 9 ? ']]>' : prefix === 4 ? '-->' : '?>';
      const end = text.indexOf(suffix, offset + prefix);
      if (end < 0) invalid('Unterminated XML comment, instruction or CDATA');
      offset = end + suffix.length; continue;
    }
    if (/^<!DOCTYPE(?:\s|>)/.test(text.slice(offset)))
      fail('MATERIALX_XML_UNSUPPORTED', 'DTD-based MaterialX texture closure requires the original networked deployment');
    if (text.startsWith('<!', offset)) invalid('Invalid XML declaration');
    let end = offset + 1, quote = null;
    for (; end < text.length; end++) {
      const char = text[end];
      if (quote) { if (char === quote) quote = null; }
      else if (char === '"' || char === "'") quote = char;
      else if (char === '>') break;
    }
    if (end === text.length) invalid('Unterminated XML element');
    let body = text.slice(offset + 1, end); offset = end + 1;
    if (body.startsWith('/')) {
      if (stack.at(-1)?.name !== body.slice(1).trim()) invalid('Mismatched XML element');
      stack.pop(); continue;
    }
    const empty = body.endsWith('/');
    if (empty) body = body.slice(0, -1);
    const match = opening.exec(body);
    if (!match) invalid('Invalid XML element name');
    const name = match[1], attrs = new Map();
    let cursor = name.length;
    while (cursor < body.length && body.slice(cursor).trim()) {
      attribute.lastIndex = cursor;
      const part = attribute.exec(body);
      if (!part || attrs.has(part[1])) invalid('Invalid or duplicate XML attribute');
      attrs.set(part[1], decode((part[2] ?? part[3]).replace(/[\t\n]/g, ' ')));
      cursor = attribute.lastIndex;
    }
    if (!stack.length && ++roots > 1) invalid('Multiple document elements');
    const prefix = attrs.get('fileprefix') ?? stack.at(-1)?.prefix ?? '';
    // getChildByName('file').getTexture() reads value without checking type.
    // A missing value becomes the literal string "null" in the native loader.
    if (attrs.get('name') === 'file') uris.add(prefix + (attrs.get('value') ?? null));
    stack.push({name, prefix});
    if (++nodes > 1000000 || stack.length > 128) fail('MATERIALX_BUDGET', 'MaterialX XML exceeds the node/depth work bound');
    if (empty) stack.pop();
  }
  if (stack.length || roots !== 1) invalid('Missing or unclosed document element');
  return [...uris];
}
