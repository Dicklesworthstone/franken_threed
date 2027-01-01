/**
 * AST Analyzer for ES Modules.
 * Uses pinned Acorn (8.14.0) to extract imports, exports, dynamic imports,
 * live bindings, classes, prototype writes, asset patterns, and renderer
 * routing facts with precise source spans.
 */

import * as acorn from "acorn";
import * as walk from "acorn-walk";
import { IngestionParseError } from "./types.mjs";
import { verifiedInspectorExtensionImports } from "./inspector_extension_imports.mjs";
import { numericLoopScopeBindings } from "./numeric_loop_islands.mjs";
import { eulerUpdateCandidate, EULER_FALLBACK } from "./euler_update_specialization.mjs";
import { instancedMatrixCandidate, instancedMatrixFallback } from "./instanced_matrix_update_specialization.mjs";

/**
 * @typedef {Object} SourceLocationPoint
 * @property {number} line - 1-based line number
 * @property {number} column - 0-based column number
 * @property {number} offset - 0-based character offset
 */

/**
 * @typedef {Object} SourceSpan
 * @property {SourceLocationPoint} start
 * @property {SourceLocationPoint} end
 */

/**
 * Adjusts an Acorn AST node's source location for inline scripts.
 * @param {any} node
 * @param {Object} [offsets]
 * @param {number} [offsets.lineOffset=0]
 * @param {number} [offsets.columnOffset=0]
 * @param {number} [offsets.charOffset=0]
 * @returns {SourceSpan}
 */
function toSourceSpan(node, offsets = {}) {
  const lineOffset = offsets.lineOffset || 0;
  const colOffset = offsets.columnOffset || 0;
  const charOffset = offsets.charOffset || 0;

  const startLine = node.loc ? node.loc.start.line + lineOffset : 1;
  const startCol = node.loc
    ? node.loc.start.line === 1
      ? node.loc.start.column + colOffset
      : node.loc.start.column
    : 0;
  const startChar = (node.start !== undefined ? node.start : 0) + charOffset;

  const endLine = node.loc ? node.loc.end.line + lineOffset : 1;
  const endCol = node.loc
    ? node.loc.end.line === 1
      ? node.loc.end.column + colOffset
      : node.loc.end.column
    : 0;
  const endChar = (node.end !== undefined ? node.end : 0) + charOffset;

  return {
    start: { line: startLine, column: startCol, offset: startChar },
    end: { line: endLine, column: endCol, offset: endChar },
  };
}

/**
 * Recursively extracts all string candidate branches from a finite string expression.
 * Supports:
 * - String Literal (typeof node.value === 'string')
 * - TemplateLiteral (with 0 or more finite string expressions)
 * - BinaryExpression with operator '+' (both sides finite string expressions)
 * - ConditionalExpression (both branches finite string expressions)
 *
 * Strictly rejects:
 * - Unproved references/calls and TaggedTemplateExpressions
 * - Non-string Literals (numbers, booleans, null, regex)
 * - Binary operators other than '+'
 * - Expressions whose Cartesian expansion exceeds limit
 *
 * @param {any} node - Acorn AST node
 * @param {number} [limit=128] - Maximum number of candidates before aborting to nonliteral
 * @returns {string[] | null}
 */
function extractFiniteStringCandidates(node, limit = 128, resolveReference = null, depth = 0) {
  if (!node || depth > 64) return null;
  const expand = child => extractFiniteStringCandidates(child, limit, resolveReference, depth + 1);

  switch (node.type) {
    case "Literal": {
      if (typeof node.value === "string") {
        return [node.value];
      }
      return null;
    }

    case "Identifier":
    case "MemberExpression":
      return resolveReference?.(node) ?? null;

    case "TemplateLiteral": {
      if (node.expressions.length === 0) {
        if (node.quasis.length > 0) {
          return [node.quasis.map((q) => q.value.cooked ?? q.value.raw).join("")];
        }
        return [""];
      }

      let current = [node.quasis[0].value.cooked ?? node.quasis[0].value.raw];
      for (let i = 0; i < node.expressions.length; i++) {
        const exprCands = expand(node.expressions[i]);
        if (!exprCands || exprCands.length === 0) return null;

        const nextQuasi = node.quasis[i + 1].value.cooked ?? node.quasis[i + 1].value.raw;
        if (current.length * exprCands.length > limit) return null;

        const next = [];
        for (const prefix of current) {
          for (const cand of exprCands) {
            if (prefix.length + cand.length + nextQuasi.length > 65536) return null;
            next.push(prefix + cand + nextQuasi);
          }
        }
        current = Array.from(new Set(next));
        if (current.length > limit) return null;
      }
      return current;
    }

    case "BinaryExpression": {
      if (node.operator !== "+") return null;
      const left = expand(node.left);
      if (!left || left.length === 0) return null;
      const right = expand(node.right);
      if (!right || right.length === 0) return null;

      if (left.length * right.length > limit) return null;

      const combined = [];
      for (const l of left) {
        for (const r of right) {
          if (l.length + r.length > 65536) return null;
          combined.push(l + r);
        }
      }
      const unique = Array.from(new Set(combined));
      if (unique.length > limit) return null;
      return unique;
    }

    case "ConditionalExpression": {
      // Preserve effects in conditional tests by only collecting alternatives and leaving source unchanged
      const consequent = expand(node.consequent);
      if (!consequent || consequent.length === 0) return null;
      const alternate = expand(node.alternate);
      if (!alternate || alternate.length === 0) return null;

      const unique = Array.from(new Set([...consequent, ...alternate]));
      if (unique.length > limit) return null;
      return unique;
    }

    case "ParenthesizedExpression":
      return expand(node.expression);

    case "SequenceExpression":
      return expand(node.expressions.at(-1));

    case "CallExpression":
      // A synchronous literal arrow whose every return value is a proved
      // string stays finite even when its input is opaque. Its arguments and
      // predicates still execute unchanged; parameter-dependent return values
      // remain unproved through the ordinary lexical-shadow check.
      if (!node.optional && node.callee.type === "ArrowFunctionExpression" && !node.callee.async &&
          node.callee.expression && node.callee.params.length <= 1 &&
          node.callee.params.every(param => param.type === "Identifier")) return expand(node.callee.body);
      return null;

    default:
      return null;
  }
}

/**
 * Classifies the argument of an ImportExpression (dynamic import).
 * Exported for Ruby bundler reuse on executable finite conditional imports.
 * @param {any} sourceNode
 * @returns {{ classification: 'literal' | 'finite_set' | 'nonliteral', specifier: string | null, specifiers?: string[], finite_set?: string[], finiteSet?: string[], candidates?: string[] }}
 */
export function classifyDynamicImportArgument(sourceNode, resolveReference = null) {
  if (!sourceNode) {
    return { classification: "nonliteral", specifier: null };
  }

  // Fastpaths: actual literal string or 0-expression template
  if (sourceNode.type === "Literal" && typeof sourceNode.value === "string") {
    return { classification: "literal", specifier: sourceNode.value };
  }

  if (
    sourceNode.type === "TemplateLiteral" &&
    sourceNode.expressions.length === 0 &&
    sourceNode.quasis.length > 0
  ) {
    const specifier = sourceNode.quasis.map((q) => q.value.cooked ?? q.value.raw).join("");
    return { classification: "literal", specifier };
  }

  // Complex finite expressions (binary '+', template interpolation, conditionals)
  const candidates = extractFiniteStringCandidates(sourceNode, 128, resolveReference);
  if (candidates && candidates.length > 0) {
    return {
      classification: "finite_set",
      specifier: null,
      specifiers: candidates,
      candidates,
      finite_set: candidates,
      finiteSet: candidates,
    };
  }

  return { classification: "nonliteral", specifier: null };
}

/** Resolve immutable lexical strings and private own-data lookup tables without
 * evaluating initializers or rewriting reads. All other declarations still
 * shadow outer constants. Runtime selection, TDZ failures and initializer
 * effects stay in the source; this proves possible URLs, not a constant value.
 */
export function createDynamicImportClassifier(ast, resolveImportedString = null) {
  // Sloppy scripts can introduce bindings with direct eval/with. Their existing
  // literal-only path remains conservative; ES modules are always strict.
  if (ast.sourceType === "script") return node => classifyDynamicImportArgument(node);
  // Literal branches need no lexical scopes. Index this module on the first
  // identifier/member lookup, then reuse that resolver for subsequent queries.
  let resolveReference;
  const resolve = node => {
    resolveReference ??= createStringReferenceResolver(ast, resolveImportedString);
    return resolveReference(node);
  };
  return node => classifyDynamicImportArgument(node, resolve);
}

function createStringReferenceResolver(ast, resolveImportedString) {
  const scopes = new WeakMap(), enclosing = new WeakMap(), values = new WeakMap(), selections = new WeakMap();
  const parents = new WeakMap(), destructured = new WeakMap(), imported = new WeakMap(), nodes = [];
  const functions = new Set(["FunctionDeclaration", "FunctionExpression", "ArrowFunctionExpression"]);
  const lexical = new Set(["Program", "BlockStatement", "StaticBlock", "CatchClause",
    "ForStatement", "ForInStatement", "ForOfStatement", "SwitchStatement", ...functions]);
  const classes = new Set(["ClassDeclaration", "ClassExpression"]);
  const put = (scope, names, initializer = null) => {
    if (!scopes.has(scope)) scopes.set(scope, new Map());
    const bindings = scopes.get(scope);
    for (const name of names) bindings.set(name, bindings.has(name) ? null : initializer);
  };
  walk.fullAncestor(ast, (node, _state, ancestors) => {
    const chain = ancestors.slice(0, -1);
    nodes.push(node);
    parents.set(node, chain.at(-1));
    const containing = predicate => chain.findLast(predicate);
    if (node.type === "Identifier") {
      enclosing.set(node, chain.filter((parent, index) =>
        (lexical.has(parent.type) || classes.has(parent.type)) &&
        // A switch's case bindings are not in scope in its discriminant.
        !(parent.type === "SwitchStatement" && ancestors[index + 1] === parent.discriminant)));
    } else if (node.type === "VariableDeclaration") {
      let scope;
      if (node.kind === "var") {
        scope = containing(parent => functions.has(parent.type) ||
          parent.type === "Program" || parent.type === "StaticBlock");
        // Body vars do not shadow a function's default parameter expressions.
        if (functions.has(scope.type)) scope = scope.body;
      } else scope = containing(parent => lexical.has(parent.type));
      for (const declaration of node.declarations) {
        const pattern = declaration.id;
        if (node.kind === "const" && declaration.init && pattern.type === "ObjectPattern" &&
            pattern.properties.length <= 128 && pattern.properties.every(property =>
              property.type === "Property" && property.kind === "init" && !property.method && !property.computed &&
              property.value.type === "Identifier" && (property.key.type === "Identifier" ||
                property.key.type === "Literal" && ["string", "number"].includes(typeof property.key.value)))) {
          // Analysis-only reads retain the actual receiver's lexical scope and
          // give each binding its own cache entry. Never rewrite the pattern:
          // initializer effects and TDZ failures still belong to the source.
          const members = pattern.properties.map(property => ({type: "MemberExpression",
            object: declaration.init, property: property.key, computed: property.key.type === "Literal", optional: false}));
          destructured.set(declaration, members);
          pattern.properties.forEach((property, index) => put(scope, [property.value.name], members[index]));
        } else put(scope, collectPatternIdentifiers(pattern),
          node.kind === "const" && pattern.type === "Identifier" ? declaration.init : null);
      }
    } else if (node.type === "ImportDeclaration") {
      for (const specifier of node.specifiers) {
        const name = specifier.type === "ImportDefaultSpecifier" ? "default" :
          specifier.type === "ImportSpecifier" ? specifier.imported.name ?? specifier.imported.value : null;
        const admitted = resolveImportedString &&
          (name !== null || specifier.type === "ImportNamespaceSpecifier") && !node.attributes?.length;
        put(ast, [specifier.local.name], admitted ? specifier : null);
        if (admitted) imported.set(specifier, {source: node.source.value, name});
      }
    } else if (node.type === "ExportNamedDeclaration" && !node.source) {
      // Acorn-walk does not visit export specifier identifiers as expressions.
      // They still expose a local table to arbitrary module consumers.
      for (const specifier of node.specifiers) {
        nodes.push(specifier.local);
        enclosing.set(specifier.local, [ast]);
        parents.set(specifier.local, node);
      }
    } else if (functions.has(node.type)) {
      for (const parameter of node.params) put(node, collectPatternIdentifiers(parameter));
      if (node.id) {
        put(node, [node.id.name]);
        if (node.type === "FunctionDeclaration") put(containing(parent => lexical.has(parent.type)), [node.id.name]);
      }
    } else if (node.type === "CatchClause") {
      put(node, collectPatternIdentifiers(node.param));
    } else if (classes.has(node.type) && node.id) {
      put(node, [node.id.name]);
      if (node.type === "ClassDeclaration") put(containing(parent => lexical.has(parent.type)), [node.id.name]);
    }
  });
  const bindingScopeOf = node => {
    const chain = enclosing.get(node) ?? [];
    for (let index = chain.length - 1; index >= 0; index--) {
      if (scopes.get(chain[index])?.has(node.name)) return chain[index];
    }
    return null;
  };
  const initializerOf = node => {
    const scope = bindingScopeOf(node);
    return scope ? scopes.get(scope).get(node.name) : null;
  };
  const selectRecord = privateStringRecordSelections(nodes, parents, initializerOf, destructured, bindingScopeOf);
  const namespaceOf = node => {
    // An actual ESM namespace cannot acquire replacement exports through an
    // escaped alias. Only its immutable primitive exports are proved below;
    // ordinary imported objects still require the private-record proof.
    const seen = new Set(), members = [];
    for (let hops = 0; node && hops < 64; hops++) {
      const binding = imported.get(node);
      // Named imports can reexport a namespace through one or more barrels.
      // The linked resolver must prove every intermediate member is an actual
      // ESM namespace; this path never admits ordinary exported objects.
      if (binding) return {...binding, hops, members: members.reverse()};
      if (node.type === "MemberExpression" && !node.optional) {
        members.push(node); node = node.object; continue;
      }
      if (node.type !== "Identifier" || seen.has(node)) return null;
      seen.add(node);
      node = initializerOf(node);
    }
    return null;
  };
  const validImportedCandidates = candidates => Array.isArray(candidates) && candidates.length > 0 &&
    candidates.length <= 128 && candidates.every(value => typeof value === "string" && value.length <= 65536);
  let depth = 0;
  const resolveReference = node => {
    if (node.type === "MemberExpression" && !node.optional) {
      const namespace = namespaceOf(node.object);
      if (namespace) {
        if (depth + namespace.hops >= 64) return null;
        if (selections.has(node)) return selections.get(node);
        selections.set(node, null);
        depth++;
        try {
          let paths = [namespace.name === null ? [] : [namespace.name]];
          for (const member of [...namespace.members, node]) {
            const names = !member.computed && member.property.type === "Identifier" ? [member.property.name]
              : extractFiniteStringCandidates(member.property, 128, resolveReference);
            if (!names?.length || paths.length * names.length > 128) return null;
            paths = paths.flatMap(path => names.map(name => [...path, name]));
          }
          const result = new Set();
          for (const [name, ...members] of paths) {
            const candidates = resolveImportedString(namespace.source, name, depth + namespace.hops, members);
            if (!validImportedCandidates(candidates)) return null;
            for (const candidate of candidates) result.add(candidate);
            if (result.size > 128) return null;
          }
          const candidates = [...result];
          selections.set(node, candidates);
          return candidates;
        } finally { depth--; }
      }
    }
    const sources = node.type === "Identifier" ? [initializerOf(node)] : selectRecord(node);
    if (!sources || sources.some(source => !source) || depth >= 64) return null;
    // Reuse the initializer cache for scalar aliases; each selected member has
    // its own result because another key may name a different field.
    const key = node.type === "Identifier" ? sources[0] : node;
    const cache = node.type === "Identifier" ? values : selections;
    if (cache.has(key)) return cache.get(key);
    cache.set(key, null);
    if (imported.has(key)) {
      const {source, name} = imported.get(key);
      if (name === null) return null;
      const candidates = resolveImportedString(source, name, depth);
      if (!validImportedCandidates(candidates)) return null;
      cache.set(key, candidates);
      return candidates;
    }
    depth++;
    const result = new Set();
    for (const source of sources) {
      const candidates = extractFiniteStringCandidates(source, 128, resolveReference);
      if (!candidates) { depth--; return null; }
      for (const candidate of candidates) result.add(candidate);
      if (result.size > 128) { depth--; return null; }
    }
    depth--;
    const candidates = [...result];
    cache.set(key, candidates);
    return candidates;
  };
  return resolveReference;
}

/** A const binding alone does not freeze its object. Admit a lookup only after
 * every alias is proved private and every use reads an existing own data field.
 * Unknown keys may call prototype getters with the table as receiver; calls,
 * writes, table exports, opaque patterns and reflection may expose or mutate it.
 * Keep those cases on the ordinary runtime path. No application code is run.
 */
function privateStringRecordSelections(nodes, parents, initializerOf, destructured, bindingScopeOf) {
  const records = new WeakMap(), aliases = new WeakMap(), aliasDepths = new WeakMap();
  const keys = new WeakMap(), strings = new WeakMap();
  // Direct eval can mutate a private record without a syntactic reference.
  if (nodes.some(node => node.type === "CallExpression" && node.callee.type === "Identifier" &&
      node.callee.name === "eval")) return () => null;
  for (const node of nodes) {
    if (node.type !== "VariableDeclarator" || node.id.type !== "Identifier" && !destructured.has(node) ||
        parents.get(node)?.kind !== "const") continue;
    const source = node.init, fields = new Map();
    if (source?.type === "ObjectExpression" && source.properties.length <= 128) {
      let plain = true;
      for (const property of source.properties) {
        const key = property.key;
        const name = !property.computed && key?.type === "Identifier" ? key.name :
          key?.type === "Literal" && ["string", "number"].includes(typeof key.value) ? String(key.value) : null;
        if (property.type !== "Property" || property.kind !== "init" || property.method ||
            name === null || name === "__proto__") { plain = false; break; }
        fields.set(name, property.value);
      }
      if (plain) records.set(source, {fields, closed: true, isArray: false});
    } else if (source?.type === "ArrayExpression" && source.elements.length <= 128 &&
        source.elements.every(element => element && element.type !== "SpreadElement")) {
      source.elements.forEach((value, index) => fields.set(String(index), value));
      records.set(source, {fields, closed: true, isArray: true});
    }
  }
  const recordOf = (node, depth = 0) => {
    if (records.has(node)) return records.get(node);
    if (node?.type !== "Identifier" || depth >= 64) return null;
    const source = initializerOf(node);
    if (!source) return null;
    if (aliases.has(source))
      return depth + (aliasDepths.get(source) ?? 64) < 64 ? aliases.get(source) : null;
    aliases.set(source, null);
    const record = records.get(source) ?? recordOf(source, depth + 1);
    const hops = records.has(source) ? 0 : 1 + (aliasDepths.get(initializerOf(source)) ?? 64);
    aliases.set(source, record);
    aliasDepths.set(source, hops);
    return depth + hops < 64 ? record : null;
  };
  const stringKeys = (node, depth = 0) => {
    if (!node || depth >= 64) return null;
    if (strings.has(node)) return strings.get(node);
    strings.set(node, null);
    const result = extractFiniteStringCandidates(node, 128, reference => reference.type === "Identifier"
      ? stringKeys(initializerOf(reference), depth + 1) : null);
    strings.set(node, result);
    return result;
  };
  const propertyKeys = (node, depth = 0) => {
    if (!node || depth >= 64) return null;
    if (keys.has(node)) return keys.get(node);
    keys.set(node, null);
    let result;
    if (node.type === "Literal" && ["string", "number"].includes(typeof node.value)) result = [String(node.value)];
    else if (node.type === "Identifier") result = propertyKeys(initializerOf(node), depth + 1);
    else if (node.type === "ConditionalExpression") {
      const left = propertyKeys(node.consequent, depth + 1), right = propertyKeys(node.alternate, depth + 1);
      if (left && right) result = [...new Set([...left, ...right])];
    } else if (node.type === "SequenceExpression") result = propertyKeys(node.expressions.at(-1), depth + 1);
    // Numeric keys are legal, but never pass numeric aliases to the string '+'
    // evaluator: 1 + 1 selects key "2", not the concatenation "11".
    else result = stringKeys(node);
    if (!result || result.length > 128) return null;
    keys.set(node, result);
    return result;
  };
  const selectedKeys = member => !member.computed && member.property.type === "Identifier"
    ? [member.property.name] : propertyKeys(member.property);
  const isWrite = node => {
    for (let parent = parents.get(node); parent; node = parent, parent = parents.get(node)) {
      if (parent.type === "AssignmentExpression" || parent.type === "ForInStatement" || parent.type === "ForOfStatement")
        return parent.left === node;
      if (parent.type === "UpdateExpression" || parent.type === "UnaryExpression" && parent.operator === "delete") return true;
      if (parent.type === "Property" && parents.get(parent)?.type === "ObjectPattern" && parent.value === node ||
          ["ObjectPattern", "ArrayPattern", "RestElement"].includes(parent.type) ||
          parent.type === "AssignmentPattern" && parent.left === node) continue;
      return false;
    }
    return false;
  };
  // Prove standard bounded `for (let i = 0; i < arr.length; i++)` loops over
  // closed array literals so `arr[i]` inside the body expands to its finite elements.
  const loopArrayBounds = new Map();
  for (const node of nodes) {
    if (node.type !== "ForStatement" || node.init?.type !== "VariableDeclaration" || node.init.kind !== "let" ||
        node.init.declarations.length !== 1) continue;
    const decl = node.init.declarations[0];
    if (decl.id?.type !== "Identifier" || decl.init?.type !== "Literal" ||
        typeof decl.init.value !== "number" || !Number.isInteger(decl.init.value) || decl.init.value < 0) continue;
    const idxName = decl.id.name;
    if (node.test?.type !== "BinaryExpression" || node.test.operator !== "<" ||
        node.test.left?.type !== "Identifier" || node.test.left.name !== idxName ||
        bindingScopeOf(node.test.left) !== node ||
        node.test.right?.type !== "MemberExpression" || node.test.right.computed || node.test.right.optional ||
        node.test.right.property?.type !== "Identifier" || node.test.right.property.name !== "length") continue;
    const record = recordOf(node.test.right.object);
    if (!record?.isArray || record.fields.size === 0) continue;
    const upd = node.update;
    const updateId = upd?.type === "UpdateExpression" && upd.operator === "++" && upd.argument?.type === "Identifier" ? upd.argument :
      upd?.type === "AssignmentExpression" && upd.operator === "+=" && upd.left?.type === "Identifier" &&
      upd.right?.type === "Literal" && typeof upd.right.value === "number" && Number.isInteger(upd.right.value) && upd.right.value > 0 ? upd.left : null;
    if (!updateId || updateId.name !== idxName || bindingScopeOf(updateId) !== node) continue;
    loopArrayBounds.set(node, {name: idxName, record, declId: decl.id, updateId, body: node.body});
  }
  if (loopArrayBounds.size) {
    for (const node of nodes) {
      if (node.type !== "Identifier") continue;
      const scope = bindingScopeOf(node);
      const bound = loopArrayBounds.get(scope);
      if (!bound || node.name !== bound.name || node === bound.declId || node === bound.updateId) continue;
      if (isWrite(node)) loopArrayBounds.delete(scope);
    }
  }
  const isInsideNode = (child, ancestor) => {
    for (let cur = child; cur; cur = parents.get(cur)) if (cur === ancestor) return true;
    return false;
  };
  const isBoundedArrayIndex = (member, record) => {
    if (!record?.isArray || !member.computed || member.property?.type !== "Identifier") return false;
    const scope = bindingScopeOf(member.property);
    const bound = loopArrayBounds.get(scope);
    return Boolean(bound && bound.record === record && bound.name === member.property.name && isInsideNode(member, bound.body));
  };
  const isArrayLengthRead = (member, record) => Boolean(record?.isArray && !member.computed &&
    member.property?.type === "Identifier" && member.property.name === "length");
  for (const node of nodes) {
    const record = recordOf(node);
    if (!record) continue;
    const parent = parents.get(node);
    if (parent?.type === "VariableDeclarator" && parent.init === node && destructured.has(parent) &&
        destructured.get(parent).every(member => selectedKeys(member).every(key => record.fields.has(key)))) continue;
    if (parent?.type === "VariableDeclarator" && parents.get(parent)?.kind === "const" &&
        (parent.id === node || parent.init === node && recordOf(parent.id) === record)) {
      if (parents.get(parents.get(parent))?.type !== "ExportNamedDeclaration") continue;
    }
    if (parent?.type === "MemberExpression" && parent.object === node && !parent.optional && !isWrite(parent)) {
      const use = parents.get(parent), selected = selectedKeys(parent);
      const receiver = (use?.type === "CallExpression" || use?.type === "NewExpression") && use.callee === parent ||
        use?.type === "TaggedTemplateExpression" && use.tag === parent;
      if (!receiver && (isArrayLengthRead(parent, record) || isBoundedArrayIndex(parent, record) ||
          selected?.length && selected.every(key => record.fields.has(key)))) continue;
    }
    record.closed = false;
  }
  return member => {
    const record = recordOf(member.object);
    if (!record?.closed || member.optional) return null;
    if (isBoundedArrayIndex(member, record)) return [...record.fields.values()];
    const selected = selectedKeys(member);
    return selected?.length && selected.every(key => record.fields.has(key))
      ? selected.map(key => record.fields.get(key)) : null;
  };
}

/** The native module goal, without evaluating import options. Sequence prefixes
 * remain runtime effects; opaque dictionaries/getters stay unresolved.
 */
export function classifyImportType(node) {
  const tail = (value) => {
    let depth = 0;
    while (value?.type === "SequenceExpression") {
      if (++depth > 64) return null;
      value = value.expressions.at(-1);
    }
    return value;
  };
  const dictionary = (value) => {
    value = tail(value);
    if (value?.type !== "ObjectExpression" || value.properties.some((p) =>
      p.type !== "Property" || p.computed || p.kind !== "init" || p.method ||
      (p.key.name ?? p.key.value) === "__proto__")) return null;
    return value.properties;
  };
  let attributes = node.attributes ?? [];
  if (node.type === "ImportExpression") {
    if (!node.options) return "javascript";
    const options = dictionary(node.options);
    if (!options) return "unknown";
    const maps = options.filter((p) => (p.key.name ?? p.key.value) === "with");
    // Import() reads options.with normally, so an absent own property can
    // still resolve through Object.prototype. Do not assume that is absent.
    if (maps.length !== 1) return "unknown";
    attributes = dictionary(maps[0].value);
    if (!attributes) return "unknown";
  }
  const types = attributes.filter((p) => (p.key.name ?? p.key.value) === "type");
  if (!types.length) return "javascript";
  const type = types.length === 1 ? extractStaticString(tail(types[0].value)) : null;
  return type === "json" || type === "css" ? type : "unknown";
}

/**
 * Recursively collects all identifier names bound by a pattern.
 * Supports Identifiers, AssignmentPatterns, RestElements, ObjectPatterns, and ArrayPatterns.
 * @param {any} pattern
 * @param {Set<string>} [out]
 * @returns {Set<string>}
 */
function collectPatternIdentifiers(pattern, out = new Set()) {
  if (!pattern) return out;
  switch (pattern.type) {
    case "Identifier":
      out.add(pattern.name);
      break;
    case "AssignmentPattern":
      collectPatternIdentifiers(pattern.left, out);
      break;
    case "RestElement":
      collectPatternIdentifiers(pattern.argument, out);
      break;
    case "ObjectPattern":
      for (const prop of pattern.properties) {
        if (prop.type === "Property") {
          collectPatternIdentifiers(prop.value, out);
        } else if (prop.type === "RestElement") {
          collectPatternIdentifiers(prop.argument, out);
        }
      }
      break;
    case "ArrayPattern":
      for (const elem of pattern.elements) {
        if (elem) collectPatternIdentifiers(elem, out);
      }
      break;
  }
  return out;
}

const defaultVarBindingCache = new WeakMap();

/**
 * Checks whether any `var` declaration within a function or module body binds the target name,
 * without descending across nested function or class boundaries.
 * @param {any} bodyNode
 * @param {string} name
 * @param {WeakMap<any, Map<string, boolean>>} [cache]
 * @returns {boolean}
 */
function hasVarBindingInFunctionScope(bodyNode, name, cache = defaultVarBindingCache) {
  if (!bodyNode) return false;
  let map = cache.get(bodyNode);
  if (!map) {
    map = new Map();
    cache.set(bodyNode, map);
  }
  if (map.has(name)) return map.get(name);

  let found = false;
  walk.recursive(bodyNode, null, {
    VariableDeclaration(decl, state, c) {
      if (decl.kind === "var") {
        for (const d of decl.declarations) {
          if (collectPatternIdentifiers(d.id).has(name)) {
            found = true;
          }
        }
      }
      for (const d of decl.declarations) {
        if (d.init) c(d.init, state);
      }
    },
    FunctionDeclaration() {},
    FunctionExpression() {},
    ArrowFunctionExpression() {},
    ClassDeclaration() {},
    ClassExpression() {},
  });

  map.set(name, found);
  return found;
}

/**
 * Conservatively verifies whether an identifier (e.g. 'URL') is shadowed by any
 * local declaration, import, parameter, loop header, catch clause, or hoisted `var`
 * in any scope enclosing the node corresponding to `ancestors`.
 * @param {string} name
 * @param {any[]} ancestors
 * @param {WeakMap<any, Map<string, boolean>>} [varCache]
 * @returns {boolean}
 */
export function isIdentifierShadowedAtAncestors(name, ancestors, varCache = defaultVarBindingCache) {
  for (let i = ancestors.length - 2; i >= 0; i--) {
    const ancestor = ancestors[i];
    const child = ancestors[i + 1];
    if (!ancestor) continue;

    // 1. Function boundaries: parameters, function expression / declaration name, hoisted vars
    if (
      ancestor.type === "FunctionDeclaration" ||
      ancestor.type === "FunctionExpression" ||
      ancestor.type === "ArrowFunctionExpression"
    ) {
      if (ancestor.id && ancestor.id.name === name) return true;
      if (ancestor.params) {
        for (const param of ancestor.params) {
          if (collectPatternIdentifiers(param).has(name)) return true;
        }
      }
      // Body var declarations only scope the function body, not default parameter initializers
      if (child === ancestor.body && hasVarBindingInFunctionScope(ancestor.body, name, varCache))
        return true;
    }

    // 2. Class declaration / expression self-name in class body
    if (ancestor.type === "ClassDeclaration" || ancestor.type === "ClassExpression") {
      if (ancestor.id && ancestor.id.name === name) return true;
    }

    // 3. BlockStatement / StaticBlock / Program body statements
    if (
      ancestor.type === "BlockStatement" ||
      ancestor.type === "StaticBlock" ||
      ancestor.type === "Program"
    ) {
      const body = ancestor.body || [];
      for (const stmt of body) {
        if (stmt.type === "VariableDeclaration") {
          for (const d of stmt.declarations) {
            if (collectPatternIdentifiers(d.id).has(name)) return true;
          }
        } else if (stmt.type === "FunctionDeclaration") {
          if (stmt.id && stmt.id.name === name) return true;
        } else if (stmt.type === "ClassDeclaration") {
          if (stmt.id && stmt.id.name === name) return true;
        } else if (stmt.type === "ImportDeclaration") {
          for (const spec of stmt.specifiers) {
            if (spec.local && spec.local.name === name) return true;
          }
        } else if (stmt.type === "ExportNamedDeclaration" && stmt.declaration) {
          const decl = stmt.declaration;
          if (decl.type === "VariableDeclaration") {
            for (const d of decl.declarations) {
              if (collectPatternIdentifiers(d.id).has(name)) return true;
            }
          } else if (decl.id && decl.id.name === name) {
            return true;
          }
        } else if (stmt.type === "ExportDefaultDeclaration" && stmt.declaration) {
          const decl = stmt.declaration;
          if (decl.id && decl.id.name === name) {
            return true;
          }
        }
      }
      if (ancestor.type === "Program") {
        if (hasVarBindingInFunctionScope(ancestor, name, varCache)) return true;
      }
    }

    // 4. Switch statement: cases share a single block scope
    if (ancestor.type === "SwitchStatement" && ancestor.cases) {
      for (const sc of ancestor.cases) {
        if (!sc.consequent) continue;
        for (const stmt of sc.consequent) {
          if (
            stmt.type === "VariableDeclaration" &&
            (stmt.kind === "let" || stmt.kind === "const")
          ) {
            for (const d of stmt.declarations) {
              if (collectPatternIdentifiers(d.id).has(name)) return true;
            }
          } else if (stmt.type === "FunctionDeclaration" || stmt.type === "ClassDeclaration") {
            if (stmt.id && stmt.id.name === name) return true;
          }
        }
      }
    }

    // 5. For loop variable declarations
    if (ancestor.type === "ForStatement") {
      if (ancestor.init && ancestor.init.type === "VariableDeclaration") {
        for (const d of ancestor.init.declarations) {
          if (collectPatternIdentifiers(d.id).has(name)) return true;
        }
      }
    }
    if (ancestor.type === "ForInStatement" || ancestor.type === "ForOfStatement") {
      if (ancestor.left && ancestor.left.type === "VariableDeclaration") {
        for (const d of ancestor.left.declarations) {
          if (collectPatternIdentifiers(d.id).has(name)) return true;
        }
      }
    }

    // 6. Catch clause parameter
    if (ancestor.type === "CatchClause") {
      if (ancestor.param && collectPatternIdentifiers(ancestor.param).has(name)) return true;
    }
  }
  return false;
}

/**
 * Extracts a static string literal or single-quasi template literal from an AST node.
 * Returns null if the expression is dynamic or not a string.
 * @param {any} node
 * @returns {string | null}
 */
function extractStaticString(node) {
  if (!node) return null;
  if (node.type === "Literal" && typeof node.value === "string") {
    return node.value;
  }
  if (node.type === "TemplateLiteral" && node.expressions.length === 0 && node.quasis.length > 0) {
    return node.quasis.map((q) => q.value.cooked ?? q.value.raw).join("");
  }
  return null;
}

/** Finite property names without evaluating computed keys or their effects. */
function staticPropertyNames(node) {
  if (!node || (node.type !== "MemberExpression" && node.type !== "Property")) return null;
  const key = node.property ?? node.key;
  if (!node.computed && key?.type === "Identifier") return [key.name];
  return extractFiniteStringCandidates(key);
}

/** Read a constructor option from object syntax in source order. Undefined means
 * absent, null means unknown, and an AST node is the captured property value.
 * Spreads copy own properties only; explicit __proto__ can supply inherited ones.
 * Getters, opaque keys/sources and excessive nesting stay runtime decisions.
 */
function sourceOptionValue(node, name, ownOnly = false, depth = 0) {
  if (depth > 32) return null;
  if (!node) return undefined;
  if (node.type === "SequenceExpression")
    return sourceOptionValue(node.expressions.at(-1), name, ownOnly, depth + 1);
  if (node.type === "Literal" && (node.value === null || typeof node.value !== "object"))
    return undefined;
  if (node.type !== "ObjectExpression") return null;
  let own, inherited;
  for (const property of node.properties) {
    if (property.type === "SpreadElement") {
      const value = sourceOptionValue(property.argument, name, true, depth + 1);
      if (value !== undefined) own = value;
      continue;
    }
    const names = staticPropertyNames(property);
    if (!names || names.length !== 1) {
      if (!names || names.includes(name)) own = null;
      continue;
    }
    if (names[0] === name) {
      own = property.kind === "init" && !property.method ? property.value : null;
    } else if (names[0] === "__proto__" && !property.computed &&
        property.kind === "init" && !property.method) {
      inherited = sourceOptionValue(property.value, name, false, depth + 1);
    }
  }
  return own !== undefined ? own : ownOnly ? undefined : inherited;
}

const OPAQUE_GL_METHODS = new Set([
  "getExtension", "getParameter", "createBuffer", "bindBuffer", "createTexture", "bindTexture",
]);

// TypeScript's ES5 class emit creates the constructor and installs its methods
// before publishing it. Recognize only that uninterrupted initialization. No
// method body runs here, and all its contents still receive the ordinary scan.
function freshPrototypeInstallations(nodes) {
  const local = new WeakSet();
  for (const call of nodes) {
    if (call.type !== "CallExpression" || call.arguments.length || call.optional) continue;
    const fn = call.callee;
    if (fn.type !== "FunctionExpression" || fn.id || fn.async || fn.generator || fn.params.length) continue;
    const [ctor, ...rest] = fn.body.body;
    if (ctor?.type !== "FunctionDeclaration" || ctor.async || ctor.generator) continue;
    const publish = rest.pop();
    if (publish?.type !== "ReturnStatement" || publish.argument?.type !== "Identifier" ||
        publish.argument.name !== ctor.id.name) continue;
    const prototypes = [];
    for (const statement of rest) {
      const assignment = statement.expression, method = assignment?.left, proto = method?.object;
      if (statement.type !== "ExpressionStatement" || assignment?.type !== "AssignmentExpression" ||
          assignment.operator !== "=" || assignment.right.type !== "FunctionExpression" ||
          method.type !== "MemberExpression" || method.computed || method.property.name === "__proto__" ||
          proto.type !== "MemberExpression" || proto.computed || proto.property.name !== "prototype" ||
          proto.object.type !== "Identifier" || proto.object.name !== ctor.id.name) break;
      prototypes.push(proto);
    }
    if (prototypes.length === rest.length) for (const proto of prototypes) local.add(proto);
  }
  return local;
}

/**
 * A renderer's route must be chosen before an opaque consumer can observe it.
 * Track lexical aliases monotonically: reassignment cannot prove that an earlier
 * consumer lost its reference. Private constant records may retain their own
 * known fields; escaping containers, unclosed returns and unknown calls remain
 * ownership boundaries, not invitations to guess another component's behavior.
 *
 * Imported consumers remain opaque unless the graph verified their source and
 * dependency contract. Even then their returned resource carriers remain in
 * this alias proof. No source code is evaluated.
 */
function analyzeRendererResourceEscapes(ast, offsets, consumerContract, classifyKey) {
  const RENDERER = 1n << 0n, CANVAS = 1n << 1n, WEBGL = 1n << 2n, WEBGPU = 1n << 3n, NAMESPACE = 1n << 4n, DOM = 1n << 5n;
  const ORBIT_CTOR = 1n << 6n, CONTROLS = 1n << 7n, BASE_CTOR = 1n << 8n, ORBIT_NAMESPACE = 1n << 9n, BASE_NAMESPACE = 1n << 10n;
  const COMPOSER_CTOR = 1n << 11n, PASS_CTOR = 1n << 12n, COMPOSER = 1n << 13n, PASS = 1n << 14n;
  // Camera controls share a constructor signature, but each module namespace
  // keeps its own source proof. Reserve distinct roles for different signatures.
  const FIRST_PERSON_CTOR = ORBIT_CTOR, FIRST_PERSON_NAMESPACE = 1n << 16n;
  const GPGPU_CTOR = 1n << 17n, GPGPU = 1n << 18n, GPGPU_NAMESPACE = 1n << 19n;
  const MAP_CTOR = ORBIT_CTOR, MAP_NAMESPACE = 1n << 21n;
  const TRACKBALL_CTOR = ORBIT_CTOR, TRACKBALL_NAMESPACE = 1n << 23n;
  const FLY_CTOR = ORBIT_CTOR, FLY_NAMESPACE = 1n << 25n;
  const INSPECTOR_CTOR = 1n << 26n, INSPECTOR = 1n << 27n, INSPECTOR_NAMESPACE = 1n << 28n;
  const POINTER_LOCK_CTOR = ORBIT_CTOR, POINTER_LOCK_NAMESPACE = 1n << 30n;
  const DRAG_CTOR = 1n << 15n, DRAG_NAMESPACE = 1n << 20n;
  const PIPELINE_CTOR = 1n << 22n, PIPELINE = 1n << 24n, PIPELINE_NAMESPACE = 1n << 29n;
  const PMREM_CTOR = 1n << 31n, PMREM = 1n << 32n, PMREM_NAMESPACE = 1n << 33n;
  const CUBE_CAMERA_CTOR = 1n << 34n, CUBE_CAMERA = 1n << 35n;
  const QUAD_MESH_CTOR = 1n << 36n, QUAD_MESH = 1n << 37n, QUAD_MESH_NAMESPACE = 1n << 38n;
  const KTX2_LOADER_CTOR = 1n << 39n, KTX2_LOADER_NAMESPACE = 1n << 40n;
  const GUI_CTOR = 1n << 41n, GUI_NAMESPACE = 1n << 42n;
  const CSS_RENDERER_CTOR = 1n << 43n, CSS_RENDERER_NAMESPACE = 1n << 44n;
  const INSPECTOR_GROUP = 1n << 45n;
  const closesParameters = call => call?.type === "CallExpression" && !call.optional && !call.arguments.length &&
    call.callee.type === "MemberExpression" && !call.callee.computed && !call.callee.optional && call.callee.property.name === "close";
  // These aliases alone never expose the renderer. A WebGL upload hook
  // can synchronously release the source image before render() returns.
  const IMAGE_CTOR = 1n << 46n, IMAGE_TEXTURE = 1n << 47n;
  const LOADER_CTOR = 1n << 48n, IMAGE_LOADER = 1n << 49n, IMAGE_PROMISE = 1n << 50n;
  const DRAW_CTOR = 1n << 51n, DRAW_OBJECT = 1n << 52n;
  const INDEX_ATTRIBUTE = 1n << 53n;
  // A fresh texture canvas is independent, but a page lookup can return
  // the renderer's canvas even through a different selector or local alias.
  // A lookup alone is neither a renderer escape nor a read of its pixels.
  const DOM_QUERY = 1n << 54n;
  const VIDEO_FRAME_CTOR = 1n << 55n;
  const imageConsumers = new Set(["drawImage", "createPattern", "createImageBitmap", "VideoFrame", "getDataURL"]);
  const globalObjects = new Set(["globalThis", "window", "self"]);
  const canvasMethods = node => staticPropertyNames(node) ??
    (node.type === "MemberExpression" && node.computed ? classifyKey(node.property).candidates : null);
  let readsCanvasImage = false, usesVideoFrameTexture = false;
  let drawsScene = false, drawsPipeline = false;
  const attributeSetters = new Set(["setUsage", "set", "copy", "copyArray", "copyAt", "setX", "setY", "setZ", "setW",
    "setXY", "setXYZ", "setXYZW", "setComponent", "onUpload"]);
  const drawConstructors = new Set(["Mesh", "SkinnedMesh", "InstancedMesh", "BatchedMesh", "Sprite", "Points", "Line", "LineSegments", "LineLoop"]);
  const drawHookAssignment = node => node.type === "AssignmentExpression" && node.left.type === "MemberExpression" &&
    staticPropertyNames(node.left)?.some(name => name === "onBeforeRender" || name === "onAfterRender") &&
    kind(node.left.object) & DRAW_OBJECT;
  const imageConstructors = new Set(["Texture", "CanvasTexture", "CubeTexture", "VideoTexture", "HTMLTexture"]);
  const loaderSettings = new Set(["setPath", "setResourcePath", "setCrossOrigin", "setWithCredentials", "setRequestHeader"]);
  const pipelineConstructors = new Set(["RenderPipeline", "DirectRenderPipeline", "PostProcessing"]);
  const pmremConstructors = new Set(["PMREMGenerator"]);
  const CONTROL_CONSTRUCTORS = ORBIT_CTOR | DRAG_CTOR;
  const CONSTRUCTOR = WEBGL | WEBGPU, ALL_CONSTRUCTORS = CONSTRUCTOR | CONTROL_CONSTRUCTORS | BASE_CTOR | COMPOSER_CTOR | PASS_CTOR | GPGPU_CTOR | INSPECTOR_CTOR | PIPELINE_CTOR | PMREM_CTOR | CUBE_CAMERA_CTOR | QUAD_MESH_CTOR | KTX2_LOADER_CTOR;
  const RESOURCE = RENDERER | CANVAS | ALL_CONSTRUCTORS | NAMESPACE | CONTROLS | COMPOSER | PASS | GPGPU | INSPECTOR | INSPECTOR_GROUP | PIPELINE | PMREM | CUBE_CAMERA | QUAD_MESH;
  const consumerKind = role => role === "orbit" ? ORBIT_CTOR : role === "base" ? BASE_CTOR :
    role === "first-person" ? FIRST_PERSON_CTOR : role === "gpu-computation" ? GPGPU_CTOR :
    role === "map" ? MAP_CTOR : role === "trackball" ? TRACKBALL_CTOR : role === "fly" ? FLY_CTOR :
    role === "pointer-lock" ? POINTER_LOCK_CTOR : role === "drag" ? DRAG_CTOR :
    role === "renderer-inspector" ? INSPECTOR_CTOR : role === "render-pipeline" ? PIPELINE_CTOR :
    role === "pmrem-generator" ? PMREM_CTOR : role === "cube-camera" ? CUBE_CAMERA_CTOR :
    role === "quad-mesh" ? QUAD_MESH_CTOR : role === "ktx2-loader" ? KTX2_LOADER_CTOR : role === "gui" ? GUI_CTOR :
    role === "css-renderer" ? CSS_RENDERER_CTOR :
    role === "webgpu" ? WEBGPU : role === "webgl" ? WEBGL : role === "composer" ? COMPOSER_CTOR : role === "pass" ? PASS_CTOR : 0n;
  const baseNamespaceBits = role => {
    if (!role || role !== "base" && !role.endsWith("-base")) return 0n;
    const parts = new Set(role.split("-"));
    return BASE_NAMESPACE |
      (parts.has("pipeline") ? PIPELINE_NAMESPACE : 0n) |
      (parts.has("pmrem") ? PMREM_NAMESPACE : 0n) |
      (parts.has("quad") ? QUAD_MESH_NAMESPACE : 0n);
  };
  const functions = new Set(["FunctionDeclaration", "FunctionExpression", "ArrowFunctionExpression"]);
  const lexical = new Set(["Program", "BlockStatement", "StaticBlock", "CatchClause",
    "ForStatement", "ForInStatement", "ForOfStatement", "SwitchStatement", ...functions]);
  const classes = new Set(["ClassDeclaration", "ClassExpression"]);
  const scopes = new WeakMap(), enclosing = new WeakMap(), parents = new WeakMap();
  const nodes = [], globals = new Map(), escapes = [], reported = new WeakSet();
  const ctorKind = name => name === "WebGLRenderer" ? WEBGL : name === "WebGPURenderer" ? WEBGPU : 0n;
  const trackedKind = name => name === "VideoFrameTexture" ? IMAGE_CTOR | VIDEO_FRAME_CTOR :
    drawConstructors.has(name) ? DRAW_CTOR : imageConstructors.has(name) ? IMAGE_CTOR :
    name === "TextureLoader" || name === "CubeTextureLoader" ? LOADER_CTOR : ctorKind(name);
  const declare = (scope, names) => {
    if (!scopes.has(scope)) scopes.set(scope, new Map());
    const bindings = scopes.get(scope);
    for (const name of names) if (!bindings.has(name)) bindings.set(name, {kind: 0n, consumerSource: 0n, local: true});
  };
  walk.fullAncestor(ast, (node, _state, ancestors) => {
    nodes.push(node);
    const chain = ancestors.slice(0, -1);
    parents.set(node, chain.at(-1));
    const containing = predicate => chain.findLast(predicate);
    if (node.type === "Identifier") {
      enclosing.set(node, chain.filter((parent, index) =>
        (lexical.has(parent.type) || classes.has(parent.type)) &&
        !(parent.type === "SwitchStatement" && ancestors[index + 1] === parent.discriminant)));
    } else if (node.type === "VariableDeclaration") {
      let scope = containing(parent => node.kind === "var"
        ? functions.has(parent.type) || parent.type === "Program" || parent.type === "StaticBlock"
        : lexical.has(parent.type));
      if (node.kind === "var" && functions.has(scope.type)) scope = scope.body;
      for (const declaration of node.declarations) {
        const names = collectPatternIdentifiers(declaration.id);
        declare(scope, names);
        // Parameter/var aliasing is outside the retained-consumer proof. A
        // monotonic resource bit alone does not establish a closed call target.
        if (node.kind !== "var") for (const name of names) scopes.get(scope).get(name).consumerVariable = true;
      }
    } else if (node.type === "ImportDeclaration") {
      declare(ast, node.specifiers.map(spec => spec.local.name));
      for (const spec of node.specifiers) {
        if (spec.type === "ImportSpecifier") {
          const cell = scopes.get(ast).get(spec.local.name);
          const role = consumerContract?.bindings.get(spec.local.name);
          if (role === "pure-loader") cell.pureLoader = true;
          if (role === "fly" && spec.imported.name === "FlyControls") cell.flyControls = true;
          if ((role === "TransformControls" || role === "ProgressiveLightMap") && spec.imported.name === role)
            cell.sceneAddon = role;
          if (role === "LightProbeGenerator" && spec.imported.name === role) cell.probeGenerator = true;
          if ((role === "LightProbeGrid" || role === "LightProbeGridHelper") && spec.imported.name === role)
            cell.probeClass = role;
          if (role === "tsl-" + spec.imported.name) cell.tsl = spec.imported.name;
          if ((role === "SunLight" || role === "SunLightNode") && spec.imported.name === role) cell.sunImport = role;
          if (role === "DynamicLighting" && spec.imported.name === role) cell.dynamicLighting = true;
          if (role === "ClusteredLighting" && spec.imported.name === role) cell.clusteredLighting = true;
          if (role === "GaussianSplat" && spec.imported.name === role) cell.splatClass = true;
          cell.consumerSource = consumerKind(role);
          cell.kind |= trackedKind(spec.imported.name ?? spec.imported.value) | (role === "gui" || role === "css-renderer" ? 0n : cell.consumerSource);
        } else if (spec.type === "ImportDefaultSpecifier") {
          const role = consumerContract?.bindings.get(spec.local.name);
          if (role === "gui") scopes.get(ast).get(spec.local.name).consumerSource = GUI_CTOR;
        }
        // An import map or intermediate reexport may expose the replaced
        // renderer constructor under any namespace name. Reading an ordinary
        // named member remains local; handing out the whole namespace does not.
        else if (spec.type === "ImportNamespaceSpecifier") {
          const role = consumerContract?.namespaces.get(spec.local.name);
          // The verified, import-free MikkTSpace module supplies tangents and
          // its own Wasm exports. It cannot re-export a renderer constructor.
          if (role === "mikktspace") continue;
          const cell = scopes.get(ast).get(spec.local.name);
          cell.consumerSource = role === "orbit" ? ORBIT_NAMESPACE : role === "first-person" ? FIRST_PERSON_NAMESPACE :
            role === "map" ? MAP_NAMESPACE : role === "trackball" ? TRACKBALL_NAMESPACE : role === "fly" ? FLY_NAMESPACE :
            role === "pointer-lock" ? POINTER_LOCK_NAMESPACE : role === "drag" ? DRAG_NAMESPACE :
            role === "renderer-inspector" ? INSPECTOR_NAMESPACE :
            role === "ktx2-loader" ? KTX2_LOADER_NAMESPACE :
            role === "gui" ? GUI_NAMESPACE :
            role === "css-renderer" ? CSS_RENDERER_NAMESPACE :
            role === "gpu-computation" ? GPGPU_NAMESPACE : baseNamespaceBits(role);
          cell.kind |= NAMESPACE | (role === "gui" || role === "css-renderer" ? 0n : cell.consumerSource);
        }
      }
    } else if (functions.has(node.type)) {
      for (const parameter of node.params) declare(node, collectPatternIdentifiers(parameter));
      if (node.id) {
        declare(node, [node.id.name]);
        if (node.type === "FunctionDeclaration") declare(containing(parent => lexical.has(parent.type)), [node.id.name]);
      }
    } else if (node.type === "CatchClause") {
      declare(node, collectPatternIdentifiers(node.param));
    } else if (classes.has(node.type) && node.id) {
      declare(node, [node.id.name]);
      if (node.type === "ClassDeclaration") declare(containing(parent => lexical.has(parent.type)), [node.id.name]);
    }
  });
  const binding = node => {
    const chain = enclosing.get(node) ?? [ast];
    for (let index = chain.length - 1; index >= 0; index--) {
      const found = scopes.get(chain[index])?.get(node.name);
      if (found) return found;
    }
    if (!globals.has(node.name)) globals.set(node.name, {kind: trackedKind(node.name), consumerSource: 0n, local: false});
    return globals.get(node.name);
  };
  const report = (node, reason) => {
    if (reported.has(node)) return;
    reported.add(node);
    const span = toSourceSpan(node, offsets);
    escapes.push({type: "renderer_resource_escape", reason, source_span: span, sourceSpan: span});
  };
  const trackIndexUploads = nodes.some(node => node.type === "MemberExpression" &&
    staticPropertyNames(node)?.some(name => name === "onUpload" || name === "onUploadCallback"));
  const propertyKind = (object, names) => {
    if (!names) return 0n;
    let result = names.reduce((kind, name) => kind | trackedKind(name), 0n);
    if (trackIndexUploads && names.includes("index")) result |= INDEX_ATTRIBUTE;
    if (object & ORBIT_NAMESPACE && names.includes("OrbitControls")) result |= ORBIT_CTOR;
    if (object & FIRST_PERSON_NAMESPACE && names.includes("FirstPersonControls")) result |= FIRST_PERSON_CTOR;
    if (object & MAP_NAMESPACE && names.includes("MapControls")) result |= MAP_CTOR;
    if (object & TRACKBALL_NAMESPACE && names.includes("TrackballControls")) result |= TRACKBALL_CTOR;
    if (object & FLY_NAMESPACE && names.includes("FlyControls")) result |= FLY_CTOR;
    if (object & POINTER_LOCK_NAMESPACE && names.includes("PointerLockControls")) result |= POINTER_LOCK_CTOR;
    if (object & DRAG_NAMESPACE && names.includes("DragControls")) result |= DRAG_CTOR;
    if (object & GPGPU_NAMESPACE && names.includes("GPUComputationRenderer")) result |= GPGPU_CTOR;
    if (object & INSPECTOR_NAMESPACE && names.includes("RendererInspector")) result |= INSPECTOR_CTOR;
    if (object & PIPELINE_NAMESPACE && names.some(name => pipelineConstructors.has(name))) result |= PIPELINE_CTOR;
    if (object & PMREM_NAMESPACE && names.some(name => pmremConstructors.has(name))) result |= PMREM_CTOR;
    if (consumerContract?.cubeCameras && object & BASE_NAMESPACE && names.includes("CubeCamera")) result |= CUBE_CAMERA_CTOR;
    if (object & QUAD_MESH_NAMESPACE && names.includes("QuadMesh")) result |= QUAD_MESH_CTOR;
    if (object & KTX2_LOADER_NAMESPACE && names.includes("KTX2Loader")) result |= KTX2_LOADER_CTOR;
    if (object & BASE_NAMESPACE && names.some(name =>
      ["Controls", "EventDispatcher", "Renderer", "CanvasTarget", "InspectorBase"].includes(name))) result |= BASE_CTOR;
    if (object & (RENDERER | CONTROLS) && names.some(name => name === "domElement")) result |= CANVAS;
    if (object & (COMPOSER | PIPELINE) && names.includes("renderer")) result |= RENDERER;
    if (consumerContract?.inspectors && object & RENDERER && names.includes("inspector")) result |= INSPECTOR;
    if (object & DOM && names.some(name => ["body", "documentElement", "parentElement", "ownerDocument"].includes(name))) result |= DOM;
    return result;
  };
  // A private plain record is a local alias table, not a published resource.
  // Admit only own data fields and constant aliases whose EVERY use is a
  // declared field read or simple destructuring. No heap/prototype simulation:
  // mutation, reflection, dynamic keys, getters, spreads and escaping aliases
  // keep the original container refusal. Stored values still reach the usual
  // resource sinks after a field is selected.
  const recordReflectionKeys = new Set(["prototype", "__proto__", "defineProperty", "defineProperties",
    "getPrototypeOf", "setPrototypeOf", "__defineGetter__", "__defineSetter__", "Reflect", "eval", "Function"]);
  const safeRecordObjectStatics = new Set(["keys", "values", "entries", "fromEntries", "hasOwn", "is", "freeze", "seal", "assign", "create"]);
  const moduleHasRecordReflection = nodes.some(node =>
    node.type === "MemberExpression" && (staticPropertyNames(node)?.some(name => recordReflectionKeys.has(name)) ||
      !staticPropertyNames(node) && node.object.type === "Identifier" && !binding(node.object).local &&
        ["Object", "globalThis", "window", "self"].includes(node.object.name)) ||
    node.type === "ObjectPattern" && node.properties.some(p => p.type === "Property" && (!staticPropertyNames(p) || staticPropertyNames(p).some(name => recordReflectionKeys.has(name)))) ||
    node.type === "Identifier" && !binding(node).local && (
      ["eval", "Function", "Reflect"].includes(node.name) ||
      node.name === "Object" && !(parents.get(node)?.type === "MemberExpression" && parents.get(node).object === node &&
        staticPropertyNames(parents.get(node))?.every(name => safeRecordObjectStatics.has(name)))
    ));
  const recordObjects = new Map(), recordSources = new Map(), recordBindings = new Map();
  for (const node of nodes) {
    if (node.type !== "VariableDeclarator" || node.id.type !== "Identifier" ||
        parents.get(node)?.kind !== "const") continue;
    recordSources.set(binding(node.id), node.init);
    if (node.init?.type !== "ObjectExpression" || node.init.properties.length > 64 || recordObjects.size >= 64) continue;
    const fields = new Map();
    let plain = true;
    for (const property of node.init.properties) {
      const names = staticPropertyNames(property);
      if (property.type !== "Property" || property.kind !== "init" || property.method || names?.length !== 1 ||
          ["__proto__", "prototype", "constructor"].includes(names[0]) || fields.has(names[0])) { plain = false; break; }
      fields.set(names[0], property.value);
    }
    if (plain) recordObjects.set(node.init, {fields, stores: new Set(), closed: true});
  }
  const resolveRecord = (cell, depth = 0) => {
    if (recordBindings.has(cell)) return recordBindings.get(cell);
    if (depth > 64) return null;
    recordBindings.set(cell, null); // Break alias cycles without evaluating them.
    const source = recordSources.get(cell);
    const record = source?.type === "Identifier" ? resolveRecord(binding(source), depth + 1) : recordObjects.get(source);
    recordBindings.set(cell, record ?? null);
    return record;
  };
  for (const cell of recordSources.keys()) resolveRecord(cell);
  const recordOf = (node, closed = true) => {
    const record = node?.type === "Identifier" ? recordBindings.get(binding(node)) : recordObjects.get(node);
    return record && (!closed || record.closed) ? record : null;
  };
  // Single-writer static property initialization (`const state = {}; state.composer = composer;`)
  // on an unescaped local const record (with no prototype/reflection mutation in the module)
  // keeps each field uniquely tied to its sole RHS expression.
  if (!moduleHasRecordReflection) {
    for (const node of nodes) {
      if (node.type !== "AssignmentExpression" || node.left.type !== "MemberExpression") continue;
      const record = recordOf(node.left.object, false);
      if (!record) continue;
      const names = staticPropertyNames(node.left);
      if (node.operator === "=" && parents.get(node)?.type === "ExpressionStatement" &&
          names?.length === 1 && !["__proto__", "prototype", "constructor"].includes(names[0]) &&
          !record.fields.has(names[0]) && record.fields.size < 64) {
        record.fields.set(names[0], node.right);
        record.stores.add(node);
      } else {
        record.closed = false;
      }
    }
  }
  const recordSelections = (pattern, source, closed = true) => {
    const record = recordOf(source, closed);
    if (!record || pattern?.type !== "ObjectPattern") return null;
    const selected = [];
    for (const property of pattern.properties) {
      const names = staticPropertyNames(property);
      if (property.type !== "Property" || property.value.type !== "Identifier" ||
          names?.length !== 1 || !record.fields.has(names[0])) return null;
      selected.push([property.value, record.fields.get(names[0])]);
    }
    return selected;
  };
  const recordWrite = node => {
    for (let owner = parents.get(node); owner; node = owner, owner = parents.get(node)) {
      if (owner.type === "AssignmentExpression") return owner.left === node;
      if (owner.type === "ForInStatement" || owner.type === "ForOfStatement") return owner.left === node;
      if (owner.type === "UpdateExpression" || owner.type === "UnaryExpression" && owner.operator === "delete") return true;
      if (owner.type === "Property" && parents.get(owner)?.type === "ObjectPattern" && owner.value === node ||
          owner.type === "ObjectPattern" || owner.type === "ArrayPattern" || owner.type === "RestElement" ||
          owner.type === "AssignmentPattern" && owner.left === node) continue;
      return false;
    }
    return false;
  };
  for (const node of nodes) {
    if (node.type === "ExportNamedDeclaration") {
      for (const specifier of node.specifiers) {
        const record = recordOf(specifier.local, false);
        if (record) record.closed = false;
      }
      for (const declaration of node.declaration?.declarations ?? []) {
        const record = recordOf(declaration.id, false);
        if (record) record.closed = false;
      }
    }
    if (node.type !== "Identifier") continue;
    const record = recordOf(node, false);
    if (!record) continue;
    const parent = parents.get(node);
    if (parent?.type === "VariableDeclarator" && parents.get(parent)?.kind === "const") {
      if (parent.id === node || parent.init === node &&
          (recordOf(parent.id, false) === record || recordSelections(parent.id, node, false))) continue;
    }
    if (parent?.type === "MemberExpression" && parent.object === node) {
      const names = staticPropertyNames(parent), owner = parents.get(parent);
      // A method/tag call publishes the record as `this`, even when the
      // function came from another lexical binding. A constructor call does not.
      const receiver = owner?.type === "CallExpression" && owner.callee === parent ||
        owner?.type === "TaggedTemplateExpression" && owner.tag === parent;
      const closedStore = owner?.type === "AssignmentExpression" && owner.left === parent && record.stores.has(owner);
      if (closedStore || !recordWrite(parent) && !receiver && names?.length === 1 && record.fields.has(names[0])) continue;
    }
    record.closed = false;
  }
  const isClosedRecordStore = assign => assign?.type === "AssignmentExpression" &&
    assign.left.type === "MemberExpression" && Boolean(recordOf(assign.left.object)?.stores.has(assign));
  const recordField = node => {
    if (node?.type !== "MemberExpression") return null;
    const record = recordOf(node.object), names = staticPropertyNames(node);
    return record && names?.length === 1 ? record.fields.get(names[0]) ?? null : null;
  };
  let values = new WeakMap();
  const pendingValues = new WeakSet();
  const kind = (node, depth = 0) => {
    if (!node) return 0n;
    if (depth > 64) { report(node, "alias-expression-limit"); return RESOURCE; }
    if (values.has(node)) return values.get(node);
    if (pendingValues.has(node)) { report(node, "alias-expression-cycle"); return RESOURCE; }
    pendingValues.add(node);
    const child = value => kind(value, depth + 1);
    let value = 0n;
    switch (node.type) {
      case "Identifier": {
        const cell = binding(node);
        value = cell.kind | (!cell.local && node.name === "document" ? DOM : 0n);
        break;
      }
      case "NewExpression": {
        const constructor = child(node.callee);
        value = (constructor & CONSTRUCTOR ? RENDERER : 0n) | (constructor & CONTROL_CONSTRUCTORS ? CONTROLS : 0n) |
          (constructor & IMAGE_CTOR ? IMAGE_TEXTURE : 0n) |
          (constructor & DRAW_CTOR ? DRAW_OBJECT : 0n) |
          (constructor & LOADER_CTOR ? IMAGE_LOADER : 0n) |
          (constructor & COMPOSER_CTOR ? COMPOSER : 0n) | (constructor & PASS_CTOR ? PASS : 0n) |
          (constructor & GPGPU_CTOR ? GPGPU : 0n) | (constructor & INSPECTOR_CTOR ? INSPECTOR : 0n) |
          (constructor & PIPELINE_CTOR ? PIPELINE : 0n) | (constructor & PMREM_CTOR ? PMREM : 0n) |
          (constructor & CUBE_CAMERA_CTOR ? CUBE_CAMERA : 0n) | (constructor & QUAD_MESH_CTOR ? QUAD_MESH : 0n);
        break;
      }
      case "MemberExpression": {
        const field = recordField(node);
        value = field ? child(field) : propertyKind(child(node.object), staticPropertyNames(node));
        if (node.object.type === "Identifier" && globalObjects.has(node.object.name) &&
            !binding(node.object).local && staticPropertyNames(node)?.includes("document")) value |= DOM;
        break;
      }
      case "ChainExpression": value = child(node.expression); break;
      case "AwaitExpression":
        value = child(node.argument);
        if (value & IMAGE_PROMISE) value = (value & ~IMAGE_PROMISE) | IMAGE_TEXTURE;
        break;
      case "SequenceExpression": value = child(node.expressions.at(-1)); break;
      case "ConditionalExpression": value = child(node.consequent) | child(node.alternate); break;
      case "LogicalExpression": value = child(node.left) | child(node.right); break;
      case "AssignmentExpression": value = child(node.right); break;
      case "CallExpression": {
        const callee = node.callee;
        const helper = localHelper(node);
        if (closedHelpers.has(helper)) value |= helperReturns.get(helper).reduce((bits, result) => bits | child(result), 0n);
        if (callee.type === "MemberExpression") {
          const names = staticPropertyNames(callee);
          if (names?.includes("clone")) value |= child(callee.object) & (IMAGE_TEXTURE | DRAW_OBJECT);
          if (trackIndexUploads && names?.includes("getIndex")) value |= INDEX_ATTRIBUTE;
          if (trackIndexUploads && names?.some(name => attributeSetters.has(name))) value |= child(callee.object) & INDEX_ATTRIBUTE;
        }
        if (callee.type === "MemberExpression" && child(callee.object) & IMAGE_LOADER) {
          const names = staticPropertyNames(callee);
          if (names?.includes("load")) value |= IMAGE_TEXTURE;
          if (names?.includes("loadAsync")) value |= IMAGE_PROMISE;
          if (names?.some(name => loaderSettings.has(name))) value |= IMAGE_LOADER;
        }
        if (callee.type === "MemberExpression" && child(callee.object) & DOM) {
          const names = canvasMethods(callee);
          if (names?.every(name => ["createElement", "createElementNS", "getElementById", "querySelector"].includes(name))) value = DOM;
          if (names?.some(name => name === "getElementById" || name === "querySelector")) value |= DOM_QUERY;
        }
        // init() resolves to its renderer. The promise itself can publish that
        // renderer to an opaque then/catch/finally callback, so retain the same
        // ownership bit before and after await as well as through local aliases.
        if (callee.type === "MemberExpression" && child(callee.object) & RENDERER &&
            staticPropertyNames(callee)?.every(name => ["setMRT", "init"].includes(name))) value = RENDERER;
        // FirstPersonControls.lookAt returns its receiver. Chained calls,
        // local aliases and factories retain the same canvas ownership.
        if (callee.type === "MemberExpression" && child(callee.object) & CONTROLS &&
            staticPropertyNames(callee)?.every(name => name === "lookAt")) value = CONTROLS;
        if (callee.type === "MemberExpression" && child(callee.object) & GPGPU &&
            staticPropertyNames(callee)?.every(name => name === "setDataType")) value = GPGPU;
        if (callee.type === "MemberExpression" && child(callee.object) & INSPECTOR) {
          const names = staticPropertyNames(callee);
          if (names?.every(name => name === "getRenderer")) value = RENDERER;
          else if (names?.every(name => name === "setRenderer")) value = INSPECTOR;
          else if (consumerContract?.inspectorUI && names?.includes("createParameters")) value = INSPECTOR_GROUP;
        }
        // addFolder returns a child group and close returns the receiver.
        // Both retain a path to Inspector settings through local aliases.
        if (callee.type === "MemberExpression" && child(callee.object) & INSPECTOR_GROUP &&
            (staticPropertyNames(callee)?.includes("addFolder") || closesParameters(node))) value = INSPECTOR_GROUP;
        break;
      }
    }
    pendingValues.delete(node);
    values.set(node, value);
    return value;
  };
  let changed = false;
  const mark = (node, value) => {
    if (!node || node.type !== "Identifier") return;
    const cell = binding(node), next = cell.kind | value;
    if (next !== cell.kind) { cell.kind = next; changed = true; }
  };
  const assign = (pattern, value, source) => {
    if (pattern.type === "Identifier") mark(pattern, value);
    else if (pattern.type === "ObjectPattern") {
      const selected = recordSelections(pattern, source);
      if (selected) { for (const [target, field] of selected) mark(target, kind(field)); return; }
      for (const property of pattern.properties) {
        if (property.type === "Property" && property.value.type === "Identifier")
          mark(property.value, propertyKind(value, staticPropertyNames(property)));
      }
    }
  };
  // A direct call to an immutable local function is another part of this
  // ownership graph, not an opaque consumer. Flow its actual resources into
  // the lexical parameter cells; the ordinary sinks below then examine the
  // body, nested calls and closures with the same conservative rules. A return
  // can stay local only when every reference to its function is a proved call.
  const helperTargets = new Map(), helperWrites = new Set(), helperSafety = new WeakMap();
  const patternIdentifiers = pattern => {
    if (!pattern) return [];
    if (pattern.type === "Identifier") return [pattern];
    if (pattern.type === "AssignmentPattern") return patternIdentifiers(pattern.left);
    if (pattern.type === "RestElement") return patternIdentifiers(pattern.argument);
    if (pattern.type === "ArrayPattern") return pattern.elements.flatMap(patternIdentifiers);
    if (pattern.type === "ObjectPattern") return pattern.properties.flatMap(property =>
      patternIdentifiers(property.type === "RestElement" ? property.argument : property.value));
    return [];
  };
  const registerHelper = (cell, fn) => {
    if (!cell) return;
    if (helperTargets.has(cell) && helperTargets.get(cell) !== fn) helperTargets.set(cell, null);
    else helperTargets.set(cell, fn);
  };
  for (const node of nodes) {
    if (functions.has(node.type) && node.id) {
      registerHelper(scopes.get(node)?.get(node.id.name), node);
      if (node.type === "FunctionDeclaration") {
        let scope = parents.get(node);
        while (scope && !lexical.has(scope.type)) scope = parents.get(scope);
        registerHelper(scopes.get(scope)?.get(node.id.name), node);
      }
    } else if (node.type === "VariableDeclarator") {
      for (const identifier of patternIdentifiers(node.id)) {
        registerHelper(binding(identifier), parents.get(node)?.kind !== "var" && node.id.type === "Identifier" &&
          functions.has(node.init?.type) ? node.init : null);
      }
    }
    const target = node.type === "AssignmentExpression" ? node.left : node.type === "UpdateExpression" ? node.argument :
      ["ForInStatement", "ForOfStatement"].includes(node.type) && node.left.type !== "VariableDeclaration" ? node.left : null;
    for (const identifier of patternIdentifiers(target)) helperWrites.add(binding(identifier));
  }
  // Function declarations have registered outer and recursive-name cells.
  // A write through either spelling invalidates every call to that function.
  const reassignedHelpers = new Set();
  for (const [cell, fn] of helperTargets)
    if (fn && helperWrites.has(cell)) reassignedHelpers.add(fn);
  // Async setup helpers may consume owned resources, but their Promise result
  // must never assimilate an object. Keep this syntax-only: identifiers (even
  // `undefined`) can be shadowed, and regular-expression literals are objects.
  const primitiveAsyncResult = node => !node ||
    node.type === "Literal" && (node.value === null || ["string", "number", "boolean", "bigint"].includes(typeof node.value)) ||
    node.type === "UnaryExpression" && node.operator === "void";
  const literalDefault = node =>
    node?.type === "Literal" && (node.value === null || ["string", "number", "boolean", "bigint"].includes(typeof node.value)) ||
    node?.type === "UnaryExpression" && (node.operator === "-" || node.operator === "+") &&
      node.argument?.type === "Literal" && typeof node.argument.value === "number";
  const helperParamId = parameter => parameter?.type === "Identifier" ? parameter
    : parameter?.type === "AssignmentPattern" && parameter.left?.type === "Identifier" && literalDefault(parameter.right)
      ? parameter.left : null;
  const localHelper = call => {
    if (call.type !== "CallExpression" || call.arguments.some(value => value.type === "SpreadElement")) return null;
    const callee = call.callee;
    const fn = functions.has(callee.type) ? callee : callee.type === "Identifier" && !helperWrites.has(binding(callee))
      ? helperTargets.get(binding(callee)) : null;
    if (!fn || reassignedHelpers.has(fn)) return null;
    // A closed async helper with only primitive/void results cannot publish its
    // renderer through Promise fulfillment. Its direct caller may retain,
    // observe or ignore that Promise; every resource use in the helper still
    // reaches the ordinary escape checks. Synthetic callback calls remain
    // opaque because their scheduling/return contract is not proved here.
    if (fn.async && !parents.has(call)) return null;
    if (!helperSafety.has(fn)) {
      const names = new Set(fn.params.map(helperParamId).filter(Boolean).map(value => value.name));
      let safe = !fn.generator && names.size === fn.params.length && !names.has(fn.id?.name) &&
        (!fn.async || fn.body.type === "BlockStatement" || primitiveAsyncResult(fn.body));
      // `arguments` can expose the original call frame without referring to a
      // parameter. A var/function redeclaration of a parameter also needs a
      // shared binding model that this lexical proof deliberately does not use.
      walk.full(fn.body, value => {
        if (fn.async && value.type === "ReturnStatement") {
          let owner = parents.get(value);
          while (owner && !functions.has(owner.type)) owner = parents.get(owner);
          if (owner === fn && !primitiveAsyncResult(value.argument)) safe = false;
        }
        if (value.type === "Identifier" && value.name === "arguments" ||
            value.type === "VariableDeclaration" && value.kind === "var" && value.declarations.some(declaration =>
              [...collectPatternIdentifiers(declaration.id)].some(name => names.has(name))) ||
            value.type === "FunctionDeclaration" && names.has(value.id?.name)) safe = false;
      });
      helperSafety.set(fn, safe);
    }
    return helperSafety.get(fn) ? fn : null;
  };
  const helperReturns = new Map(), helperCalls = new Map(), helperEdges = new Map();
  const functionOf = node => {
    for (let parent = parents.get(node); parent; parent = parents.get(parent))
      if (functions.has(parent.type)) return parent;
    return null;
  };
  for (const node of nodes) {
    if (functions.has(node.type)) helperReturns.set(node, node.body.type === "BlockStatement" ? [] : [node.body]);
  }
  for (const node of nodes) {
    if (node.type === "ReturnStatement") helperReturns.get(functionOf(node))?.push(node.argument);
  }
  // A split view can initialize a local renderer and return it with its camera.
  // Keep the Promise out of localHelper: every reference must immediately
  // await into a private slot, and every slot read must select an own field.
  // Register those selections *before* propagating aliases so the usual
  // renderer, canvas and method checks also apply to views.left.renderer.
  if (consumerContract?.inspectorCompute && !moduleHasRecordReflection && recordObjects.size) {
    let remaining = 64 - recordObjects.size;
    factories: for (const [fn, results] of helperReturns) {
      if (!remaining) break;
      const [result] = results;
      if (!fn.async || fn.generator || fn.type !== "FunctionDeclaration" || parents.get(fn)?.type !== "Program" ||
          reassignedHelpers.has(fn) || results.length !== 1 || result?.type !== "ObjectExpression" ||
          fn.body.body.at(-1)?.argument !== result || result.properties.length > 64) continue;
      const fields = new Map();
      for (const prop of result.properties) {
        if (prop.type !== "Property" || prop.kind !== "init" || prop.method || prop.computed ||
            prop.key.type !== "Identifier" || prop.value.type !== "Identifier" || fields.has(prop.key.name) ||
            ["then", "__proto__", "prototype", "constructor"].includes(prop.key.name)) continue factories;
        fields.set(prop.key.name, prop.value);
      }
      if (!fields.has("renderer")) continue;
      const init = recordSources.get(binding(fields.get("renderer")));
      if (init?.type !== "NewExpression" || functionOf(init) !== fn) continue;
      remaining--;
      const awaited = new Set(), owners = new Set(), reads = [];
      for (const ref of nodes) {
        if (ref.type === "ExportNamedDeclaration" && !ref.source &&
            ref.specifiers.some(spec => helperTargets.get(binding(spec.local)) === fn)) continue factories;
        if (ref.type !== "Identifier" || ref === fn.id || helperTargets.get(binding(ref)) !== fn) continue;
        const call = parents.get(ref), wait = parents.get(call), store = parents.get(wait);
        if (call?.type !== "CallExpression" || call.callee !== ref || call.optional || call.arguments.some(arg => arg.type === "SpreadElement") ||
            wait?.type !== "AwaitExpression" || !isClosedRecordStore(store) || store.right !== wait) continue factories;
        awaited.add(wait);
        owners.add(recordOf(store.left.object));
      }
      if (!awaited.size) continue;
      for (const node of nodes) {
        if (node.type === "VariableDeclarator" && node.id.type === "ObjectPattern" && owners.has(recordOf(node.init)))
          continue factories;
        if (node.type !== "MemberExpression" || !awaited.has(recordField(node))) continue;
        const field = parents.get(node), use = parents.get(field);
        if (isClosedRecordStore(field) && field.left === node) continue;
        if (node.optional || field?.type !== "MemberExpression" || field.object !== node || field.computed ||
            field.optional || !fields.has(field.property.name) || recordWrite(field) ||
            use?.type === "CallExpression" && use.callee === field ||
            use?.type === "TaggedTemplateExpression" && use.tag === field) continue factories;
        reads.push(node);
      }
      const record = {fields, stores: new Set(), closed: true};
      recordObjects.set(result, record);
      for (const read of reads) recordObjects.set(read, record);
    }
  }
  const callbackParameters = new Map();
  const collectHelperCalls = () => {
    helperCalls.clear(); helperEdges.clear();
    for (const node of nodes) {
      const helper = localHelper(node);
      if (helper) {
        if (!helperCalls.has(helper)) helperCalls.set(helper, []);
        helperCalls.get(helper).push(node);
        const owner = functionOf(node);
        if (owner) {
          if (!helperEdges.has(owner)) helperEdges.set(owner, new Set());
          helperEdges.get(owner).add(helper);
        }
      }
    }
  };
  const passedHelper = (node, helper, closed) => {
    const call = parents.get(node), owner = call?.type === "CallExpression" && localHelper(call);
    const index = call?.arguments?.indexOf(node) ?? -1;
    return index >= 0 && closed.has(owner) && owner.params[index] &&
      callbackParameters.get(binding(owner.params[index]))?.target === helper;
  };
  const closeHelpers = () => {
    const closed = new Set(helperCalls.keys()), acyclic = new Map(), active = new Set();
    // Callback edges participate in the same finite return/provenance proof.
    const closes = (helper, depth = 0) => {
      if (depth > 64 || active.has(helper)) return false;
      if (acyclic.has(helper)) return acyclic.get(helper);
      active.add(helper);
      const result = [...(helperEdges.get(helper) ?? [])].every(child => closes(child, depth + 1));
      active.delete(helper); acyclic.set(helper, result); return result;
    };
    for (const helper of closed) if (!closes(helper)) closed.delete(helper);
    let previous;
    do {
      previous = closed.size;
      for (const helper of closed) {
        const parent = parents.get(helper), declaration = parent?.type === "VariableDeclarator" ? parents.get(parent) : helper;
        const owner = parents.get(declaration);
        if (owner?.type === "ExportNamedDeclaration" || owner?.type === "ExportDefaultDeclaration" ||
            !(helper.type === "FunctionDeclaration" || parent?.type === "VariableDeclarator" && parent.id.type === "Identifier" ||
              parent?.type === "CallExpression" && parent.callee === helper || passedHelper(helper, helper, closed)))
          closed.delete(helper);
      }
      for (const node of nodes) {
        // Export specifiers are omitted by Acorn's ordinary reference walk.
        if (node.type === "ExportNamedDeclaration" && !node.source)
          for (const specifier of node.specifiers) closed.delete(helperTargets.get(binding(specifier.local)));
        if (node.type !== "Identifier") continue;
        const cell = binding(node), helper = helperTargets.get(cell);
        if (!closed.has(helper)) continue;
        const parent = parents.get(node);
        const declaration = node === helper.id || callbackParameters.get(cell)?.parameter === node ||
          parent?.type === "VariableDeclarator" && parent.id === node && parent.init === helper;
        if (!declaration && !(parent?.type === "CallExpression" && parent.callee === node && localHelper(parent) === helper) &&
            !passedHelper(node, helper, closed)) closed.delete(helper);
      }
    } while (closed.size !== previous);
    return closed;
  };
  collectHelperCalls();
  let closedHelpers = closeHelpers();
  // A factory argument stays local only when every invocation of its owner
  // supplies one known synchronous function, and the parameter is solely used
  // as a direct call target. No callback aliases, forwarding or heap simulation.
  // Index references by lexical binding once. A packaged library can have
  // thousands of helper parameters sharing the same module-sized syntax tree.
  const parameterUses = new Map();
  for (const owner of closedHelpers) for (const parameter of owner.params) {
    if (parameter.type !== "Identifier") continue;
    const cell = binding(parameter);
    if (!helperWrites.has(cell)) parameterUses.set(cell, []);
  }
  if (parameterUses.size) for (const node of nodes) {
    if (node.type === "Identifier") parameterUses.get(binding(node))?.push(node);
  }
  for (const owner of closedHelpers) for (const parameter of owner.params) {
    if (parameter.type !== "Identifier") continue;
    if (callbackParameters.size >= 64) break;
    const cell = binding(parameter);
    if (!parameterUses.has(cell)) continue;
    const uses = parameterUses.get(cell).filter(node => node !== parameter);
    if (!uses.length || uses.some(node => {
      const call = parents.get(node);
      return call?.type !== "CallExpression" || call.callee !== node || call.arguments.some(value => value.type === "SpreadElement");
    })) continue;
    const index = owner.params.indexOf(parameter), targets = helperCalls.get(owner).map(call => {
      const argument = call.arguments[index];
      return argument && localHelper({type: "CallExpression", callee: argument, arguments: []});
    });
    const target = targets[0];
    if (!target || targets.some(value => value !== target)) continue;
    callbackParameters.set(cell, {owner, target, parameter}); helperTargets.set(cell, target);
  }
  if (callbackParameters.size) for (;;) {
    collectHelperCalls(); closedHelpers = closeHelpers();
    let removed = false;
    for (const [cell, {owner, target}] of callbackParameters) {
      if (closedHelpers.has(owner) && closedHelpers.has(target)) continue;
      callbackParameters.delete(cell); helperTargets.delete(cell); removed = true;
    }
    if (!removed) break;
  }
  // WebGL binds the index after setting uniforms and checking drawRange.
  // A projection-time vertex callback would mutate the current draw too
  // early. Follow the selected attribute back through setIndex and aliases.
  let indexUpload;
  const markSource = (node, role = CANVAS, depth = 0) => {
    if (!node) return;
    if (depth > 64) { report(node, role & CANVAS ? "canvas-alias-limit" : "index-alias-limit"); return; }
    const visit = value => markSource(value, role, depth + 1);
    const field = recordField(node);
    if (field) visit(field);
    else if (node.type === "Identifier") mark(node, role);
    else if (node.type === "SequenceExpression") visit(node.expressions.at(-1));
    else if (node.type === "ConditionalExpression") { visit(node.consequent); visit(node.alternate); }
    else if (node.type === "LogicalExpression") { visit(node.left); visit(node.right); }
    else if (node.type === "AssignmentExpression") { visit(node.left); visit(node.right); }
    else if (node.type === "ChainExpression") visit(node.expression);
    else if (role & INDEX_ATTRIBUTE && node.type === "CallExpression" && node.callee.type === "MemberExpression") {
      const names = staticPropertyNames(node.callee);
      if (names?.includes("onUpload")) indexUpload ??= node;
      else if (names?.some(name => attributeSetters.has(name))) visit(node.callee.object);
    } else if (node.type === "CallExpression" && closedHelpers.has(localHelper(node)))
      helperReturns.get(localHelper(node)).forEach(visit);
  };
  const propagateUsage = (target, source) => {
    const role = kind(target) & (CANVAS | INDEX_ATTRIBUTE);
    if (role) markSource(source, role);
  };
  const controlsCanvasIndex = constructor => {
    const role = kind(constructor) & CONTROL_CONSTRUCTORS;
    return role === DRAG_CTOR ? 2 : role === ORBIT_CTOR ? 1 : -1;
  };
  // A bounded fixpoint covers aliases assigned before their source declaration,
  // closures and later reassignments without simulating application control flow.
  for (let iteration = 0; iteration < 64; iteration++) {
    changed = false;
    values = new WeakMap();
    for (const node of nodes) {
      if (node.type === "VariableDeclarator") {
        assign(node.id, kind(node.init), node.init);
        propagateUsage(node.id, node.init);
        for (const [target, field] of recordSelections(node.id, node.init) ?? [])
          propagateUsage(target, field);
      } else if (node.type === "AssignmentExpression") {
        assign(node.left, kind(node.right), node.right);
        propagateUsage(node.left, node.right);
        if (node.left.type === "MemberExpression" && kind(node.left.object) & INDEX_ATTRIBUTE &&
            staticPropertyNames(node.left)?.includes("onUploadCallback")) indexUpload ??= node;
        if (drawHookAssignment(node)) {
          const fn = node.right.type === "Identifier" ? helperTargets.get(binding(node.right)) : node.right;
          if (functions.has(fn?.type)) mark(helperParamId(fn.params[0]), RENDERER);
        }
      }
      else if (node.type === "NewExpression" && kind(node.callee) & CONSTRUCTOR) {
        const canvas = sourceOptionValue(node.arguments[0], "canvas");
        markSource(canvas);
        if (node.callee.type === "MemberExpression" && node.callee.object.type === "Identifier")
          mark(node.callee.object, NAMESPACE);
      } else if (node.type === "NewExpression" && kind(node.callee) & CONTROL_CONSTRUCTORS) {
        const index = controlsCanvasIndex(node.callee);
        if (index < 0) { markSource(node.arguments[1]); markSource(node.arguments[2]); }
        else markSource(node.arguments[index]);
      } else if (trackIndexUploads && node.type === "CallExpression" && node.callee.type === "MemberExpression" &&
          staticPropertyNames(node.callee)?.includes("setIndex")) {
        markSource(node.arguments[0], INDEX_ATTRIBUTE);
      } else if (trackIndexUploads && node.type === "CallExpression" && node.callee.type === "MemberExpression" &&
          kind(node.callee.object) & INDEX_ATTRIBUTE && staticPropertyNames(node.callee)?.includes("onUpload")) {
        indexUpload ??= node;
      } else if (node.type === "CallExpression" && node.callee.type === "MemberExpression" &&
          kind(node.callee.object) & CONTROLS && staticPropertyNames(node.callee)?.every(name => name === "connect")) {
        markSource(node.arguments[0]);
      } else if (node.type === "CallExpression" && node.callee.type === "MemberExpression" &&
          kind(node.callee.object) & (IMAGE_LOADER | IMAGE_PROMISE)) {
        // load() publishes the same texture to its return value and onLoad.
        // loadAsync() delivers it to await or the fulfillment handler.
        const receiver = kind(node.callee.object), names = staticPropertyNames(node.callee);
        const callback = receiver & IMAGE_LOADER && names?.includes("load") ? node.arguments[1] :
          receiver & IMAGE_PROMISE && names?.includes("then") ? node.arguments[0] : null;
        const fn = callback?.type === "Identifier" ? helperTargets.get(binding(callback)) : callback;
        if (functions.has(fn?.type)) mark(helperParamId(fn.params[0]), IMAGE_TEXTURE);
      }
      const helper = localHelper(node);
      if (helper) for (let index = 0; index < helper.params.length; index++) {
        const param = helperParamId(helper.params[index]);
        mark(param, kind(node.arguments[index]));
        if (closedHelpers.has(helper)) propagateUsage(param, node.arguments[index]);
      }
    }
    if (!changed) break;
    if (iteration === 63) report(ast, "alias-analysis-limit");
  }
  values = new WeakMap();
  // A known receiver does not establish a pinned operation after the source
  // replaces it. Unknown DOM keys are conservative as well.
  const writtenMembers = new Set();
  let unknownDomWrite = false;
  for (const target of nodes) {
    if (target.type !== "MemberExpression" || !recordWrite(target)) continue;
    const names = staticPropertyNames(target);
    if (names) for (const name of names) writtenMembers.add(name);
    else if (kind(target.object) & DOM) unknownDomWrite = true;
  }
  const origins = new Map();
  for (const node of nodes) {
    if (node.type !== "VariableDeclarator" && node.type !== "AssignmentExpression") continue;
    const target = node.type === "VariableDeclarator" ? node.id : node.left;
    const source = node.type === "VariableDeclarator" ? node.init :
      ["=", "&&=", "||=", "??="].includes(node.operator) ? node.right : node;
    if (!source) continue;
    const selected = target?.type === "Identifier" ? [[target, source]] : recordSelections(target, source) ?? [];
    for (const [target, source] of selected) {
      const cell = binding(target);
      if (!origins.has(cell)) origins.set(cell, []);
      origins.get(cell).push(source);
    }
  }
  for (const helper of closedHelpers) for (const call of helperCalls.get(helper)) {
    for (let index = 0; index < helper.params.length; index++) {
      const param = helperParamId(helper.params[index]);
      const cell = binding(param);
      cell.consumerVariable = true;
      if (!origins.has(cell)) origins.set(cell, []);
      origins.get(cell).push(call.arguments[index] ?? (helper.params[index].type === "AssignmentPattern" ? helper.params[index].right : undefined));
    }
  }
  const hostMethods = new Set(["createElement", "createElementNS", "getElementById", "querySelector"]);
  const closedConsumerValue = (node, expected, visiting = new Set(), depth = 0) => {
    if (!node || depth > 64) return false;
    const visit = (value, role = expected) => closedConsumerValue(value, role, visiting, depth + 1);
    const field = recordField(node);
    if (field) return visit(field);
    if (node.type === "CallExpression" && closedHelpers.has(localHelper(node))) {
      const results = helperReturns.get(localHelper(node));
      return results.length > 0 && results.every(value => visit(value));
    }
    if (node.type === "Identifier") {
      const cell = binding(node);
      if (!origins.has(cell)) return Boolean((cell.consumerSource ?? 0n) & expected);
      if (!cell.consumerVariable || visiting.has(cell)) return false;
      visiting.add(cell);
      const cellOrigins = origins.get(cell);
      const isNullLiteral = v => v?.type === "Literal" && v.value === null;
      const result = expected === PASS
        ? cellOrigins.some(v => !isNullLiteral(v)) && cellOrigins.every(v => isNullLiteral(v) || visit(v))
        : cellOrigins.every(value => visit(value));
      visiting.delete(cell);
      return result;
    }
    if (node.type === "ChainExpression") return visit(node.expression);
    if (node.type === "SequenceExpression") return visit(node.expressions.at(-1));
    if (node.type === "ConditionalExpression" || node.type === "LogicalExpression")
      return visit(node.consequent ?? node.left) && visit(node.alternate ?? node.right);
    if (node.type === "NewExpression") return expected === CONTROLS ? visit(node.callee, CONTROL_CONSTRUCTORS) :
      expected === DRAG_CTOR ? visit(node.callee, DRAG_CTOR) :
      expected === COMPOSER ? visit(node.callee, COMPOSER_CTOR) : expected === PASS ? visit(node.callee, PASS_CTOR) :
      expected === GPGPU ? visit(node.callee, GPGPU_CTOR) : expected === INSPECTOR ? visit(node.callee, INSPECTOR_CTOR) :
      expected === PIPELINE ? visit(node.callee, PIPELINE_CTOR) : expected === PMREM ? visit(node.callee, PMREM_CTOR) :
      expected === CUBE_CAMERA ? visit(node.callee, CUBE_CAMERA_CTOR) : expected === QUAD_MESH ? visit(node.callee, QUAD_MESH_CTOR) :
      expected === WEBGL || expected === WEBGPU ? visit(node.callee, expected) : expected === RENDERER && visit(node.callee, CONSTRUCTOR);
    if (node.type === "MemberExpression") {
      const names = staticPropertyNames(node);
      if (!names) return false;
      if (expected === CONTROL_CONSTRUCTORS) return names.every(name => name === "OrbitControls") && visit(node.object, ORBIT_NAMESPACE) ||
        names.every(name => name === "FirstPersonControls") && visit(node.object, FIRST_PERSON_NAMESPACE) ||
        names.every(name => name === "MapControls") && visit(node.object, MAP_NAMESPACE) ||
        names.every(name => name === "TrackballControls") && visit(node.object, TRACKBALL_NAMESPACE) ||
        names.every(name => name === "FlyControls") && visit(node.object, FLY_NAMESPACE) ||
        names.every(name => name === "PointerLockControls") && visit(node.object, POINTER_LOCK_NAMESPACE) ||
        names.every(name => name === "DragControls") && visit(node.object, DRAG_NAMESPACE);
      if (expected === DRAG_CTOR) return names.every(name => name === "DragControls") && visit(node.object, DRAG_NAMESPACE);
      if (expected === CONSTRUCTOR) return names.every(name => ctorKind(name)) && visit(node.object, BASE_NAMESPACE);
      if (expected === GPGPU_CTOR) return names.every(name => name === "GPUComputationRenderer") && visit(node.object, GPGPU_NAMESPACE);
      if (expected === INSPECTOR_CTOR) return names.every(name => name === "RendererInspector") && visit(node.object, INSPECTOR_NAMESPACE);
      if (expected === PIPELINE_CTOR) return names.every(name => pipelineConstructors.has(name)) && visit(node.object, PIPELINE_NAMESPACE);
      if (expected === PMREM_CTOR) return names.every(name => pmremConstructors.has(name)) && visit(node.object, PMREM_NAMESPACE);
      if (expected === CUBE_CAMERA_CTOR) return Boolean(consumerContract?.cubeCameras) && names.every(name => name === "CubeCamera") && visit(node.object, BASE_NAMESPACE);
      if (expected === QUAD_MESH_CTOR) return names.every(name => name === "QuadMesh") && visit(node.object, QUAD_MESH_NAMESPACE);
      if (expected === KTX2_LOADER_CTOR) return names.every(name => name === "KTX2Loader") && visit(node.object, KTX2_LOADER_NAMESPACE);
      if (expected === GUI_CTOR) return names.every(name => name === "GUI" || name === "default") && visit(node.object, GUI_NAMESPACE);
      if (expected === CSS_RENDERER_CTOR) return names.every(name => name === "CSS2DRenderer" || name === "CSS3DRenderer") && visit(node.object, CSS_RENDERER_NAMESPACE);
      if ((expected === WEBGPU || expected === RENDERER) && names.every(name => name === "renderer") &&
          visit(node.object, PIPELINE)) return true;
      if (expected === INSPECTOR && consumerContract?.inspectors && names.every(name => name === "inspector"))
        return visit(node.object, WEBGPU);
      if (expected === WEBGPU) return names.every(name => name === "WebGPURenderer") && visit(node.object, BASE_NAMESPACE);
      if (expected === WEBGL) return names.every(name => name === "WebGLRenderer") && visit(node.object, BASE_NAMESPACE) ||
        names.every(name => name === "renderer") && visit(node.object, COMPOSER);
    }
    if (expected === CONTROLS && node.type === "CallExpression" && node.callee.type === "MemberExpression" &&
        staticPropertyNames(node.callee)?.every(name => name === "lookAt")) return visit(node.callee.object);
    if (expected === GPGPU && node.type === "CallExpression" && node.callee.type === "MemberExpression" &&
        staticPropertyNames(node.callee)?.every(name => name === "setDataType")) return visit(node.callee.object);
    if (expected === INSPECTOR_GROUP && consumerContract?.inspectorUI && node.type === "CallExpression" &&
        node.callee.type === "MemberExpression" && !node.callee.computed) {
      if (node.callee.property.name === "createParameters") return visit(node.callee.object, INSPECTOR);
      return (node.callee.property.name === "addFolder" || closesParameters(node)) && visit(node.callee.object);
    }
    if (node.type === "CallExpression" && node.callee.type === "MemberExpression" &&
        staticPropertyNames(node.callee)?.every(name => name === (expected === INSPECTOR ? "setRenderer" : "getRenderer")) &&
        (expected === INSPECTOR || expected === RENDERER || expected === WEBGPU)) return visit(node.callee.object, INSPECTOR);
    return false;
  };
  // Verified pinned CSS2DRenderer/CSS3DRenderer create a plain DOM `<div>`
  // (or retain `parameters.element`) without touching WebGL/WebGPU or canvases.
  // Their `.domElement` is a closed DOM value for controls input only when the
  // CSS renderer instance remains confined and its `.domElement` is never written.
  const cssRendererMethods = new Set(["setSize", "render", "getSize"]);
  const cssRendererCells = new WeakMap();
  const visitingCssRenderer = new Set();
  const isClosedCssRendererCtorCall = node => {
    if (node?.type !== "NewExpression" || node.arguments.some(v => v.type === "SpreadElement") ||
        !closedConsumerValue(node.callee, CSS_RENDERER_CTOR) || node.arguments.length > 1) return false;
    if (unknownDomWrite || writtenMembers.has("createElement")) return false;
    if (node.arguments.length === 0) return true;
    const opts = node.arguments[0];
    if (opts.type !== "ObjectExpression") return false;
    return opts.properties.every(prop => {
      if (prop.type !== "Property" || prop.kind !== "init" || prop.method) return false;
      const names = staticPropertyNames(prop);
      if (names?.length !== 1) return false;
      return names[0] === "element" && closedDomValue(prop.value);
    });
  };
  const isClosedCssRendererCell = cell => {
    if (cssRendererCells.has(cell)) return cssRendererCells.get(cell);
    if (visitingCssRenderer.has(cell)) return false;
    visitingCssRenderer.add(cell);
    const cellOrigins = origins.get(cell);
    let ok = Boolean(cell.consumerVariable && cellOrigins?.length &&
      cellOrigins.every(v => isClosedCssRendererValue(v)));
    if (ok) {
      for (const n of nodes) {
        if (n.type === "ExportNamedDeclaration" && !n.source &&
            (n.specifiers.some(spec => binding(spec.local) === cell) ||
              n.declaration?.type === "VariableDeclaration" && n.declaration.declarations.some(d => d.id.type === "Identifier" && binding(d.id) === cell)) ||
            n.type === "ExportDefaultDeclaration" && n.declaration?.type === "Identifier" && binding(n.declaration) === cell) {
          ok = false; break;
        }
        if (n.type !== "Identifier" || binding(n) !== cell) continue;
        const p = parents.get(n);
        if (p?.type === "VariableDeclarator" && p.id === n) continue;
        if (p?.type === "AssignmentExpression" && p.left === n && p.operator === "=" &&
            parents.get(p)?.type === "ExpressionStatement" && isClosedCssRendererValue(p.right)) continue;
        if (p?.type === "MemberExpression" && p.object === n) {
          const names = staticPropertyNames(p);
          if (names?.every(name => name === "domElement") && !recordWrite(p)) continue;
          if (names?.every(name => name === "sortObjects")) continue;
          const callNode = parents.get(p);
          if (!recordWrite(p) && callNode?.type === "CallExpression" && callNode.callee === p &&
              !callNode.arguments.some(v => v.type === "SpreadElement") &&
              names?.every(name => cssRendererMethods.has(name))) continue;
        }
        ok = false; break;
      }
    }
    visitingCssRenderer.delete(cell);
    cssRendererCells.set(cell, ok);
    return ok;
  };
  const isClosedCssRendererValue = (node, depth = 0) => {
    if (!node || depth > 32) return false;
    if (node.type === "ChainExpression") return isClosedCssRendererValue(node.expression, depth + 1);
    if (node.type === "NewExpression") return isClosedCssRendererCtorCall(node);
    if (node.type === "Identifier") return isClosedCssRendererCell(binding(node));
    return false;
  };
  const closedDomValue = (node, visiting = new Set(), depth = 0) => {
    if (!node || depth > 64) return false;
    const visit = value => closedDomValue(value, visiting, depth + 1);
    const field = recordField(node);
    if (field) return visit(field);
    if (node.type === "CallExpression" && closedHelpers.has(localHelper(node))) {
      const results = helperReturns.get(localHelper(node));
      return results.length > 0 && results.every(visit);
    }
    if (node.type === "Identifier") {
      const cell = binding(node);
      if (!cell.local) return node.name === "document";
      if (visiting.has(cell) || !origins.has(cell)) return false;
      visiting.add(cell);
      const result = origins.get(cell).every(visit);
      visiting.delete(cell);
      return result;
    }
    if (node.type === "ChainExpression") return visit(node.expression);
    if (node.type === "SequenceExpression") return visit(node.expressions.at(-1));
    if (node.type === "ConditionalExpression") return visit(node.consequent) && visit(node.alternate);
    if (node.type === "MemberExpression") {
      const names = staticPropertyNames(node);
      if (!names) return false;
      if (names.every(name => name === "domElement")) {
        if (kind(node.object) & RENDERER && (!consumerContract || closedConsumerValue(node.object, RENDERER))) return true;
        if (kind(node.object) & CONTROLS && closedConsumerValue(node.object, CONTROLS)) return true;
        if (isClosedCssRendererValue(node.object)) return true;
      }
      return names.every(name => ["body", "documentElement", "parentElement", "ownerDocument"].includes(name)) && visit(node.object);
    }
    if (node.type === "CallExpression" && node.callee.type === "MemberExpression")
      return !unknownDomWrite && staticPropertyNames(node.callee)?.every(name =>
        hostMethods.has(name) && !writtenMembers.has(name)) && visit(node.callee.object);
    return node.type === "NewExpression" && node.callee.type === "Identifier" &&
      node.callee.name === "OffscreenCanvas" && !binding(node.callee).local;
  };
  const domAttachMethods = new Set(["appendChild", "append", "prepend", "insertBefore", "replaceChild"]);
  const isClosedDomAttachCall = call => call.callee.type === "MemberExpression" &&
    closedDomValue(call.callee.object) && !unknownDomWrite &&
    staticPropertyNames(call.callee)?.every(name => !writtenMembers.has(name) && domAttachMethods.has(name));
  const isClosedDomRectQuery = call => call.callee.type === "MemberExpression" &&
    call.arguments.length === 0 && !unknownDomWrite && closedDomValue(call.callee.object) &&
    staticPropertyNames(call.callee)?.every(name => name === "getBoundingClientRect" && !writtenMembers.has(name));
  const isCanvasChildOperation = (call, argument) => {
    if ((kind(argument) & RESOURCE) !== CANVAS) return false;
    if (isClosedDomAttachCall(call)) return true;
    // removeChild returns the canvas. Only a standalone call discards it
    // when an Inspector app replaces its renderer and canvas.
    const method = call.callee;
    return consumerContract?.inspectorUI && call.arguments.length === 1 && !call.optional &&
      parents.get(call)?.type === "ExpressionStatement" && method.type === "MemberExpression" &&
      !method.computed && !method.optional && method.property.name === "removeChild" &&
      !unknownDomWrite && !writtenMembers.has("removeChild") && closedDomValue(method.object) &&
      argument.type === "MemberExpression" && !argument.computed && argument.property.name === "domElement" &&
      closedConsumerValue(argument.object, WEBGPU);
  };
  // InspectorBase.getRenderer() and private renderer state carry the renderer,
  // canvas or backend even when the immediate field is not itself a handle.
  const nativeState = new Set(["backend", "state", "properties", "context", "extensions", "xr", "inspector", "constructor", "__proto__"]);
  // These retained methods never hand their receiver to an application callback
  // unless event registration or a hook was changed; those exits stay opaque.
  const controlsMethods = new Set(["connect", "disconnect", "dispose", "update", "saveState", "reset",
    "listenToKeyEvents", "stopListenToKeyEvents",
    "getPolarAngle", "getAzimuthalAngle", "getDistance", "pan", "dollyIn", "dollyOut", "rotateLeft", "rotateUp", "lookAt", "handleResize",
    "lock", "unlock", "moveForward", "moveRight", "getDirection"]);
  const controlsSettings = new Set(["enabled", "state", "target", "autoRotate", "autoRotateSpeed", "enableDamping", "dampingFactor",
    "minDistance", "maxDistance", "minZoom", "maxZoom", "minPolarAngle", "maxPolarAngle", "minAzimuthAngle", "maxAzimuthAngle",
    "minTargetRadius", "maxTargetRadius", "enableZoom", "zoomSpeed", "zoomToCursor", "enableRotate", "rotateSpeed",
    "enablePan", "panSpeed", "keyPanSpeed", "keyRotateSpeed", "screenSpacePanning", "cursorStyle",
    "movementSpeed", "lookSpeed", "lookVertical", "autoForward", "heightSpeed", "heightCoef", "heightMin", "heightMax",
    "constrainVertical", "verticalMin", "verticalMax", "mouseDragOn", "rollSpeed", "dragToLook",
    "noRotate", "noZoom", "noPan", "multiTouchRoll", "staticMoving", "dynamicDampingFactor", "keys", "mouseButtons", "touches",
    "pointerSpeed", "objects", "recursive", "transformGroup"]);
  const controlsViews = new Set(["domElement", "target", "cursor", "cursorStyle", "object", "keys", "mouseButtons", "touches", "screen", "isLocked", "raycaster"]);
  // EventDispatcher supplies the controls through both `this` and event.target.
  // Inline callbacks cannot acquire that hidden canvas owner through their
  // receiver, arguments, or event target. DragControls' own object/type fields
  // may be read without exposing the event itself. Explicit captures still go
  // through the ordinary resource proof; original dispatch and callbacks stay intact.
  const controlsListenerCall = call => call?.type === "CallExpression" && call.callee.type === "MemberExpression" &&
    staticPropertyNames(call.callee)?.every(name => ["addEventListener", "removeEventListener"].includes(name)) &&
    call.arguments.length === 2 && call.arguments[0].type === "Literal" && typeof call.arguments[0].value === "string";
  const listenerTarget = (node, depth = 0) => {
    if (node?.type !== "Identifier" || depth > 64 || helperWrites.has(binding(node))) return null;
    const helper = localHelper({type: "CallExpression", callee: node, arguments: []});
    if (helper) return helper;
    const cell = binding(node), values = origins.get(cell);
    return cell.consumerVariable && values?.length === 1 ? listenerTarget(values[0], depth + 1) : null;
  };
  const listenerReferences = new Map();
  const closedListenerReferences = callback => {
    if (listenerReferences.has(callback)) return listenerReferences.get(callback);
    const requiredControls = callback.params.length ? DRAG_CTOR : CONTROLS;
    let closed = !["ExportNamedDeclaration", "ExportDefaultDeclaration"].includes(parents.get(callback)?.type);
    // A named listener cannot expose its call frame through .arguments/.caller
    // or an escaped alias. Keep every reference inside ordinary direct calls,
    // immutable local aliases and the same proved controls event boundary
    // (DragControls for 1-arg event readers; any verified CONTROLS for 0-arg listeners).
    for (const node of nodes) {
      if (node.type === "ExportNamedDeclaration" && !node.source &&
          (node.specifiers.some(specifier => listenerTarget(specifier.local) === callback) ||
            node.declaration?.type === "VariableDeclaration" && node.declaration.declarations.some(value => listenerTarget(value.id) === callback)) ||
          node.type === "ExportDefaultDeclaration" && listenerTarget(node.declaration) === callback) { closed = false; break; }
      if (node.type !== "Identifier" || listenerTarget(node) !== callback) continue;
      const parent = parents.get(node);
      const declaration = node === callback.id || parent?.type === "VariableDeclarator" && parent.id === node;
      const alias = parent?.type === "VariableDeclarator" && parent.init === node && listenerTarget(parent.id) === callback;
      const call = parent?.type === "CallExpression" && parent.callee === node && !parent.arguments.some(value => value.type === "SpreadElement");
      const event = controlsListenerCall(parent) && parent.arguments[1] === node && closedConsumerValue(parent.callee.object, requiredControls);
      // A 0-arg strict-mode listener passed to a local private `new THREE.LoadingManager(render)`
      // whose references are confined to `new Loader(manager)` constructor arguments cannot
      // read `controls`, `.caller`, `.arguments`, or leak the callback via `manager.onLoad`.
      let managerCallback = false;
      if (callback.params.length === 0 && ast.sourceType === "module" &&
          parent?.type === "NewExpression" && !parent.arguments.some(value => value.type === "SpreadElement") &&
          parent.arguments.length >= 1 && parent.arguments.length <= 3 && parent.arguments.includes(node) &&
          parent.callee.type === "MemberExpression" && staticPropertyNames(parent.callee)?.every(name => name === "LoadingManager") &&
          closedConsumerValue(parent.callee.object, BASE_NAMESPACE)) {
        const decl = parents.get(parent);
        const declStmt = parents.get(decl);
        const declExported = ["ExportNamedDeclaration", "ExportDefaultDeclaration"].includes(parents.get(declStmt)?.type);
        if (decl?.type === "VariableDeclarator" && decl.init === parent && decl.id.type === "Identifier" && !declExported) {
          const mCell = binding(decl.id);
          if (mCell?.consumerVariable && origins.get(mCell)?.length === 1 && origins.get(mCell)[0] === parent) {
            let confined = true;
            for (const mNode of nodes) {
              if (mNode.type === "ExportNamedDeclaration" && !mNode.source &&
                  mNode.specifiers.some(spec => binding(spec.local) === mCell) ||
                  mNode.type === "ExportDefaultDeclaration" && mNode.declaration?.type === "Identifier" &&
                  binding(mNode.declaration) === mCell) { confined = false; break; }
              if (mNode.type !== "Identifier" || binding(mNode) !== mCell) continue;
              const mParent = parents.get(mNode);
              if (mParent === decl && decl.id === mNode) continue;
              if (mParent?.type === "NewExpression" && !mParent.arguments.some(v => v.type === "SpreadElement") &&
                  mParent.arguments.length === 1 && mParent.arguments[0] === mNode &&
                  (mParent.callee.type === "MemberExpression" &&
                      staticPropertyNames(mParent.callee)?.every(name => name.endsWith("Loader")) &&
                      closedConsumerValue(mParent.callee.object, BASE_NAMESPACE) ||
                    mParent.callee.type === "Identifier" && binding(mParent.callee)?.pureLoader === true)) continue;
              confined = false; break;
            }
            managerCallback = confined;
          }
        }
      }
      // A 0-arg strict-mode listener passed to a discarded `.then(render)` on a
      // genuine native Promise chain (closed async helper or Promise.resolve())
      // or to a verified lil-gui `.onChange(render)` / `.onFinishChange(render)`
      // cannot receive controls, renderer, or leak via `.caller`/`.arguments`.
      const isNativePromiseChain = (expr, depth = 0) => {
        if (!expr || depth > 16 || expr.type !== "CallExpression" || expr.optional) return false;
        if (closedHelpers.has(localHelper(expr)) && localHelper(expr)?.async === true) return true;
        if (expr.callee.type !== "MemberExpression" || expr.callee.optional) return false;
        const names = staticPropertyNames(expr.callee);
        if (expr.arguments.length === 0 && names?.every(name => name === "resolve") &&
            expr.callee.object.type === "Identifier" && expr.callee.object.name === "Promise" &&
            !binding(expr.callee.object).local) return true;
        if (expr.arguments.length === 1 && names?.every(name => name === "then"))
          return isNativePromiseChain(expr.callee.object, depth + 1);
        return false;
      };
      const isClosedGuiControllerSource = (expr, depth = 0) => {
        if (!expr || depth > 32) return false;
        if (expr.type === "ChainExpression") return isClosedGuiControllerSource(expr.expression, depth + 1);
        if (expr.type === "Identifier") {
          const cell = binding(expr);
          if (!isClosedGuiPlainControllerCell(cell)) return false;
          const roots = guiPlainControllerRoots.get(cell);
          return Boolean(roots) && [...roots].every(r => isClosedGuiUses(r));
        }
        if (expr.type === "CallExpression" && expr.callee.type === "MemberExpression" &&
            !expr.arguments.some(v => v.type === "SpreadElement")) {
          const names = staticPropertyNames(expr.callee);
          if (names?.every(name => name === "add" || name === "addColor")) return isClosedGuiReceiver(expr.callee.object);
          if (names?.every(name => guiControllerMethods.has(name))) return isClosedGuiControllerSource(expr.callee.object, depth + 1);
        }
        return false;
      };
      const closedAsyncThen = callback.params.length === 0 && ast.sourceType === "module" && !replacedPromiseAll &&
        parent?.type === "CallExpression" && !parent.optional && parent.arguments.length === 1 && parent.arguments[0] === node &&
        parents.get(parent)?.type === "ExpressionStatement" &&
        parent.callee.type === "MemberExpression" && !parent.callee.optional &&
        staticPropertyNames(parent.callee)?.every(name => name === "then") &&
        isNativePromiseChain(parent.callee.object);
      const closedGuiOnChange = callback.params.length === 0 && ast.sourceType === "module" &&
        parent?.type === "CallExpression" && !parent.optional && parent.arguments.length === 1 && parent.arguments[0] === node &&
        parent.callee.type === "MemberExpression" && !parent.callee.optional &&
        staticPropertyNames(parent.callee)?.every(name => name === "onChange" || name === "onFinishChange") &&
        (isClosedGuiReceiver(parent.callee.object) && parents.get(parent)?.type === "ExpressionStatement" ||
          isClosedGuiControllerSource(parent.callee.object) && isClosedGuiControllerChain(parent));
      const isConfinedBaseTextureLoader = expr => {
        const isCtor = e => e?.type === "NewExpression" && !e.arguments.some(v => v.type === "SpreadElement") &&
          e.arguments.length === 0 && e.callee.type === "MemberExpression" && !e.callee.optional &&
          staticPropertyNames(e.callee)?.every(name => name === "TextureLoader") &&
          closedConsumerValue(e.callee.object, BASE_NAMESPACE);
        if (isCtor(expr)) return true;
        if (expr?.type !== "Identifier") return false;
        const lCell = binding(expr);
        if (!lCell?.consumerVariable || origins.get(lCell)?.length !== 1 || !isCtor(origins.get(lCell)[0])) return false;
        for (const lNode of nodes) {
          if (lNode.type === "ExportNamedDeclaration" && !lNode.source &&
              (lNode.specifiers.some(spec => binding(spec.local) === lCell) ||
                lNode.declaration?.type === "VariableDeclaration" && lNode.declaration.declarations.some(d => d.id.type === "Identifier" && binding(d.id) === lCell)) ||
              lNode.type === "ExportDefaultDeclaration" && lNode.declaration?.type === "Identifier" && binding(lNode.declaration) === lCell) return false;
          if (lNode.type !== "Identifier" || binding(lNode) !== lCell) continue;
          const lParent = parents.get(lNode);
          if (lParent?.type === "VariableDeclarator" && lParent.id === lNode) continue;
          const lCall = parents.get(lParent);
          const lNames = lParent?.type === "MemberExpression" && lParent.object === lNode && !lParent.optional && !recordWrite(lParent)
            ? staticPropertyNames(lParent) : null;
          if (lCall?.type === "CallExpression" && lCall.callee === lParent &&
              !lCall.arguments.some(v => v.type === "SpreadElement") && lNames &&
              (lNames.every(name => name === "load") ||
                lNames.every(name => ["setPath", "setResourcePath", "setCrossOrigin"].includes(name)) &&
                parents.get(lCall)?.type === "ExpressionStatement")) continue;
          return false;
        }
        return true;
      };
      const closedTextureLoadCallback = callback.params.length === 0 && ast.sourceType === "module" &&
        parent?.type === "CallExpression" && !parent.optional && !parent.arguments.some(v => v.type === "SpreadElement") &&
        parent.arguments.length >= 2 && parent.arguments.length <= 4 && parent.arguments.slice(1).includes(node) &&
        parent.callee.type === "MemberExpression" && !parent.callee.optional &&
        staticPropertyNames(parent.callee)?.every(name => name === "load") &&
        isConfinedBaseTextureLoader(parent.callee.object);
      if (!declaration && !alias && !call && !event && !managerCallback && !closedAsyncThen && !closedGuiOnChange && !closedTextureLoadCallback) { closed = false; break; }
    }
    listenerReferences.set(callback, closed);
    return closed;
  };
  const closedControlsListener = (call, transform = false) => {
    if (!controlsListenerCall(call)) return false;
    const argument = call.arguments[1], named = argument.type === "Identifier";
    const callback = named ? listenerTarget(argument) : localHelper({type: "CallExpression", callee: argument, arguments: []});
    if (!functions.has(callback?.type) || callback.id && !named ||
        callback.params.length > 1 || callback.params.some(parameter => parameter.type !== "Identifier") ||
        callback.async || callback.generator) return false;
    const requiredControls = callback.params.length ? DRAG_CTOR : CONTROLS;
    if (transform ? named || call.arguments[0].value !== "dragging-changed" :
        !closedConsumerValue(call.callee.object, requiredControls)) return false;
    if (named && !closedListenerReferences(callback)) return false;
    const event = callback.params[0] && binding(callback.params[0]);
    const fields = new Set(transform ? ["value"] : ["object", "type"]);
    let closed = true;
    walk.full(callback.body, node => {
      if (node.type === "ThisExpression" || node.type === "Super" ||
          node.type === "Identifier" && node.name === "arguments") closed = false;
      if (node.type !== "Identifier" || !event || binding(node) !== event) return;
      const member = parents.get(node), parent = parents.get(member);
      // Calling event.object() would hand the complete event to a callable as
      // its receiver. Aliases, destructuring, writes and arbitrary keys likewise
      // leave the bounded read-only event contract.
      if (member?.type !== "MemberExpression" || member.object !== node ||
          !staticPropertyNames(member)?.every(name => fields.has(name)) ||
          parent?.type === "CallExpression" && parent.callee === member ||
          parent?.type === "TaggedTemplateExpression" && parent.tag === member || recordWrite(member)) closed = false;
    });
    return closed;
  };
  // Standard DOM input listeners attached to a verified canvas/container can
  // acquire the canvas through `this`, `arguments`, `event.target`,
  // `event.currentTarget`, `event.composedPath()`, `event.touches`, or `event.view`.
  // Admit only closed UI input callbacks that never use `this`/`super`/`arguments`,
  // never escape, and read solely primitive UI event fields or invoke 0-arg
  // preventDefault/stopPropagation/stopImmediatePropagation.
  const safeCanvasEventTypes = new Set([
    "pointermove", "pointerdown", "pointerup", "pointercancel", "pointerenter", "pointerleave", "pointerover", "pointerout",
    "mousemove", "mousedown", "mouseup", "mouseenter", "mouseleave", "mouseover", "mouseout", "click", "dblclick", "contextmenu",
    "wheel", "touchstart", "touchmove", "touchend", "touchcancel", "keydown", "keyup", "keypress",
  ]);
  const safeCanvasEventFields = new Set([
    "type", "timeStamp", "isTrusted", "bubbles", "cancelable", "composed", "defaultPrevented", "eventPhase",
    "clientX", "clientY", "offsetX", "offsetY", "pageX", "pageY", "screenX", "screenY", "movementX", "movementY", "x", "y",
    "button", "buttons", "ctrlKey", "shiftKey", "altKey", "metaKey",
    "pointerId", "pointerType", "isPrimary", "pressure", "tangentialPressure", "width", "height", "tiltX", "tiltY", "twist",
    "deltaX", "deltaY", "deltaZ", "deltaMode",
    "key", "code", "keyCode", "which", "location", "repeat",
  ]);
  const safeCanvasEventMethods = new Set(["preventDefault", "stopPropagation", "stopImmediatePropagation"]);
  const isCanvasEventCallShape = call => call?.type === "CallExpression" && call.callee.type === "MemberExpression" &&
    !unknownDomWrite && !call.arguments.some(v => v.type === "SpreadElement") &&
    staticPropertyNames(call.callee)?.every(name => (name === "addEventListener" || name === "removeEventListener") && !writtenMembers.has(name)) &&
    (call.arguments.length === 2 || call.arguments.length === 3 && call.arguments[2].type === "Literal" && typeof call.arguments[2].value === "boolean") &&
    call.arguments[0].type === "Literal" && typeof call.arguments[0].value === "string" && safeCanvasEventTypes.has(call.arguments[0].value);
  const canvasListenerReferences = new Map();
  const closedCanvasListenerReferences = callback => {
    if (canvasListenerReferences.has(callback)) return canvasListenerReferences.get(callback);
    let closed = !["ExportNamedDeclaration", "ExportDefaultDeclaration"].includes(parents.get(callback)?.type) &&
      !(ast.sourceType !== "module" && callback.type === "FunctionDeclaration" && parents.get(callback)?.type === "Program");
    if (closed) {
      for (const node of nodes) {
        if (node.type === "ExportNamedDeclaration" && !node.source &&
            (node.specifiers.some(specifier => listenerTarget(specifier.local) === callback) ||
              node.declaration?.type === "VariableDeclaration" && node.declaration.declarations.some(value => listenerTarget(value.id) === callback)) ||
            node.type === "ExportDefaultDeclaration" && listenerTarget(node.declaration) === callback) { closed = false; break; }
        if (node.type !== "Identifier" || listenerTarget(node) !== callback) continue;
        const parent = parents.get(node);
        const declaration = node === callback.id || parent?.type === "VariableDeclarator" && parent.id === node;
        const alias = parent?.type === "VariableDeclarator" && parent.init === node && listenerTarget(parent.id) === callback;
        const call = parent?.type === "CallExpression" && parent.callee === node && !parent.arguments.some(value => value.type === "SpreadElement");
        const canvasEvent = isCanvasEventCallShape(parent) && parent.arguments[1] === node &&
          (closedDomValue(parent.callee.object) ||
            parent.callee.object.type === "Identifier" && !binding(parent.callee.object).local &&
            (parent.callee.object.name === "window" || parent.callee.object.name === "document"));
        if (!declaration && !alias && !call && !canvasEvent) { closed = false; break; }
      }
    }
    canvasListenerReferences.set(callback, closed);
    return closed;
  };
  const isClosedCanvasEventListener = call => {
    if (!isCanvasEventCallShape(call) || !closedDomValue(call.callee.object)) return false;
    const argument = call.arguments[1], named = argument.type === "Identifier";
    const callback = named ? listenerTarget(argument) : localHelper({type: "CallExpression", callee: argument, arguments: []});
    if (!functions.has(callback?.type) || callback.id && !named ||
        callback.params.length > 1 || callback.params.some(parameter => parameter.type !== "Identifier") ||
        callback.async || callback.generator) return false;
    if (named && !closedCanvasListenerReferences(callback)) return false;
    const event = callback.params[0] && binding(callback.params[0]);
    let closed = true;
    walk.full(callback.body, node => {
      if (node.type === "ThisExpression" || node.type === "Super" ||
          node.type === "Identifier" && node.name === "arguments") closed = false;
      if (node.type !== "Identifier" || !event || binding(node) !== event) return;
      const member = parents.get(node), parent = parents.get(member);
      if (member?.type !== "MemberExpression" || member.object !== node || recordWrite(member) ||
          parent?.type === "TaggedTemplateExpression" && parent.tag === member) { closed = false; return; }
      const names = staticPropertyNames(member);
      const safeFieldRead = names?.every(name => safeCanvasEventFields.has(name)) &&
        !(parent?.type === "CallExpression" && parent.callee === member);
      const safeMethodCall = names?.every(name => safeCanvasEventMethods.has(name)) &&
        parent?.type === "CallExpression" && parent.callee === member && parent.arguments.length === 0;
      if (!safeFieldRead && !safeMethodCall) closed = false;
    });
    return closed;
  };
  const composerMethods = new Set(["render", "addPass", "insertPass", "removePass", "swapBuffers", "reset", "setSize", "setPixelRatio", "dispose", "isLastEnabledPass",
    "setEyeSeparation"]);
  const composerSettings = new Set(["renderToScreen", "eyeSep", "planeDistance"]);
  const composerViews = new Set(["renderer", "renderToScreen", "renderTarget1", "renderTarget2", "readBuffer", "writeBuffer",
    "eyeSep", "planeDistance", "colorMatrixLeft", "colorMatrixRight"]);
  const passMethods = new Set(["render", "setSize", "dispose", "setGBuffer", "setSceneClipBox", "updateGtaoMaterial", "updatePdMaterial",
    "setPixelSize", "setTransition", "useTexture", "setTexture", "setTextureThreshold"]);
  const passSettings = new Set(["enabled", "needsSwap", "clear", "renderToScreen", "inverse", "scene", "camera", "overrideMaterial",
    "clearColor", "clearAlpha", "clearDepth", "material", "uniforms", "textureID", "map", "opacity",
    "strength", "radius", "threshold", "resolution", "damp", "sampleLevel", "unbiased", "accumulate", "accumulateIndex",
    "materialBokeh", "compFsMaterial", "copyFsMaterial",
    "output", "width", "height", "kernelRadius", "minDistance", "maxDistance", "blendIntensity",
    "normalMaterial", "ssaoMaterial", "gtaoMaterial", "pdMaterial", "blurMaterial", "depthRenderMaterial", "copyMaterial", "blendMaterial",
    "normalRenderTarget", "ssaoRenderTarget", "blurRenderTarget", "gtaoRenderTarget", "pdRenderTarget", "gtaoMap", "depthTexture", "normalTexture",
    "selectedObjects", "visibleEdgeColor", "hiddenEdgeColor", "edgeGlow", "usePatternTexture", "patternTexture",
    "edgeThickness", "edgeStrength", "downSampleRatio", "pulsePeriod", "renderScene", "renderCamera",
    "lut", "intensity", "goWild", "pixelSize", "normalEdgeStrength", "depthEdgeStrength", "pixelatedMaterial", "tCube", "params"]);
  const computationMethods = new Set(["setDataType", "addVariable", "setVariableDependencies", "init", "compute",
    "getCurrentRenderTarget", "getAlternateRenderTarget", "dispose", "addResolutionDefine", "createShaderMaterial",
    "createRenderTarget", "createTexture", "renderTexture", "doRenderTarget"]);
  const computationSettings = new Set(["currentTextureIndex"]);
  const computationViews = new Set(["variables", ...computationSettings]);
  // The retained inspector owns a renderer just like a retained control owns
  // its canvas. Public frame records contain scene/compute observations; its
  // nodeFrame, private state, event hooks and method replacements stay opaque.
  const inspectorMethods = new Set(["setRenderer", "getRenderer", "getParent", "getPrimaryPass", "getFrame", "getFrameById",
    "begin", "finish", "inspect", "resolveTimestamp", "beginRender", "finishRender", "beginCompute", "finishCompute", "dispose"]);
  const inspectorSettings = new Set(["enabled", "overdraw", "maxFrames"]);
  // The Inspector UI can replace init before construction. Keep compute
  // and render calls subject to the ordinary receiver and escape checks.
  const inspectorCanvas = consumerContract?.inspectorUI && new Set([
    "domElement", "inspector", "setSize", "setPixelRatio", "setAnimationLoop", "setClearColor", "render", "init", "dispose",
    "toneMapping", "toneMappingExposure",
  ]);
  if (inspectorCanvas && consumerContract.inspectorCompute)
    for (const name of ["compileAsync", "compileComputeAsync", "compute"]) inspectorCanvas.add(name);
  function inspectorComputeStart(node) {
    // A startup dispatch can join renderer initialization. Keep observed
    // promises out of this proof because their settlement order is visible.
    if (!consumerContract.inspectorCompute || node.computed || node.optional || node.property.name !== "computeAsync" ||
        !closedConsumerValue(node.object, WEBGPU)) return false;
    const call = parents.get(node);
    return call?.type === "CallExpression" && !call.optional && call.callee === node &&
      call.arguments.length === 1 && call.arguments[0].type !== "SpreadElement" && parents.get(call)?.type === "ExpressionStatement";
  }
  function inspectorShadowToggle(write) {
    const stmt = parents.get(write), handler = parents.get(parents.get(stmt));
    // A local setter may apply the initial checkbox and its later changes.
    // Each caller has to supply a checked value, with no parameter mutation.
    if (write.right.type === "Identifier" && stmt?.type === "ExpressionStatement" && closedHelpers.has(handler) &&
        handler.params.length === 1 && handler.params[0].type === "Identifier" &&
        binding(handler.params[0]) === binding(write.right)) {
      const param = binding(write.right);
      return !nodes.some(n => n.type === "Identifier" && binding(n) === param && recordWrite(n)) &&
        helperCalls.get(handler).every(call => call.arguments.length === 1 && inspectorShadowInput(call.arguments[0], call));
    }
    return inspectorShadowInput(write.right, write);
  }
  function inspectorShadowInput(read, expression) {
    // A scene can read the checkbox each frame or use the value passed to
    // onChange before another statement has a chance to replace it.
    if (read.type === "MemberExpression" && !read.computed && !read.optional && read.object.type === "Identifier")
      return inspectorBooleanSetting(read.object, read.property.name, true);
    const stmt = parents.get(expression), block = parents.get(stmt), handler = parents.get(block);
    if (read.type !== "Identifier" || stmt?.type !== "ExpressionStatement" || block?.body?.[0] !== stmt ||
        !functions.has(handler?.type) || handler.params.length !== 1 || !isClosedGuiCallback(handler) ||
        binding(handler.params[0]) !== binding(read)) return false;
    const change = parents.get(handler), editor = checkboxEditor(change?.callee?.object);
    if (change?.type !== "CallExpression" || parents.get(change)?.type !== "ExpressionStatement" ||
        change.arguments.length !== 1 || change.arguments[0] !== handler ||
        change.callee.computed || change.callee.property?.name !== "onChange" ||
        editor?.type !== "CallExpression" || editor.callee.computed || editor.callee.property?.name !== "add" ||
        editor.arguments.length !== 2 || !closedConsumerValue(editor.callee.object, INSPECTOR_GROUP)) return false;
    const [settings, name] = editor.arguments;
    if (settings.type !== "Identifier" || name.type !== "Literal" || typeof name.value !== "string") return false;
    return inspectorBooleanSetting(settings, name.value, false);
  }
  function checkboxEditor(call) {
    return call?.type === "CallExpression" && !call.optional && !call.callee.optional && !call.callee.computed &&
      call.callee.property?.name === "name" && call.arguments.length === 1 &&
      call.arguments[0].type === "Literal" && typeof call.arguments[0].value === "string" ? call.callee.object : call;
  }
  function inspectorBooleanSetting(settings, key, direct) {
    const cell = binding(settings), sources = origins.get(cell);
    if (!cell.consumerVariable || sources?.length !== 1 || sources[0]?.type !== "ObjectExpression") return false;
    const declaration = parents.get(sources[0]);
    if (declaration?.type !== "VariableDeclarator" || declaration.id.type !== "Identifier" ||
        parents.get(parents.get(declaration))?.type === "ExportNamedDeclaration") return false;
    const fields = sources[0].properties;
    if (fields.some(p => p.type !== "Property" || p.computed || p.kind !== "init")) return false;
    const field = fields.findLast(p => (p.key.name ?? p.key.value) === key);
    if (field?.value.type !== "Literal" || typeof field.value.value !== "boolean") return false;
    // Only the pinned checkbox may write this setting. For the callback
    // form the editor at the skipped settings reference was checked above.
    let checkbox = !direct;
    for (const ref of nodes) {
      if (ref.type === "ExportNamedDeclaration" && !ref.source &&
          ref.specifiers.some(spec => binding(spec.local) === cell)) return false;
      if (ref.type !== "Identifier" || ref === declaration.id || ref === settings || binding(ref) !== cell) continue;
      const call = parents.get(ref);
      if (call?.type === "MemberExpression" && call.object === ref && !call.computed && !recordWrite(call)) {
        const use = parents.get(call);
        if (use?.callee === call || use?.tag === call) return false;
        continue;
      }
      if (call?.type !== "CallExpression" || call.arguments[0] !== ref || call.callee.type !== "MemberExpression" ||
          call.callee.computed || !["add", "addColor"].includes(call.callee.property.name) ||
          call.arguments[1]?.type !== "Literal" || typeof call.arguments[1].value !== "string" ||
          !closedConsumerValue(call.callee.object, INSPECTOR_GROUP)) return false;
      if (call.arguments[1].value === key) {
        if (checkbox || call.callee.property.name !== "add" || call.arguments.length !== 2) return false;
        // A checkbox may notify a local listener (e.g. to toggle castShadow).
        // Do not admit editor escapes or chains that can replace its value.
        const named = parents.get(parents.get(call));
        const editor = checkboxEditor(named) === call ? named : call;
        const member = parents.get(editor);
        if (member?.type !== "ExpressionStatement") {
          const change = parents.get(member);
          if (member?.type !== "MemberExpression" || member.object !== editor || member.computed || member.optional ||
              member.property.name !== "onChange" || change?.type !== "CallExpression" || change.callee !== member ||
              change.optional || change.arguments.length !== 1 || !isClosedGuiCallback(change.arguments[0]) ||
              parents.get(change)?.type !== "ExpressionStatement") return false;
        }
        checkbox = true;
      }
    }
    return checkbox;
  }
  // Canvas size queries write through target.set(). Admit a fresh Three
  // vector, including a local declared immediately before the standalone call.
  function inspectorSizeQuery(node) {
    if (!consumerContract.inspectorCompute || node.computed || node.optional || node.property.type !== "Identifier" ||
        !["getSize", "getDrawingBufferSize", "getPixelRatio"].includes(node.property.name) ||
        !closedConsumerValue(node.object, WEBGPU)) return false;
    const call = parents.get(node);
    if (call?.type !== "CallExpression" || call.optional || call.callee !== node) return false;
    if (node.property.name === "getPixelRatio") return call.arguments.length === 0;
    if (call.arguments.length !== 1) return false;
    let [target] = call.arguments;
    if (target.type === "Identifier" && node.object.type === "Identifier") {
      const statement = parents.get(call), block = parents.get(statement);
      if (statement?.type !== "ExpressionStatement" || block?.type !== "BlockStatement") return false;
      const declaration = block.body[block.body.indexOf(statement) - 1];
      if (declaration?.type !== "VariableDeclaration" || declaration.kind !== "const" ||
          declaration.declarations.length !== 1) return false;
      const [local] = declaration.declarations;
      if (local.id.type !== "Identifier" || binding(local.id) !== binding(target)) return false;
      target = local.init;
    }
    const ctor = target?.callee;
    return target?.type === "NewExpression" && !target.arguments.length && ctor.type === "MemberExpression" &&
      !ctor.computed && ctor.property.type === "Identifier" && ctor.property.name === "Vector2" &&
      closedConsumerValue(ctor.object, BASE_NAMESPACE);
  }
  // The public target setter can be overridden and observes internal output
  // switches in r186. Admit only direct calls on the closed renderer, with
  // a locally owned 2D target or an explicit return to the canvas.
  function inspectorTargetSelection(node) {
    const name = node.property.name;
    if (!consumerContract.inspectorCompute || node.computed || node.optional || node.property.type !== "Identifier" ||
        !["setRenderTarget", "setMRT", "readRenderTargetPixelsAsync"].includes(name) ||
        !closedConsumerValue(node.object, WEBGPU)) return false;
    const call = parents.get(node);
    if (call?.type !== "CallExpression" || call.optional || call.callee !== node) return false;
    const [target] = call.arguments;
    if (name === "readRenderTargetPixelsAsync")
      return call.arguments.length === 6 && parents.get(call)?.type === "AwaitExpression" &&
        inspectorLocalTarget(target, node.object, call);
    if (call.arguments.length !== 1 || parents.get(call)?.type !== "ExpressionStatement") return false;
    if (target.type === "Literal") return target.value === null;
    if (name === "setMRT") return inspectorMRT(target);
    if (target.type === "ConditionalExpression")
      return [target.consequent, target.alternate].every(value => inspectorLocalTarget(value, node.object));
    return inspectorLocalTarget(target, node.object);
  }
  function localInitialization(ref, use, init) {
    return use?.type === "VariableDeclarator" && use.id === ref &&
      parents.get(parents.get(use))?.type !== "ExportNamedDeclaration" ||
      use?.type === "AssignmentExpression" && use.left === ref && use.right === init &&
      use.operator === "=" && parents.get(use)?.type === "ExpressionStatement";
  }
  // r186 ParametersGroup owns its Item. Changing only that folder's
  // visibility does not expose the element or the Inspector.
  function inspectorFolderDisplay(node) {
    if (node.property.name !== "paramList" || node.computed || node.optional ||
        !closedConsumerValue(node.object, INSPECTOR_GROUP)) return false;
    for (const name of ["domElement", "style", "display"]) {
      const parent = parents.get(node);
      if (parent?.type !== "MemberExpression" || parent.object !== node ||
          parent.optional || parent.computed || parent.property.name !== name) return false;
      node = parent;
    }
    const write = parents.get(node);
    return write?.type === "AssignmentExpression" && write.left === node && write.operator === "=" &&
      parents.get(write)?.type === "ExpressionStatement" && write.right.type === "Literal" &&
      (write.right.value === "none" || write.right.value === "");
  }
  function inspectorMRT(target) {
    if (target.type !== "Identifier") return false;
    const cell = binding(target), sources = origins.get(cell);
    if (!cell.consumerVariable || sources?.length !== 1) return false;
    const [init] = sources;
    if (init?.type !== "CallExpression" || init.optional || init.callee.type !== "Identifier" ||
        binding(init.callee).tsl !== "mrt" || init.arguments.length !== 1 ||
        init.arguments[0].type !== "ObjectExpression") return false;
    const fields = init.arguments[0].properties;
    if (fields.length !== 2 || ![["output", "output"], ["normal", "normalWorld"]].every(([name, role]) =>
        fields.some(p => p.type === "Property" && !p.computed && p.kind === "init" &&
          (p.key.name ?? p.key.value) === name && p.value.type === "Identifier" && binding(p.value).tsl === role))) return false;
    return nodes.every(ref => ref.type !== "Identifier" || ref === target || binding(ref) !== cell ||
      localInitialization(ref, parents.get(ref), init));
  }
  function inspectorLocalTarget(target, receiver, read = null) {
    if (target.type !== "Identifier") return false;
    const cell = binding(target), sources = origins.get(cell);
    if (!cell.consumerVariable || sources?.length !== 1) return false;
    const [init] = sources, ctor = init?.callee;
    if (init?.type !== "NewExpression" || ctor.type !== "MemberExpression" || ctor.computed ||
        ctor.property.type !== "Identifier" || ctor.property.name !== "RenderTarget" ||
        !closedConsumerValue(ctor.object, BASE_NAMESPACE) || init.arguments.length < 2 || init.arguments.length > 3 ||
        init.arguments.some(arg => arg.type === "SpreadElement")) return false;
    const samples = value => value.type === "ConditionalExpression" &&
      [value.consequent, value.alternate].every(v => v.type === "Literal" && [1, 4].includes(v.value));
    const options = init.arguments[2];
    const nearest = v => v.type === "MemberExpression" && !v.computed && v.property.name === "NearestFilter" &&
      closedConsumerValue(v.object, BASE_NAMESPACE);
    if (options && (options.type !== "ObjectExpression" || !options.properties.every(p =>
        p.type === "Property" && !p.computed && p.kind === "init" &&
        (p.key.name === "samples" && samples(p.value) ||
         p.key.name === "count" && p.value.type === "Literal" && p.value.value === 2 ||
         ["minFilter", "magFilter"].includes(p.key.name) && nearest(p.value) ||
         p.key.name === "depthBuffer" && p.value.type === "Literal" && typeof p.value.value === "boolean")))) return false;
    const pair = options?.properties.some(p => p.key.name === "count");
    const attachment = index => index.type === "Literal" && (index.value === 0 || index.value === 1);
    if (read) {
      const [, x, y, width, height, index] = read.arguments;
      const dimension = (value, name) => {
        const source = value.type === "Identifier" && recordSources.get(binding(value));
        return source?.type === "MemberExpression" && !source.computed && source.property.name === name &&
          source.object.type === "Identifier" && binding(source.object) === cell;
      };
      if (!pair || !attachment(index) || ![x, y].every(v => v.type === "Literal" && v.value === 0) ||
          !dimension(width, "width") || !dimension(height, "height")) return false;
    }
    // Each setter/read is checked at its own call site. Only the same
    // renderer may see this target, including both arms of a selection.
    function targetArgument(ref, use) {
      const arg = use?.type === "ConditionalExpression" && (ref === use.consequent || ref === use.alternate) ? use : ref;
      const call = parents.get(arg), method = call?.callee;
      return call?.type === "CallExpression" && call.arguments[0] === arg && method.type === "MemberExpression" &&
        !method.computed && ["setRenderTarget", "readRenderTargetPixelsAsync"].includes(method.property.name) &&
        method.object.type === "Identifier" && receiver.type === "Identifier" && binding(method.object) === binding(receiver);
    }
    // An ordinary RenderTarget already owns an image. Recognize the
    // guarded size fallback without permitting a replacement of a live one.
    function guardedImage(image, use) {
      const branch = use?.type === "UnaryExpression" ? parents.get(use) : parents.get(parents.get(use));
      if (branch?.type !== "IfStatement" || branch.test.type !== "UnaryExpression" ||
          branch.test.operator !== "!" || branch.consequent.type !== "ExpressionStatement") return false;
      const write = branch.consequent.expression;
      if (write.type !== "AssignmentExpression" || write.operator !== "=" || write.right.type !== "ObjectExpression" ||
          image !== branch.test.argument && image !== write.left) return false;
      const fields = write.right.properties;
      if (fields.length !== 2) return false;
      for (const field of [branch.test.argument, write.left]) {
        const texture = field.object;
        if (field.type !== "MemberExpression" || field.computed || field.property.name !== "image" ||
            texture.type !== "MemberExpression" || texture.computed || texture.property.name !== "texture" ||
            texture.object.type !== "Identifier" || binding(texture.object) !== cell) return false;
      }
      return ["width", "height"].every((name, i) => fields.some(p =>
        p.type === "Property" && !p.computed && p.kind === "init" && p.key.name === name &&
        p.value.type === "Literal" && Number.isSafeInteger(p.value.value) && p.value.value === init.arguments[i].value));
    }
    for (const ref of nodes) {
      if (ref.type !== "Identifier" || ref === target || binding(ref) !== cell) continue;
      const use = parents.get(ref);
      if (localInitialization(ref, use, init) || pair && targetArgument(ref, use)) continue;
      if (use?.type !== "MemberExpression" || use.object !== ref || use.computed ||
          use.property.type !== "Identifier") return false;
      const outer = parents.get(use);
      if (pair && ["width", "height"].includes(use.property.name) && outer?.type === "VariableDeclarator" &&
          outer.id.type === "Identifier" && recordSources.get(binding(outer.id)) === use) continue;
      if (pair && use.property.name === "textures" && outer?.type === "MemberExpression" && outer.object === use &&
          outer.computed && attachment(outer.property)) {
        const member = parents.get(outer), write = parents.get(member);
        if (member?.type === "CallExpression" && member.arguments[0] === outer && member.callee.type === "Identifier" &&
            binding(member.callee).tsl === "texture") continue;
        if (member?.type === "MemberExpression" && member.object === outer && !member.computed &&
            member.property.name === "name" && write?.type === "AssignmentExpression" && write.left === member &&
            write.operator === "=" && parents.get(write)?.type === "ExpressionStatement" &&
            write.right.type === "Literal" && write.right.value === ["output", "normal"][outer.property.value]) continue;
        return false;
      }
      if (use.property.name === "texture") {
        if (outer?.type === "CallExpression" && outer.arguments[0] === use && outer.callee.type === "Identifier" &&
            binding(outer.callee).tsl === "texture") continue;
        // Collision passes configure the sampled image before computing.
        const write = parents.get(outer);
        if (outer?.type === "MemberExpression" && outer.property.name === "image" && guardedImage(outer, write)) continue;
        if (outer?.type !== "MemberExpression" || outer.object !== use || outer.computed ||
            write?.type !== "AssignmentExpression" || write.operator !== "=" || write.left !== outer ||
            parents.get(write)?.type !== "ExpressionStatement") return false;
        const key = outer.property.name, value = write.right;
        if (key === "generateMipmaps" && value.type === "Literal" && value.value === false) continue;
        const expected = key === "type" ? "HalfFloatType" : key === "format" ? "RedFormat" :
          key === "magFilter" || key === "minFilter" ? "NearestFilter" : null;
        if (expected && value.type === "MemberExpression" && !value.computed && value.property.name === expected &&
            closedConsumerValue(value.object, BASE_NAMESPACE)) continue;
        return false;
      }
      if (use.property.name === "setSize" && outer?.type === "CallExpression" && outer.callee === use &&
          outer.arguments.length === 2 && outer.arguments.every(arg => arg.type !== "SpreadElement")) continue;
      if (use.property.name === "samples" && outer?.type === "AssignmentExpression" && outer.left === use &&
          outer.operator === "=" && samples(outer.right)) continue;
      return false;
    }
    return true;
  }
  // Resize handlers store scalar dimensions for a later inset draw. Keep
  // object overloads, unknown writes and user coercions on the source path.
  function inspectorDimension(value, depth = 0) {
    if (depth > 6) return false;
    if (value.type === "Literal") return Number.isFinite(value.value);
    if (value.type === "MemberExpression")
      return !value.computed && !value.optional && value.object.type === "Identifier" &&
        value.object.name === "window" && !binding(value.object).local &&
        ["innerWidth", "innerHeight"].includes(value.property.name);
    if (value.type === "BinaryExpression" && ["-", "/", "+", "*"].includes(value.operator))
      return inspectorDimension(value.left, depth + 1) && inspectorDimension(value.right, depth + 1);
    if (value.type !== "Identifier") return false;
    const cell = binding(value), sources = origins.get(cell);
    if (!cell.consumerVariable || sources?.length !== 1 || !sources[0]) return false;
    return nodes.every(ref => ref.type !== "Identifier" || binding(ref) !== cell || !recordWrite(ref) ||
      localInitialization(ref, parents.get(ref), sources[0])) && inspectorDimension(sources[0], depth + 1);
  }
  function inspectorCanvasState(node) {
    const name = node.property.name;
    if (!consumerContract.inspectorCompute || node.computed || node.optional || node.property.type !== "Identifier" ||
        !["autoClear", "getClearAlpha", "setClearAlpha", "clear", "clearDepth", "setViewport",
          "setScissor", "setScissorTest"].includes(name) ||
        !closedConsumerValue(node.object, WEBGPU)) return false;
    const use = parents.get(node);
    const same = (field, key) => field?.type === "MemberExpression" && !field.computed && !field.optional &&
      field.property.name === key && field.object.type === "Identifier" && node.object.type === "Identifier" &&
      binding(field.object) === binding(node.object);
    const saved = arg => arg.type === "Identifier" ? recordSources.get(binding(arg)) : null;
    if (name === "autoClear") {
      if (use?.type === "VariableDeclarator" && use.init === node && use.id.type === "Identifier")
        return recordSources.get(binding(use.id)) === node;
      if (use?.type !== "AssignmentExpression" || use.left !== node || use.operator !== "=" ||
          parents.get(use)?.type !== "ExpressionStatement") return false;
      return use.right.type === "Literal" && typeof use.right.value === "boolean" ||
        use.right.type === "BinaryExpression" && ["===", "!=="].includes(use.right.operator) ||
        same(saved(use.right), name);
    }
    // A source feature check may test this method, but cannot detach it
    // or restore an arbitrary value obtained through another receiver.
    const alpha = call => call?.type === "CallExpression" && !call.optional && !call.arguments.length &&
      same(call.callee, "getClearAlpha");
    const guarded = expr => expr?.type === "ConditionalExpression" && same(expr.test, "getClearAlpha") &&
      alpha(expr.consequent) && expr.alternate.type === "Identifier" && expr.alternate.name === "undefined" &&
      !binding(expr.alternate).local;
    if (name === "getClearAlpha") return alpha(use) || use?.test === node && guarded(use);
    if (use?.type !== "CallExpression" || use.callee !== node || use.optional ||
        parents.get(use)?.type !== "ExpressionStatement") return false;
    if (name === "clear" || name === "clearDepth") return use.arguments.length === 0;
    if (name === "setViewport" || name === "setScissor")
      return use.arguments.length === 4 && use.arguments.every(arg => inspectorDimension(arg));
    if (use.arguments.length !== 1) return false;
    const [value] = use.arguments, init = saved(value);
    if (name === "setScissorTest") return value.type === "Literal" && typeof value.value === "boolean";
    return value.type === "Literal" && Number.isFinite(value.value) || alpha(init) || guarded(init);
  }
  // The clustered overlay also reads two numeric limits and the light count
  // of a resized scene grid. Neither the manager nor its node can escape.
  function closedClusteredLighting(write) {
    const id = node => node?.type === "Identifier" ? binding(node) : null;
    const origin = cell => cell?.consumerVariable && origins.get(cell)?.length === 1 ? origins.get(cell)[0] : null;
    const manager = id(write.right), init = origin(manager), ctor = id(init?.callee);
    if (init?.type !== "NewExpression" || init.arguments.length || !ctor?.clusteredLighting) return false;
    const method = (ref, name, count) => {
      const field = parents.get(ref), call = parents.get(field);
      if (field?.type !== "MemberExpression" || field.object !== ref || field.computed || field.optional ||
          field.property.name !== name || writtenMembers.has(name) || call?.type !== "CallExpression" ||
          call.callee !== field || call.optional || call.arguments.length !== count ||
          call.arguments.some(arg => arg.type === "SpreadElement")) return null;
      return call;
    };
    return nodes.every(ref => {
      const cell = id(ref), use = parents.get(ref);
      if (cell === ctor) return use?.type === "ImportSpecifier" || ref === init.callee;
      if (cell !== manager || ref === write.left.property || ref === write.right || localInitialization(ref, use, init)) return true;
      if (use?.type !== "MemberExpression" || use.object !== ref || use.computed || use.optional) return false;
      if (["zSlices", "maxLightsPerCluster"].includes(use.property.name)) return !recordWrite(use);
      const get = method(ref, "getNode", 1);
      if (!get) return false;
      const scene = origin(id(get.arguments[0])), size = method(get, "setSize", 2);
      if (scene?.type !== "NewExpression" || scene.arguments.length || scene.callee.type !== "MemberExpression" ||
          scene.callee.computed || scene.callee.property.name !== "Scene" ||
          !closedConsumerValue(scene.callee.object, BASE_NAMESPACE) || !size) return false;
      const decl = parents.get(size), grid = id(decl?.id);
      return decl?.type === "VariableDeclarator" && parents.get(decl)?.kind === "const" && origin(grid) === size &&
        nodes.every(node => id(node) !== grid || localInitialization(node, parents.get(node), size) ||
          method(node, "getClusterLightCount", 1) !== null);
    });
  }
  // Only the exact imported constructor may install the manager.
  function installsLighting(write) {
    if (write?.type !== "AssignmentExpression" || write.operator !== "=" ||
        parents.get(write)?.type !== "ExpressionStatement") return false;
    const {left, right} = write;
    return left.type === "MemberExpression" && !left.computed && !left.optional && left.property.name === "lighting" &&
      closedConsumerValue(left.object, WEBGPU) && (right.type === "NewExpression" && !right.arguments.length &&
        right.callee.type === "Identifier" && binding(right.callee).dynamicLighting === true ||
        right.type === "Identifier" && closedClusteredLighting(write));
  }
  // Only the direct, source-verified registration consumes the library.
  // Detaching it, replacing a method or exposing the shadow map stays opaque.
  function inspectorLightUse(node) {
    if (consumerContract.inspectorCompute && !node.computed && node.property.name === "lighting")
      return installsLighting(parents.get(node));
    if (!consumerContract.inspectorCompute || node.computed ||
        (node.property.name !== "library" && node.property.name !== "shadowMap")) return false;
    const field = parents.get(node), use = parents.get(field);
    if (field?.type !== "MemberExpression" || field.object !== node || field.computed ||
        !closedConsumerValue(node.object, WEBGPU)) return false;
    if (node.property.name === "shadowMap" && (field.property.name === "enabled" || field.property.name === "transmitted"))
      return use?.type === "AssignmentExpression" && use.operator === "=" && use.left === field &&
        (use.right.type === "Literal" && typeof use.right.value === "boolean" ||
          field.property.name === "enabled" && inspectorShadowToggle(use));
    if (node.property.name === "shadowMap" && field.property.name === "type" &&
        use?.type === "AssignmentExpression" && use.operator === "=" && use.left === field) {
      const value = use.right;
      return value.type === "MemberExpression" && !value.computed && value.object.type === "Identifier" &&
        closedConsumerValue(value.object, BASE_NAMESPACE) &&
        ["BasicShadowMap", "PCFShadowMap", "VSMShadowMap"].includes(value.property.name);
    }
    if (node.property.name !== "library" || field.property.name !== "addLight" ||
        use?.type !== "CallExpression" || use.callee !== field || use.arguments.length !== 2 ||
        parents.get(use)?.type !== "ExpressionStatement") return false;
    return use.arguments.every((arg, i) => arg.type === "Identifier" &&
      binding(arg).sunImport === (i ? "SunLight" : "SunLightNode"));
  }
  // The panel is owned by the verified Inspector. Only its direct attachment
  // to a known DOM host with an unused result keeps the element confined.
  function inspectorPanelAttachment(node) {
    if (!inspectorCanvas || node.computed || node.property.name !== "domElement" ||
        !closedConsumerValue(node.object, INSPECTOR)) return false;
    const call = parents.get(node);
    return call?.type === "CallExpression" && call.arguments.length === 1 && call.arguments[0] === node &&
      parents.get(call)?.type === "ExpressionStatement" && isClosedDomAttachCall(call) &&
      !call.callee.computed && call.callee.property.name === "appendChild";
  }
  if (inspectorCanvas) inspectorMethods.add("createParameters");
  const inspectorViews = new Set([...inspectorSettings, "isRunning", "isAvailable", "isRendererInspector", "fps", "frames",
    "lastFrame", "currentFrame", "currentContext", "currentRender", "currentCompute", "currentNodes"]);
  // The exact source pipeline owns its renderer. Public node expressions are
  // still validated by the renderer's node/context admission; exposing the
  // pipeline, replacing its owner or accessing its private hooks stays opaque.
  const pipelineMethods = new Set(["render", "renderAsync", "dispose"]);
  const pipelineSettings = new Set(["outputNode", "outputColorTransform", "needsUpdate"]);
  const pipelineViews = new Set([...pipelineSettings, "renderer", "isRenderPipeline", "isDirectRenderPipeline"]);
  // PMREMGenerator (served by createPMREMGeneratorClass on routed builds) owns
  // its renderer internally and returns only standard RenderTarget instances.
  // Private fields, prototype mutations and escaping instances stay opaque.
  const pmremMethods = new Set(["fromScene", "fromSceneAsync", "fromEquirectangular", "fromEquirectangularAsync",
    "fromCubemap", "fromCubemapAsync", "compileCubemapShader", "compileEquirectangularShader", "dispose"]);
  // Verified pinned CubeCamera never retains the renderer; update(renderer, scene)
  // only calls public render-target/render methods and depth-reverse query.
  const cubeCameraMethods = new Set(["update", "updateCoordinateSystem", "updateMatrixWorld", "updateWorldMatrix"]);
  const cubeCameraSettings = new Set(["activeMipmapLevel", "coordinateSystem", "visible", "name", "renderOrder"]);
  const cubeCameraViews = new Set([...cubeCameraSettings, "position", "rotation", "quaternion", "scale", "layers", "renderTarget", "matrixWorld", "up"]);
  // Verified pinned QuadMesh (three/webgpu) never retains its renderer; render/
  // renderAsync only invoke public renderer.render(this, _camera) / init().
  const quadMeshMethods = new Set(["render", "renderAsync", "updateMatrix", "updateMatrixWorld", "updateWorldMatrix"]);
  const quadMeshSettings = new Set(["material", "visible", "name", "renderOrder"]);
  const quadMeshViews = new Set([...quadMeshSettings, "camera", "geometry", "isQuadMesh", "isMesh", "position", "rotation", "quaternion", "scale", "layers", "matrixWorld"]);
  const checkedPrototypes = consumerContract && freshPrototypeInstallations(nodes);
  // Screen-space reflections can replace the environment specular term. The
  // retained light model sees a builder with access to the renderer, so prove
  // the entire wrapper, including the one call back to the original method.
  if (consumerContract?.webgpuNamespaces?.size && consumerContract.tslVec3.size) {
    const member = (node, key) => node?.type === "MemberExpression" && !node.computed && !node.optional &&
      node.property.type === "Identifier" && node.property.name === key && node.object;
    const model = proto => member(member(proto, "prototype"), "PhysicalLightingModel");
    const coat = expr => member(expr, "clearcoatRadiance")?.type === "ThisExpression";
    const call = (expr, arity) => expr?.type === "CallExpression" && !expr.optional && expr.arguments.length === arity;
    const zero = expr => call(expr, 1) && expr.callee.type === "Identifier" &&
      consumerContract.tslVec3.has(expr.callee.name) && binding(expr.callee) === scopes.get(ast).get(expr.callee.name) &&
      expr.arguments[0].type === "Literal" && expr.arguments[0].value === 0;
    for (const [index, declaration] of ast.body.entries()) {
      if (declaration.type !== "VariableDeclaration" || declaration.kind !== "const" || declaration.declarations.length !== 1) continue;
      const [{id, init}] = declaration.declarations;
      const read = member(init, "indirectSpecular"), namespace = model(read);
      if (id.type !== "Identifier" || namespace?.type !== "Identifier" || !consumerContract.webgpuNamespaces.has(namespace.name)) continue;
      const install = ast.body[index + 1]?.expression;
      if (install?.type !== "AssignmentExpression" || install.operator !== "=") continue;
      const write = member(install.left, "indirectSpecular"), target = model(write), fn = install.right;
      if (target?.type !== "Identifier" || binding(target) !== binding(namespace) || fn.type !== "FunctionExpression" ||
          fn.id || fn.generator || fn.async || fn.params.length !== 1 || fn.params[0].type !== "Identifier" || fn.body.body.length !== 3) continue;
      const [set, guard, forward] = fn.body.body, builder = fn.params[0].name;
      const radiance = set.expression, context = member(member(radiance?.left, "radiance"), "context");
      if (radiance?.type !== "AssignmentExpression" || radiance.operator !== "=" || context?.type !== "Identifier" ||
          context.name !== builder || !zero(radiance.right)) continue;
      if (guard.type !== "IfStatement" || !coat(guard.test) || guard.alternate ||
          guard.consequent.type !== "BlockStatement" || guard.consequent.body.length !== 1) continue;
      const assign = guard.consequent.body[0].expression, invoke = forward.expression;
      if (!call(assign, 1) || !coat(member(assign.callee, "assign")) || !zero(assign.arguments[0]) ||
          !call(invoke, 2) || invoke.arguments[0].type !== "ThisExpression" ||
          invoke.arguments[1].type !== "Identifier" || invoke.arguments[1].name !== builder) continue;
      const saved = member(invoke.callee, "call");
      if (saved?.type !== "Identifier" || binding(saved) !== binding(id) ||
          nodes.some(n => n.type === "Identifier" && n !== id && n !== saved && binding(n) === binding(id))) break;
      checkedPrototypes.add(read);
      checkedPrototypes.add(write);
      break;
    }
  }
  const reflection = new Set(["prototype", "__proto__", "constructor", "getPrototypeOf", "setPrototypeOf",
    "defineProperty", "defineProperties", "getOwnPropertyDescriptor", "getOwnPropertyDescriptors",
    "__defineGetter__", "__defineSetter__", "__lookupGetter__", "__lookupSetter__", "eval", "Function", "Reflect"]);
  // Reuse the lexical origins already collected for renderer ownership. A node
  // graph's ordinary .assign() is not Object.assign(), but aliases of the
  // intrinsic must not hide writes to the retained component's host methods.
  // Origins and closed helper/record facts are fixed before this walk. Cache
  // both meanings separately so shared alias DAGs take bounded work; a cycle
  // or depth limit still conservatively marks an intrinsic boundary.
  const intrinsicOrigins = [new WeakMap(), new WeakMap()];
  const objectIntrinsic = (node, visiting = new Set(), depth = 0, globalReceiver = false) => {
    if (!node) return false;
    const memo = intrinsicOrigins[globalReceiver ? 1 : 0];
    if (memo.has(node)) return memo.get(node);
    if (depth > 64) return true;
    const result = resolveObjectIntrinsic(node, visiting, depth, globalReceiver);
    memo.set(node, result);
    return result;
  };
  const resolveObjectIntrinsic = (node, visiting, depth, globalReceiver) => {
    const visit = value => objectIntrinsic(value, visiting, depth + 1, globalReceiver);
    const field = recordField(node);
    if (field) return visit(field);
    if (node.type === "Identifier") {
      const cell = binding(node);
      if (!cell.local && (globalReceiver ? globalObjects.has(node.name) : node.name === "Object")) return true;
      if (!origins.has(cell)) return false;
      if (visiting.has(cell)) return true;
      visiting.add(cell);
      const result = origins.get(cell).some(visit);
      visiting.delete(cell);
      return result;
    }
    if (node.type === "MemberExpression") {
      const names = staticPropertyNames(node);
      return (!names || names.some(name => globalReceiver ? globalObjects.has(name) : name === "Object")) &&
        objectIntrinsic(node.object, visiting, depth + 1, true);
    }
    if (node.type === "SequenceExpression") return visit(node.expressions.at(-1));
    if (node.type === "ChainExpression") return visit(node.expression);
    if (node.type === "ConditionalExpression" || node.type === "LogicalExpression")
      return visit(node.consequent ?? node.left) || visit(node.alternate ?? node.right);
    if (node.type === "CallExpression" && closedHelpers.has(localHelper(node)))
      return helperReturns.get(localHelper(node)).some(visit);
    return false;
  };
  // Only FirstPersonControls invokes domElement.focus(); non-DOM .focus writes
  // (e.g. spotLight.shadow.focus = 1) must not block unrelated controls contracts.
  const hasFirstPersonControls = Boolean(consumerContract && (
    consumerContract.firstPerson === true ||
    [...(consumerContract.bindings?.values() ?? [])].includes("first-person") ||
    [...(consumerContract.namespaces?.values() ?? [])].includes("first-person")
  ));
  const controlsHostMethods = new Set(["addEventListener", "removeEventListener", "setPointerCapture", "releasePointerCapture",
    "requestPointerLock", "exitPointerLock",
    "getRootNode", "getBoundingClientRect", ...(hasFirstPersonControls ? ["focus"] : []), ...hostMethods, "appendChild", "append", "prepend", "insertBefore", "replaceChild"]);
  const isControlsCanvasInput = (call, argument, index) => (kind(argument) & RESOURCE) === CANVAS &&
    !call.arguments.some(value => value.type === "SpreadElement") && closedDomValue(argument) &&
    (call.type === "NewExpression" && closedConsumerValue(call.callee, CONTROL_CONSTRUCTORS) && index === controlsCanvasIndex(call.callee) ||
      call.type === "CallExpression" && call.callee.type === "MemberExpression" && closedConsumerValue(call.callee.object, CONTROLS) &&
      staticPropertyNames(call.callee)?.every(name => name === "connect") && index === 0);
  // FlyControls keeps its listeners on the canvas but reads pointer offset
  // and size from domElement. Only transfer that reference to the same
  // private div that received the canvas before control construction.
  const hasFlyControls = consumerContract?.inspectorCompute && [...consumerContract.bindings.values()].includes("fly");
  const flyContainer = ({left, right, operator}, statement) => {
    if (operator !== "=" || left.computed || left.object.type !== "Identifier" ||
        right.type !== "Identifier" || statement?.type !== "ExpressionStatement" || moduleHasRecordReflection ||
        !closedConsumerValue(left.object, CONTROLS) || !closedDomValue(right)) return false;
    const controls = origins.get(binding(left.object)), host = binding(right), values = origins.get(host);
    if (controls?.length !== 1 || !host.consumerVariable || values?.length !== 1) return false;
    const [init] = controls, [element] = values;
    const member = (node, name) => node?.type === "MemberExpression" && !node.computed && !node.optional &&
      node.property.name === name;
    if (init.type !== "NewExpression" || init.callee.type !== "Identifier" || !binding(init.callee).flyControls ||
        init.arguments.length !== 2 || !member(init.arguments[1], "domElement") ||
        element.type !== "CallExpression" || element.optional || !member(element.callee, "createElement") ||
        element.callee.object.name !== "document" || binding(element.callee.object).local ||
        element.arguments.length !== 1 || element.arguments[0].value !== "div") return false;
    const renderer = init.arguments[1].object, block = parents.get(statement);
    if (renderer.type !== "Identifier" || !closedConsumerValue(renderer, WEBGPU) || block?.type !== "BlockStatement") return false;
    const start = block.body.indexOf(parents.get(parents.get(element)));
    const create = block.body.indexOf(parents.get(parents.get(init)));
    if (start < 0 || create <= start || block.body.indexOf(statement) <= create) return false;
    let attached = false;
    return nodes.every(ref => {
      if (ref.type === "ExportNamedDeclaration" && ref.specifiers.some(s => s.local.name === right.name)) return false;
      if (ref.type !== "Identifier" || ref === right || binding(ref) !== host) return true;
      const use = parents.get(ref), call = parents.get(use);
      if (localInitialization(ref, use, element)) return true;
      if (use.type === "CallExpression") return use.arguments.length === 1 && use.arguments[0] === ref &&
        member(use.callee, "appendChild") && isClosedDomAttachCall(use) && call.type === "ExpressionStatement";
      if (!member(use, "appendChild") || use.object !== ref || call.type !== "CallExpression" || call.callee !== use ||
          call.optional || !isClosedDomAttachCall(call) || call.arguments.length !== 1 ||
          !member(call.arguments[0], "domElement") || call.arguments[0].object.type !== "Identifier" ||
          binding(call.arguments[0].object) !== binding(renderer)) return false;
      const at = block.body.indexOf(parents.get(call));
      attached = at > start && at < create;
      return attached;
    }) && attached;
  };
  const isPassInput = (call, argument, index) => index === 0 && !call.arguments.some(value => value.type === "SpreadElement") &&
    (call.type === "NewExpression" && closedConsumerValue(call.callee, COMPOSER_CTOR) && kind(argument) & RENDERER && closedConsumerValue(argument, WEBGL) ||
      call.type === "CallExpression" && call.callee.type === "MemberExpression" &&
      (closedConsumerValue(call.callee.object, COMPOSER) && staticPropertyNames(call.callee)?.every(name => ["addPass", "insertPass", "removePass"].includes(name)) && closedConsumerValue(argument, PASS) ||
        closedConsumerValue(call.callee.object, PASS) && staticPropertyNames(call.callee)?.every(name => name === "render") && kind(argument) & RENDERER && closedConsumerValue(argument, WEBGL)));
  // WebGL's HDR output retains the actual effects array and calls each pass
  // with its renderer. Admit a fresh literal chain of verified source passes,
  // including a conditional disable, without publishing that array to another
  // consumer that could later inject a native-context observer.
  const closedEffects = (node, depth = 0) => {
    if (!node || depth > 64) return false;
    if (node.type === "Literal") return node.value === null;
    if (node.type === "ArrayExpression") return node.elements.length <= 128 &&
      node.elements.every(element => element && element.type !== "SpreadElement" && closedConsumerValue(element, PASS));
    if (node.type === "SequenceExpression") return closedEffects(node.expressions.at(-1), depth + 1);
    if (node.type === "ChainExpression") return closedEffects(node.expression, depth + 1);
    if (node.type === "ConditionalExpression" || node.type === "LogicalExpression")
      return closedEffects(node.consequent ?? node.left, depth + 1) && closedEffects(node.alternate ?? node.right, depth + 1);
    return false;
  };
  const isEffectsCall = call => call.type === "CallExpression" && call.callee.type === "MemberExpression" &&
    staticPropertyNames(call.callee)?.every(name => name === "setEffects") &&
    closedConsumerValue(call.callee.object, WEBGL) && call.arguments.length <= 1 &&
    (!call.arguments.length || closedEffects(call.arguments[0]));
  const isEffectsArray = node => {
    let value = node;
    for (let depth = 0; depth < 64; depth++) {
      const parent = parents.get(value);
      if (!parent) return false;
      if (parent.type === "ConditionalExpression" && (parent.consequent === value || parent.alternate === value) ||
          parent.type === "LogicalExpression" || parent.type === "ChainExpression" ||
          parent.type === "SequenceExpression" && parent.expressions.at(-1) === value) { value = parent; continue; }
      return isEffectsCall(parent) && parent.arguments[0] === value;
    }
    return false;
  };
  const isComputationInput = (call, argument, index) => index === 2 && call.type === "NewExpression" &&
    !call.arguments.some(value => value.type === "SpreadElement") && closedConsumerValue(call.callee, GPGPU_CTOR) &&
    kind(argument) & RENDERER && closedConsumerValue(argument, WEBGL);
  const isInspectorInput = (call, argument, index) => index === 0 && call.type === "CallExpression" &&
    call.callee.type === "MemberExpression" && staticPropertyNames(call.callee)?.every(name => name === "setRenderer") &&
    closedConsumerValue(call.callee.object, INSPECTOR) && closedConsumerValue(argument, WEBGPU);
  const isPipelineInput = (call, argument, index) => index === 0 && call.type === "NewExpression" &&
    !call.arguments.some(value => value.type === "SpreadElement") && closedConsumerValue(call.callee, PIPELINE_CTOR) &&
    closedConsumerValue(argument, WEBGPU);
  const isPmremInput = (call, argument, index) => index === 0 && call.type === "NewExpression" &&
    !call.arguments.some(value => value.type === "SpreadElement") && call.arguments.length === 1 &&
    closedConsumerValue(call.callee, PMREM_CTOR) && Boolean(kind(argument) & RENDERER) &&
    closedConsumerValue(argument, RENDERER);
  const isCubeCameraInput = (call, argument, index) => index === 0 && call.type === "CallExpression" &&
    call.callee.type === "MemberExpression" && !call.arguments.some(value => value.type === "SpreadElement") &&
    call.arguments.length === 2 && staticPropertyNames(call.callee)?.every(name => name === "update") &&
    closedConsumerValue(call.callee.object, CUBE_CAMERA) && Boolean(kind(argument) & RENDERER) &&
    closedConsumerValue(argument, RENDERER);
  // r186 converts all six faces synchronously. Only pass the renderer to a
  // fresh local target, before any alias or intervening code can replace the method.
  function isCubeConversion(call, renderer, index) {
    const method = call.callee;
    if (!consumerContract?.inspectorCompute || index !== 0 || call.type !== "CallExpression" || call.optional ||
        call.arguments.length !== 2 || call.arguments[1].type !== "Identifier" || renderer.type !== "Identifier" ||
        method.type !== "MemberExpression" || method.optional || method.computed || method.object.type !== "Identifier" ||
        method.property.name !== "fromEquirectangularTexture" || writtenMembers.has(method.property.name) ||
        !closedConsumerValue(renderer, WEBGPU)) return false;
    const cube = binding(method.object), sources = origins.get(cube);
    if (!cube.consumerVariable || sources?.length !== 1) return false;
    const [init] = sources, ctor = init?.callee, size = init?.arguments?.[0];
    if (init?.type !== "NewExpression" || ctor.type !== "MemberExpression" || ctor.computed ||
        ctor.property.name !== "CubeRenderTarget" || ctor.object.type !== "Identifier" ||
        !consumerContract.webgpuNamespaces?.has(ctor.object.name) || !closedConsumerValue(ctor.object, BASE_NAMESPACE) ||
        init.arguments.length !== 1 || size.type !== "Identifier" || !binding(size).consumerVariable) return false;
    const decl = parents.get(init), statement = parents.get(decl), block = parents.get(statement);
    if (decl?.type !== "VariableDeclarator" || decl.id.type !== "Identifier" || statement?.kind !== "const" ||
        statement.declarations.length !== 1 || block?.type !== "BlockStatement" ||
        block.body[block.body.indexOf(statement) + 1]?.expression !== call) return false;
    return nodes.every(ref => {
      if (ref.type !== "Identifier" || ref === method.object || ref === decl.id || binding(ref) !== cube) return true;
      const use = parents.get(ref), result = parents.get(use);
      return use?.type === "MemberExpression" && use.object === ref && !use.optional && !use.computed &&
        use.property.name === "texture" && result?.type === "VariableDeclarator" && result.init === use;
    });
  }
  // The pinned GaussianSplat dispatches a CountingSort without keeping the
  // renderer. Follow aliases into local camera-fitting helpers and the scene
  // so that replacing the sort through a second name still refuses the route.
  function isSplatSort(call, renderer, index) {
    const method = call.callee;
    const member = (node, key) => node?.type === "MemberExpression" && !node.computed &&
      !node.optional && node.property.name === key;
    const standalone = node => parents.get(node)?.type === "ExpressionStatement";
    if (index !== 0 || !consumerContract?.inspectorCompute || !member(method, "updateSort") ||
        call.type !== "CallExpression" || call.optional || call.arguments.length !== 2 || !standalone(call) ||
        call.arguments[1].type !== "Identifier" || !closedConsumerValue(renderer, WEBGPU) || moduleHasRecordReflection ||
        ["updateSort", "_sort", "compute", "add", "remove", "intersectObject"].some(key => writtenMembers.has(key))) return false;
    const id = node => node?.type === "Identifier" ? binding(node) : null;
    const cleared = node => node?.name === "undefined" && !id(node)?.local;
    const instance = id(method.object);
    const defs = origins.get(instance)?.filter(node => !cleared(node));
    if (!instance?.consumerVariable || defs?.length !== 1 || defs[0]?.type !== "NewExpression" ||
        !id(defs[0].callee)?.splatClass) return false;
    const init = defs[0], aliases = new Set([instance]), scenes = new Set(), hits = new Set();
    function localObject(ref, name) {
      const cell = id(ref), sources = origins.get(cell), expr = sources?.[0];
      return cell?.consumerVariable && sources?.length === 1 && expr?.type === "NewExpression" &&
        member(expr.callee, name) && closedConsumerValue(expr.callee.object, BASE_NAMESPACE);
    }
    if (!localObject(call.arguments[1], "PerspectiveCamera") && !localObject(call.arguments[1], "OrthographicCamera")) return false;
    for (const alias of aliases) {
      if (!alias?.consumerVariable || aliases.size > 16) return false;
      for (const ref of nodes) {
        if (id(ref) !== alias) continue;
        const use = parents.get(ref), outer = parents.get(use);
        if (localInitialization(ref, use, use.right) && (!use.right || use.right === init ||
            cleared(use.right) || aliases.has(id(use.right))) ||
            functions.has(use.type) && use.params.includes(ref) && closedHelpers.has(use) ||
            use.type === "BinaryExpression" && ["===", "!=="].includes(use.operator) && cleared(use.right)) continue;
        if (use.type === "AssignmentExpression" && use.right === ref && use.operator === "=" && standalone(use)) {
          aliases.add(id(use.left));
          continue;
        }
        if (use.type === "CallExpression" && use.arguments[0] === ref) {
          const fn = localHelper(use);
          if (closedHelpers.has(fn) && fn.params[0]?.type === "Identifier") aliases.add(id(fn.params[0]));
          else if ((member(use.callee, "add") || member(use.callee, "remove")) && standalone(use) &&
              use.arguments.length === 1 && localObject(use.callee.object, "Scene")) scenes.add(id(use.callee.object));
          else {
            // A hit retains the picked object. Only expose the point from the
            // nearest hit, never an output array or the object itself.
            const decl = parents.get(outer);
            if (!member(use.callee, "intersectObject") || !localObject(use.callee.object, "Raycaster") ||
                use.arguments.length !== 2 || use.arguments[1].type !== "Literal" || use.arguments[1].value !== true ||
                outer.type !== "MemberExpression" || !outer.computed || outer.property.value !== 0 ||
                decl?.type !== "VariableDeclarator" || decl.id.type !== "Identifier" ||
                parents.get(decl)?.kind !== "const") return false;
            hits.add(id(decl.id));
          }
          continue;
        }
        if (use.object !== ref || use.computed || use.optional) return false;
        if (use === method || member(use, "matrixWorld") && member(outer.callee, "applyMatrix4") ||
            member(use, "splatGeometry") && member(outer, "boundingSphere") ||
            member(use, "updateWorldMatrix") && outer.callee === use && standalone(outer)) continue;
        const invocation = parents.get(outer);
        if (invocation?.callee !== outer || !standalone(invocation) ||
            !(member(use, "rotation") && member(outer, "copy") ||
              (member(use, "geometry") || member(use, "material")) && member(outer, "dispose"))) return false;
      }
    }
    return nodes.every(ref => {
      const cell = id(ref), use = parents.get(ref);
      if (cell?.splatClass) return ref === init.callee || use?.type === "ImportSpecifier";
      if (hits.has(cell)) return use.type === "VariableDeclarator" && use.id === ref ||
        use.type === "IfStatement" && use.test === ref || use.object === ref && member(use, "point");
      if (!scenes.has(cell) || localInitialization(ref, use, origins.get(cell)[0])) return true;
      const outer = parents.get(use);
      return use.object === ref && (member(use, "background") && outer.left === use ||
        (member(use, "add") || member(use, "remove")) && outer.callee === use && standalone(outer)) ||
        use.arguments?.[0] === ref && member(use.callee, "render") && standalone(use) &&
          closedConsumerValue(use.callee.object, WEBGPU);
    });
  }
  // A retained grid holds the renderer only during bake(). Its scene and
  // optional debug helper also hold the grid, so check those owners together.
  function isGridBake(call, renderer, index) {
    const method = call.callee, [, sceneArg, options] = call.arguments, awaited = parents.get(call);
    const member = (node, key) => node?.type === "MemberExpression" && !node.computed && !node.optional &&
      node.property.name === key;
    const discarded = expr => parents.get(expr)?.type === "ExpressionStatement";
    if (index !== 0 || !consumerContract?.inspectorCompute || !member(method, "bake") ||
        method.object.type !== "Identifier" || call.type !== "CallExpression" || call.optional ||
        sceneArg?.type !== "Identifier" || call.arguments.length !== 3 ||
        options.type !== "ObjectExpression" || moduleHasRecordReflection ||
        !closedConsumerValue(renderer, WEBGPU) || ["bake", "add", "remove", "set", "dispose", "update"]
          .some(name => writtenMembers.has(name))) return false;
    const id = node => node?.type === "Identifier" ? binding(node) : null;
    const origin = cell => cell?.consumerVariable && origins.get(cell)?.length === 1 ? origins.get(cell)[0] : null;
    const keys = new Set(options.properties.map(p => p.key?.name));
    const rangeKeys = ["start", "count", "pass"], ranged = rangeKeys.every(key => keys.has(key));
    const coordinate = arg => {
      if (!["x", "y", "z"].some(axis => member(arg, axis))) return false;
      const vector = origin(id(arg.object)), init = parents.get(vector);
      return vector?.type === "NewExpression" && member(vector.callee, "Vector3") &&
        closedConsumerValue(vector.callee.object, BASE_NAMESPACE) && init?.type === "VariableDeclarator" &&
        parents.get(init)?.kind === "const" && vector.arguments.length === 3 &&
        vector.arguments.every(value => value.type === "Literal" && Number.isFinite(value.value));
    };
    // The pinned bake is synchronous. A range can be published during an
    // animation callback without inserting a yield or observing its result.
    if (!(awaited?.type === "AwaitExpression" && discarded(awaited) || ranged && discarded(call)) ||
        keys.size !== options.properties.length || !options.properties.every(p =>
          p.type === "Property" && !p.computed && p.kind === "init" &&
          (["cubemapSize", "near", "far"].includes(p.key.name) || ranged && rangeKeys.includes(p.key.name)) &&
          (p.value.type === "Literal" && Number.isFinite(p.value.value) ||
            ranged && !["cubemapSize", "near"].includes(p.key.name) &&
              (id(p.value)?.consumerVariable || p.key.name === "count" && coordinate(p.value))))) return false;
    const dimension = arg => ["Literal", "Identifier"].includes(arg.type) ||
      arg.type === "MemberExpression" && !arg.computed && !arg.optional &&
      (origin(id(arg.object))?.type === "ObjectExpression" || coordinate(arg));
    const scene = id(sceneArg), world = origin(scene);
    if (world?.type !== "NewExpression" || !member(world.callee, "Scene") || world.arguments.length ||
        !closedConsumerValue(world.callee.object, BASE_NAMESPACE)) return false;
    // A scene may bake several rooms. Pair each debug helper with its own
    // grid binding, including when the room is rebuilt at a new resolution.
    const grids = new Set(), helpers = new Map(), constructors = new Set();
    for (const init of nodes) {
      if (init.type !== "NewExpression") continue;
      const type = id(init.callee)?.probeClass;
      if (!type) continue;
      const assignment = parents.get(init), owner = id(assignment?.id ?? assignment?.left);
      if (!owner?.consumerVariable || !origins.get(owner)?.includes(init)) return false;
      if (type === "LightProbeGrid") {
        if (init.arguments.length !== 6 || !init.arguments.every(dimension)) return false;
        grids.add(owner);
      } else if (type === "LightProbeGridHelper" && (init.arguments.length === 1 ||
          init.arguments.length === 2 && dimension(init.arguments[1]))) {
        const grid = id(init.arguments[0]);
        if (helpers.has(owner) && helpers.get(owner) !== grid) return false;
        helpers.set(owner, grid);
      } else return false;
      constructors.add(init);
    }
    // GUI changes can dispose a helper, clear it, then construct a new one.
    // Every non-null definition must come from the verified class.
    const cleared = node => node?.type === "Literal" && node.value === null;
    for (const cell of [...grids, ...helpers.keys()]) {
      if (grids.has(cell) && helpers.has(cell) ||
          origins.get(cell).some(init => !cleared(init) && !constructors.has(init))) return false;
    }
    const linked = new Set(helpers.values());
    if (!grids.has(id(method.object)) || linked.size !== helpers.size || [...linked].some(grid => !grids.has(grid))) return false;
    // Every other bake must independently pass this same call-site check.
    // Only allow it to share the scene if it uses the same renderer binding.
    const sharedBake = expr => expr?.type === "CallExpression" && member(expr.callee, "bake") &&
      grids.has(id(expr.callee.object)) && id(expr.arguments[1]) === scene &&
      id(renderer) && id(expr.arguments[0]) === id(renderer);
    const standalone = (expr, callee) => expr?.type === "CallExpression" && expr.callee === callee && !expr.optional && discarded(expr);
    const write = (expr, left) => expr?.type === "AssignmentExpression" && expr.left === left && expr.operator === "=" && discarded(expr);
    // A TSL pass retains its scene. Keep that reference local to the
    // verified pass and its color output, including during a ranged bake.
    const scenePass = (call, init) => {
      if (!ranged || call.type !== "CallExpression" || call.optional || id(call.callee)?.tsl !== "pass" ||
          call.arguments.length !== 2 || call.arguments[1].type !== "Identifier" ||
          init.type !== "VariableDeclarator" || init.init !== call || parents.get(init)?.kind !== "const" ||
          !id(init.id)?.consumerVariable || writtenMembers.has("getTextureNode")) return false;
      const pass = id(init.id);
      return nodes.every(ref => {
        if (ref === init.id || id(ref) !== pass) return true;
        const access = parents.get(ref), use = parents.get(access);
        return member(access, "getTextureNode") && access.object === ref && use?.type === "CallExpression" &&
          !use.optional && use.callee === access && !use.arguments.length;
      });
    };
    const aimsAtScene = (position, call) => {
      if (!member(position, "position") || call?.type !== "CallExpression" || call.optional ||
          call.arguments.length !== 3 || call.arguments[1] !== position || !member(call.callee, "lookAt") ||
          writtenMembers.has("lookAt")) return false;
      const matrix = call.callee.object;
      return matrix.type === "NewExpression" && !matrix.arguments.length &&
        member(matrix.callee, "Matrix4") && closedConsumerValue(matrix.callee.object, BASE_NAMESPACE);
    };
    return nodes.every(ref => {
      if (ref.type.startsWith("Export")) return false;
      if (ref.type !== "Identifier" || ref === method.object || ref === sceneArg) return true;
      const cell = binding(ref), use = parents.get(ref), outer = parents.get(use);
      if (cell.probeClass) return constructors.has(use) && use.callee === ref || use?.type === "ImportSpecifier";
      const grid = grids.has(cell);
      if (!grid && cell !== scene && !helpers.has(cell)) return true;
      if (localInitialization(ref, use, origin(cell))) return true;
      if (cell === scene) return use.arguments?.[1] === ref && sharedBake(use) ||
        use.arguments?.[0] === ref && scenePass(use, outer) ||
        aimsAtScene(use, outer) ||
        use.object === ref && ((member(use, "background") || member(use, "environment") || member(use, "environmentIntensity")) && write(outer, use) ||
          (member(use, "add") || member(use, "remove")) && standalone(outer, use)) ||
        use.arguments?.[0] === ref && member(use.callee, "render") && standalone(use, use.callee) &&
          closedConsumerValue(use.callee.object, WEBGPU);
      if (write(use, ref)) return cleared(use.right) || constructors.has(use.right);
      if (use.arguments?.[0] === ref) return use.type === "NewExpression" && id(use.callee)?.probeClass === "LightProbeGridHelper" ||
        use.arguments.length === 1 && (member(use.callee, "add") || member(use.callee, "remove")) &&
          id(use.callee.object) === scene && standalone(use, use.callee);
      if (grid && use.right === ref && member(use.left, "probes"))
        return helpers.get(id(use.left.object)) === cell && write(use, use.left);
      if (use.type === "IfStatement" && use.test === ref || use.type === "UnaryExpression" && use.operator === "!") return true;
      if (use.type === "BinaryExpression" && use.operator === "===" && (cleared(use.right) ||
          use.right.name === "undefined" && !id(use.right)?.local)) return true;
      if (use.object !== ref) return false;
      if (member(use, "visible") && write(outer, use)) return true;
      if ((member(use, "dispose") || !grid && member(use, "update")) && standalone(outer, use)) return !outer.arguments.length;
      if (!grid) return member(use, "probes") && write(outer, use) && id(outer.right) === helpers.get(cell);
      if (member(use, "resolution") && outer.type === "VariableDeclarator" && outer.init === use)
        return outer.id.type === "Identifier" && parents.get(outer)?.kind === "const";
      if (member(use, "bake")) return outer.callee === use && sharedBake(outer);
      if (member(use, "falloff")) return write(outer, use) && outer.right.type === "Literal" && Number.isFinite(outer.right.value);
      return member(use, "position") && member(outer, "set") && outer.object === use && standalone(parents.get(outer), outer);
    });
  }
  // ProgressiveLightMap retains its renderer. TransformControls retains the
  // canvas, including a back-reference through getHelper().controls. Accept
  // only local instances and direct use of their pinned methods.
  function isSceneAddonInput(call, argument, index) {
    if (call.type !== "NewExpression" || call.callee.type !== "Identifier") return false;
    const ctor = binding(call.callee);
    if (!ctor.sceneAddon || moduleHasRecordReflection || call.arguments.length !== 2) return false;
    const transform = ctor.sceneAddon === "TransformControls";
    if (transform ? index !== 1 || (kind(argument) & RESOURCE) !== CANVAS || !closedDomValue(argument) :
        index !== 0 || !closedConsumerValue(argument, WEBGPU)) return false;
    const id = n => n?.type === "Identifier" ? binding(n) : null;
    const origin = c => c?.consumerVariable && origins.get(c)?.length === 1 ? origins.get(c)[0] : null;
    const assignment = parents.get(call), instance = id(assignment?.id ?? assignment?.left);
    if (origin(instance) !== call) return false;
    const member = (n, key) => n?.type === "MemberExpression" && !n.computed && !n.optional && n.property.name === key;
    const standalone = n => parents.get(n)?.type === "ExpressionStatement";
    function sceneAdd(add) {
      if (add?.type !== "CallExpression" || !member(add.callee, "add") || add.arguments.length !== 1 ||
          add.optional || !standalone(add) || writtenMembers.has("add")) return false;
      const scene = id(add.callee.object), init = origin(scene);
      if (init?.type !== "NewExpression" || !member(init.callee, "Scene") || init.arguments.length ||
          !closedConsumerValue(init.callee.object, BASE_NAMESPACE)) return false;
      return nodes.every(ref => {
        if (id(ref) !== scene) return true;
        const use = parents.get(ref), outer = parents.get(use);
        return localInitialization(ref, use, init) || use.object === ref && standalone(outer) &&
          (member(use, "add") && outer.type === "CallExpression" && outer.callee === use ||
           (member(use, "background") || member(use, "fog")) && outer.type === "AssignmentExpression" && outer.left === use) ||
          use.type === "CallExpression" && use.arguments[0] === ref && member(use.callee, "render") &&
            closedConsumerValue(use.callee.object, WEBGPU) && standalone(use);
      });
    }
    return nodes.every(ref => {
      if (ref.type.startsWith("Export")) return false;
      const cell = id(ref);
      if (cell !== instance && cell !== ctor) return true;
      const use = parents.get(ref), outer = parents.get(use);
      // An unrelated instance could expose the same prototype. Every other
      // construction must itself reach this resource check.
      if (cell === ctor) return use?.type === "ImportSpecifier" || use === call ||
        use?.type === "NewExpression" && use.callee === ref && use.arguments.length === 2 &&
        (kind(use.arguments[index]) & RESOURCE) === (transform ? CANVAS : RENDERER);
      if (localInitialization(ref, use, call)) return true;
      if (use.object !== ref || use.computed || use.optional || outer?.type !== "CallExpression" ||
          outer.callee !== use || outer.optional || writtenMembers.has(use.property.name) ||
          outer.arguments.some(arg => arg.type === "SpreadElement")) return false;
      if (!transform) return member(use, "addObjectsToLightMap") && outer.arguments.length === 1 ||
        member(use, "update") && outer.arguments.length === 3 ||
        member(use, "showDebugLightmap") && outer.arguments.length === 1;
      return member(use, "attach") && outer.arguments.length === 1 && standalone(outer) ||
        member(use, "getHelper") && !outer.arguments.length && sceneAdd(parents.get(outer)) ||
        closedControlsListener(outer, true) && standalone(outer);
    });
  }
  // The pinned generator reads six faces in order. Keep its static method
  // private and require the same local cube a pinned CubeCamera can populate.
  function isProbeInput(call, renderer, index) {
    const method = call.callee, target = call.arguments[1];
    if (index !== 0 || call.type !== "CallExpression" || call.optional || call.arguments.length !== 2 ||
        parents.get(call)?.type !== "AwaitExpression" || method.type !== "MemberExpression" ||
        method.optional || method.computed || method.property.name !== "fromCubeRenderTarget" ||
        method.object.type !== "Identifier" || target.type !== "Identifier" || !closedConsumerValue(renderer, WEBGPU)) return false;
    const generator = binding(method.object), cube = binding(target), sources = origins.get(cube);
    if (!generator.probeGenerator || !cube.consumerVariable || sources?.length !== 1) return false;
    const [init] = sources, ctor = init?.callee, size = init?.arguments?.[0];
    if (init?.type !== "NewExpression" || ctor.type !== "MemberExpression" || ctor.computed ||
        ctor.property.name !== "CubeRenderTarget" || !closedConsumerValue(ctor.object, BASE_NAMESPACE) ||
        init.arguments.length !== 1 || size.type !== "Literal" || !Number.isSafeInteger(size.value) || size.value <= 0 ||
        parents.get(parents.get(init))?.kind !== "const") return false;
    return nodes.every(ref => {
      if (ref.type !== "Identifier" || ref === method.object || ref === target) return true;
      const cell = binding(ref), use = parents.get(ref);
      if (cell === generator) return use?.type === "ImportSpecifier";
      return cell !== cube || localInitialization(ref, use, init) ||
        use?.type === "NewExpression" && use.arguments[2] === ref && closedConsumerValue(use.callee, CUBE_CAMERA_CTOR);
    });
  }
  // A pass can draw a QuadMesh as ordinary scene geometry. No renderer is
  // passed to the quad. Keep render()/renderAsync() consumers separate.
  function isSceneQuad(call, mesh) {
    const add = call.callee;
    if (!consumerContract?.inspectorCompute || mesh.type !== "Identifier" || !(kind(mesh) & QUAD_MESH) ||
        call.type !== "CallExpression" || call.optional || call.arguments.length !== 1 ||
        parents.get(call)?.type !== "ExpressionStatement" || add.type !== "MemberExpression" ||
        add.computed || add.optional || add.property.name !== "add" || writtenMembers.has("add") ||
        add.object.type !== "Identifier" || !closedConsumerValue(mesh, QUAD_MESH)) return false;
    const scene = binding(add.object), quad = binding(mesh), owners = origins.get(scene), values = origins.get(quad);
    if (!scene.consumerVariable || owners?.length !== 1 || owners[0]?.type !== "NewExpression" ||
        owners[0].arguments.length || values?.length !== 1 || values[0]?.type !== "NewExpression") return false;
    const ctor = owners[0].callee, init = parents.get(values[0]);
    if (ctor.type !== "MemberExpression" || ctor.computed || ctor.property.name !== "Scene" ||
        !closedConsumerValue(ctor.object, BASE_NAMESPACE) || init?.type !== "VariableDeclarator" ||
        parents.get(init)?.kind !== "const") return false;
    return nodes.every(ref => {
      if (ref.type !== "Identifier" || ref === mesh) return true;
      const cell = binding(ref);
      if (cell !== quad && cell !== scene) return true;
      const use = parents.get(ref), outer = parents.get(use);
      if (localInitialization(ref, use, cell === scene ? owners[0] : values[0])) return true;
      if (cell === quad) {
        const set = parents.get(outer);
        return use?.object === ref && !use.computed && use.property.name === "layers" &&
          outer?.object === use && !outer.computed && outer.property.name === "set" &&
          set?.type === "CallExpression" && set.callee === outer && parents.get(set)?.type === "ExpressionStatement";
      }
      if (use?.type === "CallExpression") return !use.optional && use.arguments[0] === ref &&
        use.callee.type === "Identifier" && binding(use.callee).tsl === "pass";
      if (use?.object !== ref || use.computed || use.optional) return false;
      return use.property.name === "add" && outer?.type === "CallExpression" && outer.callee === use &&
          !outer.optional && parents.get(outer)?.type === "ExpressionStatement" ||
        ["background", "environment"].includes(use.property.name) && outer?.type === "AssignmentExpression" &&
          outer.left === use && outer.operator === "=";
    });
  }
  const isQuadMeshInput = (call, argument, index) => index === 0 && call.type === "CallExpression" &&
    call.callee.type === "MemberExpression" && !call.arguments.some(value => value.type === "SpreadElement") &&
    call.arguments.length === 1 && staticPropertyNames(call.callee)?.every(name => name === "render" || name === "renderAsync") &&
    closedConsumerValue(call.callee.object, QUAD_MESH) && Boolean(kind(argument) & RENDERER) &&
    closedConsumerValue(argument, WEBGPU);
  // Verified pinned KTX2Loader.detectSupport(renderer) / detectSupportAsync(renderer)
  // on WebGPURenderer only queries renderer.hasFeature(...) and await renderer.init()
  // without retaining the renderer. Admit only fresh unmutated KTX2Loader chains or
  // unescaped/unmutated local KTX2Loader bindings so detectSupport cannot be replaced.
  const ktx2ChainMethods = new Set(["setTranscoderPath", "setWorkerLimit", "setPath", "setResourcePath",
    "setCrossOrigin", "setWithCredentials", "setRequestHeader", "detectSupport"]);
  const ktx2SafeCallMethods = new Set([...ktx2ChainMethods, "detectSupportAsync", "load", "loadAsync", "parse", "dispose", "init"]);
  const isFreshKtx2Chain = (node, depth = 0) => {
    if (!node || depth > 32) return false;
    if (node.type === "ChainExpression") return isFreshKtx2Chain(node.expression, depth + 1);
    if (node.type === "NewExpression")
      return !node.arguments.some(value => value.type === "SpreadElement") && closedConsumerValue(node.callee, KTX2_LOADER_CTOR);
    if (node.type === "CallExpression" && node.callee.type === "MemberExpression" &&
        !node.arguments.some(value => value.type === "SpreadElement") &&
        staticPropertyNames(node.callee)?.every(name => ktx2ChainMethods.has(name)))
      return isFreshKtx2Chain(node.callee.object, depth + 1);
    return false;
  };
  const closedKtx2Cells = new WeakMap();
  const isClosedKtx2Local = cell => {
    if (closedKtx2Cells.has(cell)) return closedKtx2Cells.get(cell);
    const cellOrigins = origins.get(cell);
    let closed = Boolean(cell.consumerVariable && cellOrigins?.length && cellOrigins.every(v => isFreshKtx2Chain(v)));
    // Any method that returns `this` (or resolves to `this`, like detectSupportAsync)
    // must not escape its return value into an alias or external call, otherwise
    // that alias could replace `ktx2.detectSupport` before detectSupport(renderer).
    const returnsSelf = name => ktx2ChainMethods.has(name) || name === "detectSupportAsync";
    const isDiscardedOrSafeChain = (callNode, depth = 0) => {
      if (depth > 32) return false;
      const p = parents.get(callNode);
      if (!p) return false;
      if (p.type === "ExpressionStatement" && p.expression === callNode) return true;
      if (p.type === "AwaitExpression" && p.argument === callNode) {
        const gp = parents.get(p);
        return gp?.type === "ExpressionStatement" && gp.expression === p;
      }
      if (p.type === "ChainExpression" && p.expression === callNode) return isDiscardedOrSafeChain(p, depth + 1);
      if (p.type === "MemberExpression" && p.object === callNode && !recordWrite(p)) {
        const nextCall = parents.get(p);
        if (nextCall?.type !== "CallExpression" || nextCall.callee !== p ||
            nextCall.arguments.some(value => value.type === "SpreadElement")) return false;
        const nextNames = staticPropertyNames(p);
        if (!nextNames?.every(name => ktx2SafeCallMethods.has(name))) return false;
        return nextNames.some(returnsSelf) ? isDiscardedOrSafeChain(nextCall, depth + 1) : true;
      }
      return false;
    };
    if (closed) {
      for (const n of nodes) {
        if (n.type !== "Identifier" || binding(n) !== cell) continue;
        const parent = parents.get(n);
        if (parent?.type === "VariableDeclarator" && parent.id === n) continue;
        if (parent?.type === "AssignmentExpression" && parent.left === n && parent.operator === "=" &&
            parents.get(parent)?.type === "ExpressionStatement" &&
            isFreshKtx2Chain(parent.right)) continue;
        if (parent?.type === "MemberExpression" && parent.object === n && !recordWrite(parent)) {
          const callNode = parents.get(parent);
          const names = staticPropertyNames(parent);
          if (callNode?.type === "CallExpression" && callNode.callee === parent &&
              !callNode.arguments.some(value => value.type === "SpreadElement") &&
              names?.every(name => ktx2SafeCallMethods.has(name)) &&
              (!names.some(returnsSelf) || isDiscardedOrSafeChain(callNode))) continue;
        }
        closed = false; break;
      }
    }
    closedKtx2Cells.set(cell, closed);
    return closed;
  };
  const isClosedKtx2LoaderReceiver = (node, depth = 0) => {
    if (!node || depth > 32) return false;
    if (isFreshKtx2Chain(node, depth)) return true;
    if (node.type === "ChainExpression") return isClosedKtx2LoaderReceiver(node.expression, depth + 1);
    if (node.type === "Identifier") return isClosedKtx2Local(binding(node));
    if (node.type === "CallExpression" && node.callee.type === "MemberExpression" &&
        !node.arguments.some(value => value.type === "SpreadElement") &&
        staticPropertyNames(node.callee)?.every(name => ktx2ChainMethods.has(name)))
      return isClosedKtx2LoaderReceiver(node.callee.object, depth + 1);
    return false;
  };
  const isKtx2LoaderInput = (call, argument, index) => index === 0 && call.type === "CallExpression" &&
    call.callee.type === "MemberExpression" && !call.arguments.some(value => value.type === "SpreadElement") &&
    call.arguments.length === 1 &&
    staticPropertyNames(call.callee)?.every(name => name === "detectSupport" || name === "detectSupportAsync") &&
    isClosedKtx2LoaderReceiver(call.callee.object) && Boolean(kind(argument) & RENDERER) &&
    closedConsumerValue(argument, WEBGPU);
  // Verified pinned lil-gui (lil-gui.module.min.js) stores `controller.object`
  // and passes `this = controller` to `.onChange`/`.onFinishChange`. Admit
  // `gui.add(passOrControls, literalScalarSetting, ...)` only when the GUI
  // instance, any child folders, and every controller chain remain confined
  // (no gui.controllers/children/onChange leaks, no controller capture, no
  // `this`/`super`/`arguments` in controller callbacks, and only primitive
  // scalar settings — never methods or renderer/canvas handles).
  const guiPassScalarSettings = new Set(["enabled", "needsSwap", "clear", "renderToScreen", "inverse",
    "clearAlpha", "clearDepth", "opacity", "strength", "radius", "threshold", "damp",
    "sampleLevel", "unbiased", "accumulate", "output", "width", "height",
    "kernelRadius", "minDistance", "maxDistance", "blendIntensity",
    "edgeGlow", "usePatternTexture", "edgeThickness", "edgeStrength", "downSampleRatio", "pulsePeriod",
    "enabled", "intensity", "goWild", "pixelSize", "normalEdgeStrength", "depthEdgeStrength"]);
  const guiRendererScalarSettings = new Set(["toneMappingExposure", "localClippingEnabled", "sortObjects",
    "autoClear", "autoClearColor", "autoClearDepth", "autoClearStencil"]);
  const guiControlsScalarSettings = new Set(["enabled", "autoRotate", "autoRotateSpeed", "enableDamping", "dampingFactor",
    "minDistance", "maxDistance", "minZoom", "maxZoom", "minPolarAngle", "maxPolarAngle", "minAzimuthAngle", "maxAzimuthAngle",
    "minTargetRadius", "maxTargetRadius", "enableZoom", "zoomSpeed", "zoomToCursor", "enableRotate", "rotateSpeed",
    "enablePan", "panSpeed", "keyPanSpeed", "keyRotateSpeed", "screenSpacePanning", "cursorStyle",
    "movementSpeed", "lookSpeed", "lookVertical", "autoForward", "heightSpeed", "heightCoef", "heightMin", "heightMax",
    "constrainVertical", "verticalMin", "verticalMax", "rollSpeed", "dragToLook",
    "noRotate", "noZoom", "noPan", "multiTouchRoll", "staticMoving", "dynamicDampingFactor", "pointerSpeed"]);
  const guiChainMethods = new Set(["title", "open", "close", "show", "hide", "openAnimated", "reset", "destroy"]);
  const guiControllerMethods = new Set(["name", "min", "max", "step", "decimals", "listen",
    "disable", "enable", "show", "hide", "options", "updateDisplay", "reset", "destroy", "onChange", "onFinishChange"]);
  const guiControllerSafeLoopMethods = new Set(["enable", "disable", "show", "hide", "updateDisplay", "reset", "listen"]);
  const guiPlainControllerCells = new WeakMap();
  const guiPlainControllerRoots = new WeakMap();
  const visitingGuiPlainController = new Set();
  const isClosedGuiCallback = (argument, zeroArg = false) => {
    if (!argument) return false;
    const named = argument.type === "Identifier";
    if (named && ast.sourceType !== "module") return false;
    const callback = named ? listenerTarget(argument) : localHelper({type: "CallExpression", callee: argument, arguments: []});
    if (!functions.has(callback?.type) || callback.id && !named ||
        callback.params.length > (zeroArg ? 0 : 1) || callback.params.some(p => p.type !== "Identifier") ||
        callback.async || callback.generator) return false;
    let closed = true;
    walk.full(callback.body, n => {
      if (n.type === "ThisExpression" || n.type === "Super" ||
          n.type === "Identifier" && n.name === "arguments") closed = false;
    });
    return closed;
  };
  const isPlainGuiAddOrigin = (expr, roots = null, depth = 0) => {
    if (!expr || depth > 32) return false;
    if (expr.type === "ChainExpression") return isPlainGuiAddOrigin(expr.expression, roots, depth + 1);
    if (expr.type !== "CallExpression" || expr.callee.type !== "MemberExpression" ||
        expr.arguments.some(v => v.type === "SpreadElement")) return false;
    const names = staticPropertyNames(expr.callee);
    if (names?.every(name => name === "add" || name === "addColor")) {
      const target = expr.arguments[0];
      return Boolean(target) && !(kind(target) & RESOURCE) &&
        collectGuiOrigin(expr.callee.object, roots ?? new Set());
    }
    if (names?.every(name => guiControllerMethods.has(name))) {
      if (names.some(name => name === "onChange" || name === "onFinishChange")) {
        if (expr.arguments.length !== 1 || !isClosedGuiCallback(expr.arguments[0])) return false;
      }
      return isPlainGuiAddOrigin(expr.callee.object, roots, depth + 1);
    }
    return false;
  };
  const isClosedGuiPlainControllerCell = cell => {
    if (guiPlainControllerCells.has(cell)) return guiPlainControllerCells.get(cell);
    if (visitingGuiPlainController.has(cell)) return false;
    visitingGuiPlainController.add(cell);
    const cellOrigins = origins.get(cell), roots = new Set();
    let ok = Boolean(cell.consumerVariable && cellOrigins?.length &&
      cellOrigins.every(v => isPlainGuiAddOrigin(v, roots)));
    if (ok) {
      for (const n of nodes) {
        if (n.type === "ExportNamedDeclaration" && !n.source &&
            (n.specifiers.some(spec => binding(spec.local) === cell) ||
              n.declaration?.type === "VariableDeclaration" && n.declaration.declarations.some(d => d.id.type === "Identifier" && binding(d.id) === cell)) ||
            n.type === "ExportDefaultDeclaration" && n.declaration?.type === "Identifier" && binding(n.declaration) === cell) {
          ok = false; break;
        }
        if (n.type !== "Identifier" || binding(n) !== cell) continue;
        const p = parents.get(n);
        if (p?.type === "VariableDeclarator" && p.id === n) continue;
        if (p?.type === "AssignmentExpression" && p.left === n && p.operator === "=" &&
            parents.get(p)?.type === "ExpressionStatement" && isPlainGuiAddOrigin(p.right, roots)) continue;
        if (p?.type === "MemberExpression" && p.object === n && !recordWrite(p)) {
          const callNode = parents.get(p);
          const names = staticPropertyNames(p);
          if (callNode?.type === "CallExpression" && callNode.callee === p &&
              !callNode.arguments.some(v => v.type === "SpreadElement") &&
              names?.every(name => guiControllerMethods.has(name))) {
            if (names.some(name => name === "onChange" || name === "onFinishChange") &&
                (callNode.arguments.length !== 1 || !isClosedGuiCallback(callNode.arguments[0]))) {
              ok = false; break;
            }
            if (isClosedGuiControllerChain(callNode)) continue;
          }
        }
        ok = false; break;
      }
    }
    visitingGuiPlainController.delete(cell);
    guiPlainControllerCells.set(cell, ok);
    guiPlainControllerRoots.set(cell, ok ? roots : new Set());
    return ok;
  };
  const isClosedGuiControllersForEach = memberNode => {
    if (recordWrite(memberNode) || !staticPropertyNames(memberNode)?.every(name => name === "controllers")) return false;
    const forEachMember = parents.get(memberNode);
    if (forEachMember?.type !== "MemberExpression" || forEachMember.object !== memberNode || recordWrite(forEachMember) ||
        !staticPropertyNames(forEachMember)?.every(name => name === "forEach")) return false;
    const forEachCall = parents.get(forEachMember);
    if (forEachCall?.type !== "CallExpression" || forEachCall.callee !== forEachMember ||
        forEachCall.arguments.length !== 1 || forEachCall.arguments[0].type === "SpreadElement") return false;
    const outer = parents.get(forEachCall);
    const discarded = outer?.type === "ExpressionStatement" && outer.expression === forEachCall ||
      outer?.type === "ArrowFunctionExpression" && outer.body === forEachCall;
    if (!discarded) return false;
    const cb = forEachCall.arguments[0];
    if ((cb.type !== "ArrowFunctionExpression" && cb.type !== "FunctionExpression") ||
        cb.id || cb.async || cb.generator || cb.params.length !== 1 || cb.params[0].type !== "Identifier") return false;
    const paramCell = binding(cb.params[0]);
    let safe = true;
    walk.full(cb.body, n => {
      if (!safe) return;
      if (n.type === "ThisExpression" || n.type === "Super" ||
          n.type === "Identifier" && n.name === "arguments") { safe = false; return; }
      if (n.type !== "Identifier" || binding(n) !== paramCell) return;
      const p = parents.get(n);
      if (p?.type !== "MemberExpression" || p.object !== n || recordWrite(p)) { safe = false; return; }
      const callNode = parents.get(p);
      const names = staticPropertyNames(p);
      if (callNode?.type !== "CallExpression" || callNode.callee !== p ||
          callNode.arguments.some(v => v.type === "SpreadElement") ||
          !names?.every(name => guiControllerSafeLoopMethods.has(name))) { safe = false; return; }
      const callParent = parents.get(callNode);
      if (!(callParent?.type === "ExpressionStatement" && callParent.expression === callNode ||
          cb.type === "ArrowFunctionExpression" && cb.body === callNode)) safe = false;
    });
    return safe;
  };
  const isClosedGuiControllerChain = (expr, depth = 0, allowPlainBinding = false) => {
    if (depth > 32) return false;
    const p = parents.get(expr);
    if (!p) return false;
    if (p.type === "ExpressionStatement" && p.expression === expr) return true;
    if (allowPlainBinding && p.type === "VariableDeclarator" && p.init === expr && p.id.type === "Identifier")
      return isClosedGuiPlainControllerCell(binding(p.id));
    if (allowPlainBinding && p.type === "AssignmentExpression" && p.right === expr && p.operator === "=" &&
        p.left.type === "Identifier" && parents.get(p)?.type === "ExpressionStatement")
      return isClosedGuiPlainControllerCell(binding(p.left));
    if (p.type === "ChainExpression" && p.expression === expr) return isClosedGuiControllerChain(p, depth + 1, allowPlainBinding);
    if (p.type === "MemberExpression" && p.object === expr && !recordWrite(p)) {
      const nextCall = parents.get(p);
      if (nextCall?.type !== "CallExpression" || nextCall.callee !== p ||
          nextCall.arguments.some(v => v.type === "SpreadElement")) return false;
      const names = staticPropertyNames(p);
      if (!names?.every(name => guiControllerMethods.has(name))) return false;
      if (names.some(name => name === "onChange" || name === "onFinishChange")) {
        if (nextCall.arguments.length !== 1 || !isClosedGuiCallback(nextCall.arguments[0])) return false;
      }
      return isClosedGuiControllerChain(nextCall, depth + 1, allowPlainBinding);
    }
    return false;
  };
  const guiSafeCtorOptions = new Set(["autoPlace", "width", "title", "injectStyles", "touchStyles", "container"]);
  const isClosedGuiConstructor = node => {
    if (node?.type !== "NewExpression" || node.arguments.some(v => v.type === "SpreadElement") ||
        !closedConsumerValue(node.callee, GUI_CTOR) || node.arguments.length > 1) return false;
    if (node.arguments.length === 0) return true;
    const opts = node.arguments[0];
    if (opts.type !== "ObjectExpression") return false;
    return opts.properties.every(prop => {
      if (prop.type !== "Property" || prop.kind !== "init" || prop.method) return false;
      const names = staticPropertyNames(prop);
      return names?.length === 1 && guiSafeCtorOptions.has(names[0]);
    });
  };
  const guiOriginCells = new WeakMap();
  const guiRootCells = new WeakMap();
  const guiUsesCells = new WeakMap();
  const visitingGuiOrigin = new Set();
  const visitingGuiUses = new Set();
  const collectGuiOrigin = (node, roots, depth = 0) => {
    if (!node || depth > 32) return false;
    if (node.type === "ChainExpression") return collectGuiOrigin(node.expression, roots, depth + 1);
    if (node.type === "NewExpression") return isClosedGuiConstructor(node);
    if (node.type === "Identifier") {
      const cell = binding(node);
      if (!isGuiOriginCell(cell)) return false;
      const cellRoots = guiRootCells.get(cell);
      if (cellRoots?.size) for (const r of cellRoots) roots.add(r);
      else roots.add(cell);
      return true;
    }
    if (node.type === "CallExpression" && node.callee.type === "MemberExpression" &&
        !node.arguments.some(v => v.type === "SpreadElement")) {
      const names = staticPropertyNames(node.callee);
      if (names?.every(name => guiChainMethods.has(name) || name === "addFolder"))
        return collectGuiOrigin(node.callee.object, roots, depth + 1);
    }
    return false;
  };
  const isGuiOriginCell = cell => {
    if (guiOriginCells.has(cell)) return guiOriginCells.get(cell);
    if (visitingGuiOrigin.has(cell)) return false;
    visitingGuiOrigin.add(cell);
    const cellOrigins = origins.get(cell), roots = new Set();
    const ok = Boolean(cell.consumerVariable && cellOrigins?.length &&
      cellOrigins.every(v => collectGuiOrigin(v, roots)));
    visitingGuiOrigin.delete(cell);
    guiOriginCells.set(cell, ok);
    guiRootCells.set(cell, ok ? roots : new Set());
    return ok;
  };
  const isClosedGuiUses = cell => {
    if (guiUsesCells.has(cell)) return guiUsesCells.get(cell);
    if (visitingGuiUses.has(cell)) return false;
    visitingGuiUses.add(cell);
    let closed = true;
    const isDiscardedOrSafeGuiChain = (callNode, depth = 0) => {
      if (depth > 32) return false;
      const p = parents.get(callNode);
      if (!p) return false;
      if (p.type === "ExpressionStatement" && p.expression === callNode) return true;
      if (p.type === "ChainExpression" && p.expression === callNode) return isDiscardedOrSafeGuiChain(p, depth + 1);
      if (p.type === "VariableDeclarator" && p.init === callNode && p.id.type === "Identifier")
        return isGuiOriginCell(binding(p.id)) && isClosedGuiUses(binding(p.id));
      if (p.type === "AssignmentExpression" && p.right === callNode && p.operator === "=" &&
          p.left.type === "Identifier" && parents.get(p)?.type === "ExpressionStatement")
        return isGuiOriginCell(binding(p.left)) && isClosedGuiUses(binding(p.left));
      if (p.type === "MemberExpression" && p.object === callNode && !recordWrite(p)) {
        const nextCall = parents.get(p);
        if (nextCall?.type !== "CallExpression" || nextCall.callee !== p ||
            nextCall.arguments.some(v => v.type === "SpreadElement")) return false;
        const nextNames = staticPropertyNames(p);
        if (nextNames?.every(name => name === "add" || name === "addColor")) {
          const plainTarget = Boolean(nextCall.arguments[0]) && !(kind(nextCall.arguments[0]) & RESOURCE);
          return isClosedGuiControllerChain(nextCall, 0, plainTarget);
        }
        if (nextNames?.every(name => guiChainMethods.has(name) || name === "addFolder"))
          return isDiscardedOrSafeGuiChain(nextCall, depth + 1);
        if (nextNames?.every(name => name === "onChange" || name === "onFinishChange") &&
            nextCall.arguments.length === 1 && isClosedGuiCallback(nextCall.arguments[0], true))
          return isDiscardedOrSafeGuiChain(nextCall, depth + 1);
      }
      return false;
    };
    for (const n of nodes) {
      if (n.type === "ExportNamedDeclaration" && !n.source &&
          (n.specifiers.some(spec => binding(spec.local) === cell) ||
            n.declaration?.type === "VariableDeclaration" && n.declaration.declarations.some(d => d.id.type === "Identifier" && binding(d.id) === cell)) ||
          n.type === "ExportDefaultDeclaration" && n.declaration?.type === "Identifier" && binding(n.declaration) === cell) {
        closed = false; break;
      }
      if (n.type !== "Identifier" || binding(n) !== cell) continue;
      const parent = parents.get(n);
      if (parent?.type === "VariableDeclarator" && parent.id === n) continue;
      if (parent?.type === "AssignmentExpression" && parent.left === n && parent.operator === "=" &&
          parents.get(parent)?.type === "ExpressionStatement" && collectGuiOrigin(parent.right, new Set())) continue;
      if (parent?.type === "MemberExpression" && parent.object === n && !recordWrite(parent)) {
        const callNode = parents.get(parent);
        const names = staticPropertyNames(parent);
        if (callNode?.type === "CallExpression" && callNode.callee === parent &&
            !callNode.arguments.some(v => v.type === "SpreadElement")) {
          if (names?.every(name => name === "add" || name === "addColor") &&
              isClosedGuiControllerChain(callNode, 0, Boolean(callNode.arguments[0]) && !(kind(callNode.arguments[0]) & RESOURCE))) continue;
          if (names?.every(name => guiChainMethods.has(name) || name === "addFolder") &&
              isDiscardedOrSafeGuiChain(callNode)) continue;
          if (names?.every(name => name === "onChange" || name === "onFinishChange") &&
              callNode.arguments.length === 1 && isClosedGuiCallback(callNode.arguments[0], true) &&
              isDiscardedOrSafeGuiChain(callNode)) continue;
        }
        if (isClosedGuiControllersForEach(parent)) continue;
      }
      closed = false; break;
    }
    visitingGuiUses.delete(cell);
    guiUsesCells.set(cell, closed);
    return closed;
  };
  const isClosedGuiLocal = cell => {
    if (!isGuiOriginCell(cell)) return false;
    const roots = guiRootCells.get(cell);
    return roots?.size ? [...roots].every(r => isClosedGuiUses(r)) : isClosedGuiUses(cell);
  };
  const isClosedGuiReceiver = (node, depth = 0) => {
    if (!node || depth > 32) return false;
    if (node.type === "ChainExpression") return isClosedGuiReceiver(node.expression, depth + 1);
    if (node.type === "NewExpression") return isClosedGuiConstructor(node);
    if (node.type === "Identifier") return isClosedGuiLocal(binding(node));
    if (node.type === "CallExpression" && node.callee.type === "MemberExpression" &&
        !node.arguments.some(v => v.type === "SpreadElement") &&
        staticPropertyNames(node.callee)?.every(name => guiChainMethods.has(name) || name === "addFolder"))
      return isClosedGuiReceiver(node.callee.object, depth + 1);
    return false;
  };
  const isGuiSettingInput = (call, argument, index) => {
    if (index !== 0 || call.type !== "CallExpression" || call.callee.type !== "MemberExpression" ||
        call.arguments.some(v => v.type === "SpreadElement") || call.arguments.length < 2) return false;
    if (!staticPropertyNames(call.callee)?.every(name => name === "add")) return false;
    const prop = call.arguments[1];
    if (prop?.type !== "Literal" || typeof prop.value !== "string") return false;
    const bits = kind(argument) & RESOURCE;
    if (inspectorCanvas && kind(call.callee.object) & INSPECTOR_GROUP) {
      // The unchained two-argument form binds a checkbox to OrbitControls.
      if (bits === CONTROLS && prop.value === "autoRotate")
        return !call.callee.computed && call.arguments.length === 2 && parents.get(call)?.type === "ExpressionStatement" &&
          closedConsumerValue(argument, CONTROLS) && closedConsumerValue(call.callee.object, INSPECTOR_GROUP);
      // Only the pinned numeric slider may retain the renderer to update exposure.
      if (bits !== RENDERER || prop.value !== "toneMappingExposure" || call.callee.computed ||
          call.arguments.length !== 4 || !call.arguments.slice(2).every(v => v.type === "Literal" && Number.isFinite(v.value)) ||
          !closedConsumerValue(argument, WEBGPU) || !closedConsumerValue(call.callee.object, INSPECTOR_GROUP)) return false;
      const member = parents.get(call);
      if (member?.type === "ExpressionStatement") return true;
      const label = parents.get(member);
      return member?.type === "MemberExpression" && member.object === call && !member.computed && member.property.name === "name" &&
        label?.type === "CallExpression" && label.callee === member && label.arguments.length === 1 &&
        label.arguments[0].type === "Literal" && typeof label.arguments[0].value === "string" &&
        parents.get(label)?.type === "ExpressionStatement";
    }
    const validTarget = bits === PASS && closedConsumerValue(argument, PASS) && guiPassScalarSettings.has(prop.value) ||
      bits === CONTROLS && closedConsumerValue(argument, CONTROLS) && guiControlsScalarSettings.has(prop.value) ||
      bits === RENDERER && closedConsumerValue(argument, RENDERER) && guiRendererScalarSettings.has(prop.value);
    return validTarget && isClosedGuiReceiver(call.callee.object) && isClosedGuiControllerChain(call);
  };
  // Direct read-only boolean backend-kind checks (`renderer.backend.isWebGLBackend`
  // or `renderer.backend.isWebGPUBackend`) on a pure direct WebGPURenderer instance
  // never expose, retain, mutate or invoke `renderer.backend`.
  const isDirectWebGPURenderer = (node, visiting = new Set(), depth = 0) => {
    if (!node || depth > 64) return false;
    const visit = value => isDirectWebGPURenderer(value, visiting, depth + 1);
    const field = recordField(node);
    if (field) return visit(field);
    if (node.type === "ChainExpression") return visit(node.expression);
    if (node.type === "SequenceExpression") return visit(node.expressions.at(-1));
    if (node.type === "ConditionalExpression" || node.type === "LogicalExpression")
      return visit(node.consequent ?? node.left) && visit(node.alternate ?? node.right);
    if (node.type === "NewExpression") {
      if (consumerContract) return closedConsumerValue(node.callee, WEBGPU);
      const ck = kind(node.callee);
      return Boolean(ck & WEBGPU) && !(ck & WEBGL);
    }
    if (node.type === "Identifier") {
      const cell = binding(node);
      if (!origins.has(cell) || visiting.has(cell)) return false;
      if (consumerContract && !cell.consumerVariable) return false;
      visiting.add(cell);
      const result = origins.get(cell).every(visit);
      visiting.delete(cell);
      return result;
    }
    if (node.type === "CallExpression" && closedHelpers.has(localHelper(node))) {
      const results = helperReturns.get(localHelper(node));
      return results.length > 0 && results.every(visit);
    }
    return false;
  };
  const isClosedWebGPUBackendFlag = node => {
    if (recordWrite(node) || !staticPropertyNames(node)?.every(name => name === "backend")) return false;
    if (!isDirectWebGPURenderer(node.object)) return false;
    const outer = parents.get(node);
    if (outer?.type !== "MemberExpression" || outer.object !== node || recordWrite(outer)) return false;
    if (!staticPropertyNames(outer)?.every(name => name === "isWebGLBackend" || name === "isWebGPUBackend")) return false;
    const grand = parents.get(outer);
    if (grand?.type === "CallExpression" && grand.callee === outer ||
        grand?.type === "TaggedTemplateExpression" && grand.tag === outer) return false;
    return true;
  };
  const usesInfoField = (node, fields) => {
    const unwrapChain = n => parents.get(n)?.type === "ChainExpression" && parents.get(n).expression === n ? parents.get(n) : n;
    const checkInfoRef = (ref, depth = 0) => {
      if (depth > 8) return true;
      const wrapped = unwrapChain(ref), p = parents.get(wrapped);
      if (!p) return false;
      if (p.type === "MemberExpression" && p.object === wrapped) {
        const outerNames = staticPropertyNames(p);
        return !outerNames || outerNames.some(name => fields.has(name));
      }
      if (p.type === "VariableDeclarator" && p.init === wrapped) {
        if (p.id.type === "ObjectPattern") {
          return p.id.properties.some(prop => prop.type === "RestElement" ||
            !(staticPropertyNames(prop)?.every(name => !fields.has(name))));
        }
        if (p.id.type === "Identifier") {
          const cell = binding(p.id);
          return nodes.some(n => n.type === "Identifier" && n !== p.id && binding(n) === cell && checkInfoRef(n, depth + 1));
        }
      }
      if (p.type === "AssignmentExpression" && p.right === wrapped && p.operator === "=") {
        if (p.left.type === "ObjectPattern") {
          return p.left.properties.some(prop => prop.type === "RestElement" ||
            !(staticPropertyNames(prop)?.every(name => !fields.has(name))));
        }
        if (p.left.type === "Identifier") {
          const cell = binding(p.left);
          return nodes.some(n => n.type === "Identifier" && n !== p.left && binding(n) === cell && checkInfoRef(n, depth + 1));
        }
      }
      return false;
    };
    return checkInfoRef(node);
  };
  const inspectorAttachment = node => node.type === "AssignmentExpression" && node.operator === "=" && node.left.type === "MemberExpression" &&
    staticPropertyNames(node.left)?.every(name => name === "inspector") && consumerContract?.inspectors &&
    closedConsumerValue(node.left.object, WEBGPU) && closedConsumerValue(node.right, INSPECTOR);
  const publicMethods = new Set([
    "init", "render", "renderAsync", "compile", "compileAsync", "compute", "computeAsync", "dispose",
    "setAnimationLoop", "setSize", "setPixelRatio", "setDrawingBufferSize", "getSize", "getPixelRatio",
    "getDrawingBufferSize", "getClearColor", "getClearAlpha", "setClearColor", "setClearAlpha", "clear",
    "clearColor", "clearDepth", "clearStencil", "setRenderTarget", "getRenderTarget", "getActiveCubeFace",
    "getActiveMipmapLevel", "setViewport", "getViewport", "setScissor", "getScissor", "setScissorTest",
    "getScissorTest", "setOpaqueSort", "setTransparentSort", "readRenderTargetPixelsAsync",
    "copyTextureToTexture", "copyFramebufferToTexture", "initRenderTarget", "hasFeature",
    "hasFeatureAsync", "hasInitialized", "getMaxAnisotropy", "clearAsync", "clearColorAsync",
    "clearDepthAsync", "clearStencilAsync", "getClearDepth", "setClearDepth", "getClearStencil",
    // getCanvasTarget() exposes the owned canvas through its domElement and
    // event callbacks. Keep it opaque until that carrier has its own proof.
    "setClearStencil", "getOutputRenderTarget", "setOutputRenderTarget",
    "getOutputBufferType", "getMRT", "setMRT", "writeRenderTargetPixelsAsync", "copyRenderTargetPixelsAsync",
    "waitForGPU", "getAnimationLoop", "getCurrentViewport",
  ]);
  // Native Renderer.resetState delegates to its WebGPU backend; the legacy
  // WebGL method exposes an actual GL state-cache boundary and must retain
  // that renderer. Do not discharge a mixed or unproved receiver by name.
  const nativeMethods = new Set(["resetState", "getColorBufferType", "compileComputeAsync", "getArrayBufferAsync",
    "copyStorageBufferToRenderTargetAsync", "resolveTimestampsAsync", "hasCompatibility", "isOccluded",
    "initTexture", "initTextureAsync"]);
  // WebGL initTexture can synchronously upload before the first draw. Its
  // callbacks and later draws must share that exact texture residency.
  const admittedRendererMethod = (receiver, name) => publicMethods.has(name) ||
    nativeMethods.has(name) && (name === "initTexture" || name === "initTextureAsync"
      ? isDirectWebGPURenderer(receiver) : closedConsumerValue(receiver, WEBGPU));
  const hasRenderer = nodes.some(node => node.type === "NewExpression" && kind(node) & RENDERER);
  const mayUseWebGL = !hasRenderer || nodes.some(node => node.type === "NewExpression" && kind(node.callee) & WEBGL);
  if (mayUseWebGL && indexUpload) report(indexUpload, "webgl-index-upload-callback");
  const nativeInfo = new Set(["programs"]);
  const renderInfo = new Set(["render", "reset", "update", "autoReset"]);
  // Adding draw hooks can change a fixed draw into a program requiring
  // asynchronous preparation. WebGL callers can observe the counters in
  // those hooks and again immediately after render() returns.
  const drawHook = mayUseWebGL && nodes.find(drawHookAssignment);
  const closedReturn = (node, visiting = new Set(), depth = 0) => {
    if (!node || depth > 64) return false;
    const visit = value => closedReturn(value, visiting, depth + 1);
    const field = recordField(node);
    if (field) return visit(field);
    if (node.type === "SequenceExpression") return visit(node.expressions.at(-1));
    if (node.type === "ChainExpression") return visit(node.expression);
    if (node.type === "ConditionalExpression" || node.type === "LogicalExpression")
      return visit(node.consequent ?? node.left) && visit(node.alternate ?? node.right);
    if (node.type === "Identifier") {
      const cell = binding(node);
      if (!origins.has(cell) || visiting.has(cell)) return false;
      visiting.add(cell);
      const result = origins.get(cell).every(visit);
      visiting.delete(cell); return result;
    }
    if (node.type === "CallExpression" && closedHelpers.has(localHelper(node))) {
      const results = helperReturns.get(localHelper(node));
      return results.length > 0 && results.every(visit);
    }
    if (node.type === "CallExpression" && node.callee.type === "MemberExpression" &&
        (staticPropertyNames(node.callee)?.every(name => ["setMRT", "init"].includes(name)) ||
          kind(node.callee.object) & CONTROLS && staticPropertyNames(node.callee)?.every(name => name === "lookAt") ||
          kind(node.callee.object) & GPGPU && staticPropertyNames(node.callee)?.every(name => name === "setDataType") ||
          kind(node.callee.object) & INSPECTOR && staticPropertyNames(node.callee)?.every(name => name === "setRenderer"))) return visit(node.callee.object);
    if (node.type === "NewExpression" && kind(node) & (RENDERER | CONTROLS | GPGPU | INSPECTOR | PIPELINE | PMREM | CUBE_CAMERA | QUAD_MESH)) return true;
    if (node.type === "MemberExpression" && staticPropertyNames(node)?.every(name => name === "domElement"))
      return visit(node.object);
    return closedDomValue(node);
  };
  // Resource taint intentionally follows init() Promises. Distinguish their
  // unawaited aliases from the renderer values obtained after awaiting them.
  // AwaitExpression is deliberately absent: another await would assimilate the
  // renderer again, potentially invoking an inherited then method.
  // These facts are fixed now; memoize shared alias subgraphs instead of
  // walking both copies of every conditional branch exponentially.
  const initPromiseOrigins = new WeakMap();
  const closedInitPromise = (node, visiting = new Set(), depth = 0) => {
    if (!node || depth > 64) return false;
    if (initPromiseOrigins.has(node)) return initPromiseOrigins.get(node);
    const result = resolveInitPromise(node, visiting, depth);
    initPromiseOrigins.set(node, result);
    return result;
  };
  const resolveInitPromise = (node, visiting, depth) => {
    const visit = value => closedInitPromise(value, visiting, depth + 1);
    const field = recordField(node);
    if (field) return visit(field);
    if (node.type === "SequenceExpression") return visit(node.expressions.at(-1));
    if (node.type === "ChainExpression") return visit(node.expression);
    if (node.type === "ConditionalExpression" || node.type === "LogicalExpression")
      return visit(node.consequent ?? node.left) && visit(node.alternate ?? node.right);
    if (node.type === "Identifier") {
      const cell = binding(node);
      if (!origins.has(cell) || visiting.has(cell)) return false;
      visiting.add(cell);
      const result = origins.get(cell).every(visit);
      visiting.delete(cell); return result;
    }
    if (node.type === "CallExpression") {
      const helper = localHelper(node);
      if (closedHelpers.has(helper) && !helper.async) {
        const results = helperReturns.get(helper);
        return results.length > 0 && results.every(visit);
      }
      return node.callee.type === "MemberExpression" && kind(node.callee.object) & RENDERER &&
        staticPropertyNames(node.callee)?.every(name => name === "init");
    }
    return false;
  };
  const replacedPromiseAll = (() => {
    for (const node of nodes) {
      if (node.type === "Identifier" && !binding(node).local) {
        const parent = parents.get(node);
        const nonRef = parent?.type === "MemberExpression" && parent.property === node && !parent.computed ||
          parent?.type === "Property" && parent.key === node && !parent.computed;
        if (!nonRef && ["eval", "Function", "Reflect"].includes(node.name)) return true;
        if (!nonRef && node.name === "Promise") {
          const safeUse = parent?.type === "NewExpression" && parent.callee === node ||
            parent?.type === "MemberExpression" && parent.object === node && !parent.computed &&
              staticPropertyNames(parent)?.every(name => ["all", "resolve", "reject", "race", "allSettled", "any"].includes(name)) &&
              !recordWrite(parent) && !recordWrite(node) &&
              parents.get(parent)?.type === "CallExpression" && parents.get(parent).callee === parent;
          if (!safeUse) return true;
        }
      }
      if (node.type === "MemberExpression") {
        const names = staticPropertyNames(node);
        if (names?.some(name => reflection.has(name))) return true;
        if ((!names || names.includes("assign")) && objectIntrinsic(node.object)) return true;
        if ((!names || names.includes("Promise")) && objectIntrinsic(node.object, new Set(), 0, true)) return true;
      }
      if (node.type === "ObjectPattern" && node.properties.some(property => {
        if (property.type !== "Property") return false;
        const names = staticPropertyNames(property);
        return !names || names.some(name => reflection.has(name) || name === "assign" || name === "Object" || name === "Promise" || name === "all");
      })) return true;
      const target = node.type === "AssignmentExpression" ? node.left :
        node.type === "UpdateExpression" || node.type === "UnaryExpression" && node.operator === "delete" ? node.argument :
        node.type === "ForInStatement" || node.type === "ForOfStatement" ? node.left : null;
      if (target?.type === "MemberExpression") {
        const names = staticPropertyNames(target);
        if (names?.some(name => name === "all" || name === "resolve" || name === "Promise" || name === "then" || name === "prototype" || name === "__proto__")) return true;
        if (!names && (target.object.type === "Identifier" && target.object.name === "Promise" && !binding(target.object).local ||
            objectIntrinsic(target.object, new Set(), 0, true))) return true;
      }
    }
    return false;
  })();
  // r186 resolves init() with the renderer. A local Inspector callback that
  // ignores that argument can consume the direct promise without publishing
  // it. Keep the ordinary resource checks on captures and the callback body.
  const inspectorInitThen = member => {
    if (!consumerContract?.inspectorCompute || replacedPromiseAll || member.computed || member.optional ||
        member.property.type !== "Identifier" || member.property.name !== "then") return false;
    const init = member.object, method = init.callee, call = parents.get(member);
    return init.type === "CallExpression" && !init.optional && init.arguments.length === 0 &&
      method.type === "MemberExpression" && !method.optional && !method.computed &&
      method.property.type === "Identifier" && method.property.name === "init" && isDirectWebGPURenderer(method.object) &&
      call?.type === "CallExpression" && call.callee === member && !call.optional && call.arguments.length === 1 &&
      parents.get(call)?.type === "ExpressionStatement" && isClosedGuiCallback(call.arguments[0], true);
  };
  const isDiscardedInitPromiseAllArray = node => {
    if (replacedPromiseAll || node.type !== "ArrayExpression" || node.elements.length === 0) return false;
    if (!node.elements.every(element => element && element.type !== "SpreadElement" && closedInitPromise(element))) return false;
    const call = parents.get(node);
    if (call?.type !== "CallExpression" || call.optional || call.arguments.length !== 1 || call.arguments[0] !== node) return false;
    const callee = call.callee;
    if (callee?.type !== "MemberExpression" || callee.optional || callee.computed ||
        callee.object.type !== "Identifier" || callee.object.name !== "Promise" || binding(callee.object).local ||
        callee.property.type !== "Identifier" || callee.property.name !== "all") return false;
    const awaitExpr = parents.get(call);
    if (awaitExpr?.type !== "AwaitExpression" || awaitExpr.argument !== call) return false;
    const stmt = parents.get(awaitExpr);
    return stmt?.type === "ExpressionStatement" && stmt.expression === awaitExpr;
  };
  for (const node of nodes) {
    // A retained component contract also depends on its inherited methods and
    // host methods. Keep reflective mutation/code generation outside this slice,
    // including in a different application module from the constructor call.
    // Object.assign can replace host methods just like defineProperty; selecting
    // that intrinsic helper is a boundary when an alias invokes it later. Pattern
    // reads can extract those helpers or native prototypes without producing a
    // MemberExpression, including nested and computed destructuring.
    if (consumerContract && (node.type === "MemberExpression" && !checkedPrototypes.has(node) &&
        staticPropertyNames(node)?.some(name => reflection.has(name)) ||
        node.type === "MemberExpression" && (!staticPropertyNames(node) || staticPropertyNames(node).includes("assign")) &&
          objectIntrinsic(node.object) ||
        node.type === "ObjectPattern" && node.properties.some(property => {
          if (property.type !== "Property") return false;
          const names = staticPropertyNames(property);
          return !names || names.some(name => reflection.has(name) || name === "assign" || name === "Object");
        }) ||
        node.type === "Identifier" && ["eval", "Function", "Reflect"].includes(node.name) && !binding(node).local))
      report(node, "controls-contract-reflection");
    if (consumerContract) {
      if (consumerContract.inspectorCompute && node.type === "Identifier" && binding(node).dynamicLighting) {
        const use = parents.get(node);
        if (use?.type !== "ImportSpecifier" &&
            !(use?.type === "NewExpression" && use.callee === node && installsLighting(parents.get(use))))
          report(node, "opaque-inspector-lighting-manager");
      }
      if (consumerContract.inspectorCompute && node.type === "Identifier" &&
          consumerContract.bindings.has(node.name) && binding(node).sunImport) {
        const use = parents.get(node);
        if (use?.type !== "ImportSpecifier" &&
            !(use?.type === "NewExpression" && use.callee === node && binding(node).sunImport === "SunLight") &&
            !(use?.type === "CallExpression" && use.callee.type === "MemberExpression" &&
              use.callee.object.type === "MemberExpression" && inspectorLightUse(use.callee.object)))
          report(node, "opaque-inspector-light-registration");
      }
      const write = node.type === "AssignmentExpression" ? node.left :
        node.type === "UpdateExpression" || node.type === "UnaryExpression" && node.operator === "delete" ? node.argument : null;
      if (write?.type === "MemberExpression") {
        const names = staticPropertyNames(write);
        if (names?.some(name => controlsHostMethods.has(name) || name === "focus" &&
            (kind(write.object) & (DOM | CANVAS) || objectIntrinsic(write.object, new Set(), 0, true))) ||
            !names && kind(write.object) & (DOM | CANVAS))
          report(node, "controls-host-method-mutation");
        if (kind(write.object) & CANVAS && !names?.every(name => ["width", "height", "id", "className", "tabIndex", "style"].includes(name)))
          report(node, "opaque-canvas-write");
      }
    }
    if (node.type === "CallExpression" || node.type === "NewExpression") {
      if (node.type === "NewExpression" && kind(node.callee) & VIDEO_FRAME_CTOR) usesVideoFrameTexture = true;
      if (!readsCanvasImage && kind(node.arguments[0]) & (CANVAS | DOM_QUERY)) {
        const {callee} = node;
        const names = callee.type === "Identifier" ? [callee.name] : canvasMethods(callee);
        if (names?.some(name => imageConsumers.has(name))) readsCanvasImage = true;
      }
      if (node.type === "NewExpression" && kind(node.callee) & CONSTRUCTOR) {
        const canvas = sourceOptionValue(node.arguments[0], "canvas");
        if (canvas === null || canvas &&
            !(canvas.type === "Literal" && canvas.value == null) && !closedDomValue(canvas))
          report(node, "opaque-canvas-input");
      }
      if (node.type === "NewExpression" && kind(node.callee) & CONTROL_CONSTRUCTORS) {
        const index = controlsCanvasIndex(node.callee), canvas = node.arguments[index];
        if (index < 0 || !closedConsumerValue(node.callee, CONTROL_CONSTRUCTORS) || node.arguments.some(value => value.type === "SpreadElement"))
          report(node, "unclosed-controls-constructor");
        if (canvas && !(canvas.type === "Literal" && canvas.value == null) && !closedDomValue(canvas))
          report(node, "opaque-controls-canvas-input");
      }
      if (node.type === "NewExpression" && kind(node.callee) & (COMPOSER_CTOR | PASS_CTOR) &&
          (!closedConsumerValue(node.callee, kind(node.callee) & COMPOSER_CTOR ? COMPOSER_CTOR : PASS_CTOR) ||
            node.arguments.some(value => value.type === "SpreadElement") ||
            kind(node.callee) & COMPOSER_CTOR && (!(kind(node.arguments[0]) & RENDERER) || !closedConsumerValue(node.arguments[0], WEBGL))))
        report(node, "unclosed-postprocessing-constructor");
      if (node.type === "NewExpression" && kind(node.callee) & GPGPU_CTOR &&
          (!closedConsumerValue(node.callee, GPGPU_CTOR) || node.arguments.some(value => value.type === "SpreadElement") ||
            !(kind(node.arguments[2]) & RENDERER) || !closedConsumerValue(node.arguments[2], WEBGL)))
        report(node, "unclosed-gpu-computation-constructor");
      if (node.type === "NewExpression" && kind(node.callee) & INSPECTOR_CTOR &&
          (!closedConsumerValue(node.callee, INSPECTOR_CTOR) || node.arguments.some(value => value.type === "SpreadElement")))
        report(node, "unclosed-inspector-constructor");
      if (node.type === "NewExpression" && kind(node.callee) & PIPELINE_CTOR &&
          (!closedConsumerValue(node.callee, PIPELINE_CTOR) || node.arguments.some(value => value.type === "SpreadElement") ||
            node.arguments.length < 1 || node.arguments.length > 2 || !closedConsumerValue(node.arguments[0], WEBGPU)))
        report(node, "unclosed-pipeline-constructor");
      if (node.type === "NewExpression" && kind(node.callee) & PMREM_CTOR &&
          (!closedConsumerValue(node.callee, PMREM_CTOR) || node.arguments.some(value => value.type === "SpreadElement") ||
            node.arguments.length !== 1 || !(kind(node.arguments[0]) & RENDERER) || !closedConsumerValue(node.arguments[0], RENDERER)))
        report(node, "unclosed-pmrem-constructor");
      if (node.type === "NewExpression" && kind(node.callee) & CUBE_CAMERA_CTOR &&
          (!closedConsumerValue(node.callee, CUBE_CAMERA_CTOR) || node.arguments.some(value => value.type === "SpreadElement") ||
            node.arguments.length !== 3))
        report(node, "unclosed-cube-camera-constructor");
      if (node.type === "NewExpression" && kind(node.callee) & QUAD_MESH_CTOR &&
          (!closedConsumerValue(node.callee, QUAD_MESH_CTOR) || node.arguments.some(value => value.type === "SpreadElement") ||
            node.arguments.length > 1))
        report(node, "unclosed-quad-mesh-constructor");
      if (node.type === "CallExpression" && node.callee.type === "MemberExpression" &&
          kind(node.callee.object) & RENDERER &&
          !staticPropertyNames(node.callee)?.every(name => admittedRendererMethod(node.callee.object, name)) &&
          !isEffectsCall(node) && !inspectorInitThen(node.callee))
        report(node, "opaque-renderer-method");
      if (node.type === "CallExpression" && node.callee.type === "MemberExpression") {
        // A scene transition can skip its full-screen pass at either endpoint.
        // DirectRenderPipeline.render(scene, camera) stays in the scene shader.
        const receiver = kind(node.callee.object);
        // An Inspector app can also compose a fullscreen quad with direct
        // scene draws. Preserve the same display transform on both paths.
        if (consumerContract?.inspectorCompute && receiver & QUAD_MESH && isQuadMeshInput(node, node.arguments[0], 0))
          drawsPipeline = true;
        if (receiver & (RENDERER | PIPELINE) &&
            staticPropertyNames(node.callee)?.some(name => name === "render" || name === "renderAsync")) {
          if (receiver & PIPELINE && node.arguments.length === 0) drawsPipeline = true;
          if (receiver & RENDERER && node.arguments.length >= 2 && closedConsumerValue(node.callee.object, WEBGPU))
            drawsScene = true;
        }
        if (kind(node.callee.object) & CONTROLS && (!closedConsumerValue(node.callee.object, CONTROLS) ||
            !staticPropertyNames(node.callee)?.every(name => controlsMethods.has(name)) && !closedControlsListener(node)))
          report(node, "opaque-controls-method");
        if (kind(node.callee.object) & (COMPOSER | PASS)) {
          const composer = !!(kind(node.callee.object) & COMPOSER), names = staticPropertyNames(node.callee);
          if (!closedConsumerValue(node.callee.object, composer ? COMPOSER : PASS) ||
              !names?.every(name => (composer ? composerMethods : passMethods).has(name)) ||
              composer && names.some(name => ["addPass", "insertPass", "removePass"].includes(name)) && !closedConsumerValue(node.arguments[0], PASS))
            report(node, "opaque-postprocessing-method");
        }
        if (kind(node.callee.object) & GPGPU && (!closedConsumerValue(node.callee.object, GPGPU) ||
            !staticPropertyNames(node.callee)?.every(name => computationMethods.has(name))))
          report(node, "opaque-gpu-computation-method");
        if (kind(node.callee.object) & PIPELINE && (!closedConsumerValue(node.callee.object, PIPELINE) ||
            !staticPropertyNames(node.callee)?.every(name => pipelineMethods.has(name))))
          report(node, "opaque-pipeline-method");
        if (kind(node.callee.object) & PMREM && (!closedConsumerValue(node.callee.object, PMREM) ||
            !staticPropertyNames(node.callee)?.every(name => pmremMethods.has(name))))
          report(node, "opaque-pmrem-method");
        if (kind(node.callee.object) & CUBE_CAMERA && (!closedConsumerValue(node.callee.object, CUBE_CAMERA) ||
            !staticPropertyNames(node.callee)?.every(name => cubeCameraMethods.has(name))))
          report(node, "opaque-cube-camera-method");
        if (kind(node.callee.object) & QUAD_MESH && (!closedConsumerValue(node.callee.object, QUAD_MESH) ||
            !staticPropertyNames(node.callee)?.every(name => quadMeshMethods.has(name))))
          report(node, "opaque-quad-mesh-method");
        if (kind(node.callee.object) & INSPECTOR) {
          const names = staticPropertyNames(node.callee);
          if (!closedConsumerValue(node.callee.object, INSPECTOR) || !names?.every(name => inspectorMethods.has(name)))
            report(node, "opaque-inspector-method");
          if (names?.some(name => name === "setRenderer") && (node.arguments.length !== 1 ||
              !(node.arguments[0]?.type === "Literal" && node.arguments[0].value === null) &&
              !closedConsumerValue(node.arguments[0], WEBGPU))) report(node, "opaque-inspector-renderer-input");
        }
        if (kind(node.callee.object) & CONTROLS && staticPropertyNames(node.callee)?.every(name => name === "connect")) {
          const canvas = node.arguments[0];
          if (canvas && !(canvas.type === "Literal" && canvas.value == null) && !closedDomValue(canvas))
            report(node, "opaque-controls-canvas-input");
        }
        if (kind(node.callee.object) & CONTROLS && staticPropertyNames(node.callee)?.every(name => name === "listenToKeyEvents")) {
          const target = node.arguments[0];
          const safeGlobal = target?.type === "Identifier" && !binding(target).local && (target.name === "window" || target.name === "globalThis");
          if (node.arguments.length !== 1 || node.arguments[0]?.type === "SpreadElement" ||
              unknownDomWrite || writtenMembers.has("addEventListener") ||
              !(closedDomValue(target) || safeGlobal))
            report(node, "opaque-controls-canvas-input");
        }
        // DOM event callbacks receive the canvas as this/event.target. They are
        // not closed merely because the canvas came from a verified controls.
        // Ordinary DOM child attachment on a verified container (e.g.
        // container.appendChild(...) where container is also OrbitControls' domElement)
        // never registers callbacks or touches native context state.
        if (consumerContract && kind(node.callee.object) & CANVAS && !isClosedDomAttachCall(node) && !isClosedDomRectQuery(node) && !isClosedCanvasEventListener(node)) report(node, "opaque-canvas-method");
      }
      if (hasRenderer && node.callee.type === "Identifier" && node.callee.name === "eval")
        report(node, "opaque-eval");
      for (const [index, argument] of node.arguments.entries()) {
        const value = kind(argument.type === "SpreadElement" ? argument.argument : argument);
        const helper = localHelper(node);
        if (value & RESOURCE && !isCanvasChildOperation(node, argument) && !isControlsCanvasInput(node, argument, index) && !isPassInput(node, argument, index) && !isComputationInput(node, argument, index) && !isInspectorInput(node, argument, index) && !isPipelineInput(node, argument, index) && !isPmremInput(node, argument, index) && !isCubeCameraInput(node, argument, index) &&
            !isCubeConversion(node, argument, index) && !isProbeInput(node, argument, index) && !isGridBake(node, argument, index) &&
            !isSplatSort(node, argument, index) && !isSceneAddonInput(node, argument, index) &&
            !isQuadMeshInput(node, argument, index) && !isSceneQuad(node, argument) && !isKtx2LoaderInput(node, argument, index) && !isGuiSettingInput(node, argument, index) &&
            !(helper && (!helper.async || closedHelpers.has(helper)) && index < helper.params.length))
          report(node, "opaque-call-argument");
      }
    } else if (node.type === "AssignmentExpression") {
      if (mayUseWebGL && node.left.type === "MemberExpression" && kind(node.left.object) & IMAGE_TEXTURE &&
          !(node.right.type === "Literal" && node.right.value === null) &&
          (staticPropertyNames(node.left)?.includes("onUpdate") ?? true))
        report(node, "webgl-image-upload-callback");
      // A div can expose the mounted canvas even though DOM is not itself
      // a renderer resource. A shadowed or foreign receiver must not take it.
      const flyStore = hasFlyControls && node.left.type === "MemberExpression" && (kind(node.right) & DOM) &&
        staticPropertyNames(node.left)?.includes("domElement");
      const flyHost = flyStore && flyContainer(node, parents.get(node));
      if (!flyHost && (flyStore || kind(node.right) & RESOURCE) &&
          (node.left.type !== "Identifier" || !binding(node.left).local) && !inspectorAttachment(node) && !isClosedRecordStore(node)) report(node, "external-store");
      if (node.left.type === "MemberExpression" && kind(node.left.object) & RENDERER &&
          staticPropertyNames(node.left)?.some(name => publicMethods.has(name) || nativeMethods.has(name)))
        report(node, "renderer-method-replacement");
      if (node.left.type === "MemberExpression" && kind(node.left.object) & ALL_CONSTRUCTORS)
        report(node, "renderer-constructor-mutation");
      if (!flyHost && node.left.type === "MemberExpression" && kind(node.left.object) & CONTROLS &&
          !staticPropertyNames(node.left)?.every(name => controlsSettings.has(name))) report(node, "controls-member-write");
      if (node.left.type === "MemberExpression" && kind(node.left.object) & (COMPOSER | PASS)) {
        const k = kind(node.left.object);
        if (!staticPropertyNames(node.left)?.every(name =>
            (!(k & COMPOSER) || composerSettings.has(name)) && (!(k & PASS) || passSettings.has(name))))
          report(node, "postprocessing-member-write");
      }
      if (node.left.type === "MemberExpression" && kind(node.left.object) & GPGPU &&
          !staticPropertyNames(node.left)?.every(name => computationSettings.has(name)))
        report(node, "gpu-computation-member-write");
      if (node.left.type === "MemberExpression" && kind(node.left.object) & INSPECTOR &&
          !staticPropertyNames(node.left)?.every(name => inspectorSettings.has(name))) report(node, "inspector-member-write");
      if (node.left.type === "MemberExpression" && kind(node.left.object) & PIPELINE &&
          (!closedConsumerValue(node.left.object, PIPELINE) || !staticPropertyNames(node.left)?.every(name => pipelineSettings.has(name))))
        report(node, "pipeline-member-write");
      if (node.left.type === "MemberExpression" && kind(node.left.object) & PMREM)
        report(node, "pmrem-member-write");
      if (node.left.type === "MemberExpression" && kind(node.left.object) & CUBE_CAMERA &&
          (!closedConsumerValue(node.left.object, CUBE_CAMERA) || !staticPropertyNames(node.left)?.every(name => cubeCameraSettings.has(name))))
        report(node, "cube-camera-member-write");
      if (node.left.type === "MemberExpression" && kind(node.left.object) & QUAD_MESH &&
          (!closedConsumerValue(node.left.object, QUAD_MESH) || !staticPropertyNames(node.left)?.every(name => quadMeshSettings.has(name))))
        report(node, "quad-mesh-member-write");
      if (consumerContract?.inspectors && node.left.type === "MemberExpression" && kind(node.left.object) & RENDERER &&
          staticPropertyNames(node.left)?.some(name => name === "inspector") && !inspectorAttachment(node))
        report(node, "unclosed-inspector-assignment");
    } else if ((node.type === "UpdateExpression" || node.type === "UnaryExpression" && node.operator === "delete") &&
        node.argument.type === "MemberExpression" && kind(node.argument.object) & (CONTROLS | COMPOSER | PASS | GPGPU | INSPECTOR | PIPELINE | PMREM | CUBE_CAMERA | QUAD_MESH)) {
      report(node, kind(node.argument.object) & CONTROLS ? "controls-member-write" :
        kind(node.argument.object) & GPGPU ? "gpu-computation-member-write" :
        kind(node.argument.object) & INSPECTOR ? "inspector-member-write" :
        kind(node.argument.object) & PIPELINE ? "pipeline-member-write" :
        kind(node.argument.object) & PMREM ? "pmrem-member-write" :
        kind(node.argument.object) & CUBE_CAMERA ? "cube-camera-member-write" :
        kind(node.argument.object) & QUAD_MESH ? "quad-mesh-member-write" : "postprocessing-member-write");
    } else if (node.type === "ReturnStatement" || node.type === "YieldExpression" || node.type === "ThrowStatement" ||
        node.type === "ArrowFunctionExpression" && node.body.type !== "BlockStatement") {
      const helper = node.type === "ArrowFunctionExpression" ? node : functionOf(node);
      const localReturn = (node.type === "ReturnStatement" || node.type === "ArrowFunctionExpression") &&
        closedHelpers.has(helper) && helperReturns.get(helper).every(value => closedReturn(value));
      if (kind(node.argument ?? node.body) & RESOURCE && !localReturn)
        report(node, node.type === "ThrowStatement" ? "thrown-resource" : "returned-resource");
    } else if (node.type === "AwaitExpression" && kind(node.argument) & RESOURCE) {
      // Await also performs Promise resolution. A raw renderer/canvas (including
      // a nested closure's capture) can expose itself to an inherited `then`.
      // Keep known init() Promise aliases, but not resource-valued calls such as
      // setMRT() or the renderer result of an earlier await.
      if (!closedInitPromise(node.argument))
        report(node, "awaited-resource");
    } else if (node.type === "AssignmentPattern" && kind(node.right) & RESOURCE) {
      report(node, "resource-default-value");
    } else if (node.type === "PropertyDefinition" && kind(node.value) & RESOURCE) {
      report(node, "resource-container");
    } else if (node.type === "TaggedTemplateExpression" && node.quasi.expressions.some(value => kind(value) & RESOURCE)) {
      report(node, "opaque-call-argument");
    } else if (consumerContract && node.type === "BinaryExpression" && node.operator === "instanceof" && kind(node.left) & RESOURCE &&
        !closedConsumerValue(node.right, kind(node.left) & CONTROLS ? CONTROL_CONSTRUCTORS : kind(node.left) & COMPOSER ? COMPOSER_CTOR : kind(node.left) & PASS ? PASS_CTOR : kind(node.left) & GPGPU ? GPGPU_CTOR : kind(node.left) & INSPECTOR ? INSPECTOR_CTOR : kind(node.left) & PIPELINE ? PIPELINE_CTOR : kind(node.left) & CUBE_CAMERA ? CUBE_CAMERA_CTOR : kind(node.left) & QUAD_MESH ? QUAD_MESH_CTOR : CONSTRUCTOR)) {
      report(node, "opaque-instance-check");
    } else if (node.type === "ExportNamedDeclaration") {
      if (node.source && node.specifiers.some(spec =>
        consumerContract?.reexports.has(`${node.source.value}\0${spec.local.name}`))) report(node, "exported-resource");
      if (node.declaration?.type === "VariableDeclaration") {
        for (const declaration of node.declaration.declarations)
          if ((kind(declaration.init) | kind(declaration.id)) & RESOURCE) report(node, "exported-resource");
      }
      for (const spec of node.specifiers)
        if (kind(spec.local) & RESOURCE) report(node, "exported-resource");
    } else if (node.type === "ExportDefaultDeclaration") {
      if (kind(node.declaration) & RESOURCE) report(node, "exported-resource");
    } else if (node.type === "ExportAllDeclaration") {
      report(node, "reexported-namespace");
    } else if (node.type === "MemberExpression" && kind(node.object) & RESOURCE) {
      const names = staticPropertyNames(node);
      if (!names) report(node, "unresolved-resource-member");
      else if (inspectorCanvas && kind(node.object) & RENDERER && names.some(name => !inspectorCanvas.has(name)) &&
          !inspectorLightUse(node) && !inspectorSizeQuery(node) && !inspectorTargetSelection(node) &&
          !inspectorCanvasState(node) && !inspectorInitThen(node) && !inspectorComputeStart(node))
        report(node, "unsupported-inspector-renderer-member");
      else if (kind(node.object) & INSPECTOR_GROUP && !inspectorFolderDisplay(node) &&
          !(parents.get(node)?.type === "CallExpression" && parents.get(node).callee === node &&
          (names.every(name => name === "add" || name === "addColor" || name === "addFolder") ||
            closesParameters(parents.get(node)) && closedConsumerValue(node.object, INSPECTOR_GROUP))))
        report(node, "opaque-inspector-parameters");
      // A detached method no longer has the receiver proved at the call site.
      else if (kind(node.object) & RENDERER && names.some(name => nativeMethods.has(name) ||
          inspectorCanvas && (name === "compute" || name === "compileAsync" || name === "setClearColor")) &&
          !(parents.get(node)?.type === "CallExpression" && parents.get(node).callee === node))
        report(node, "opaque-renderer-method");
      else if (kind(node.object) & RENDERER && (names.includes("setEffects") ||
          inspectorCanvas && names.includes("init")) && recordWrite(node))
        report(node, "renderer-method-replacement");
      else if (drawHook && names.includes("info") && kind(node.object) & RENDERER &&
          !isDirectWebGPURenderer(node.object) && usesInfoField(node, renderInfo))
        report(drawHook, "webgl-draw-hook-counters");
      else if (kind(node.object) & RENDERER && names.some(name => name === "inspector" && consumerContract?.inspectors
          ? !closedConsumerValue(node.object, WEBGPU) || recordWrite(node) && !inspectorAttachment(parents.get(node))
          : name === "backend" && isClosedWebGPUBackendFlag(node) ? false
          : name === "info" && !isDirectWebGPURenderer(node.object) && usesInfoField(node, nativeInfo) ? true
          : nativeState.has(name) || name.startsWith("_")))
        report(node, "native-renderer-state");
      else if (kind(node.object) & ALL_CONSTRUCTORS && names.some(name => name === "prototype"))
        report(node, "renderer-prototype-access");
      else if (kind(node.object) & CONTROLS && !names.every(name => controlsSettings.has(name) || controlsViews.has(name) ||
          parents.get(node)?.type === "CallExpression" && parents.get(node).callee === node &&
          (controlsMethods.has(name) || closedControlsListener(parents.get(node)))))
        report(node, "opaque-controls-member");
      else if (kind(node.object) & (COMPOSER | PASS)) {
        const k = kind(node.object);
        const isCall = parents.get(node)?.type === "CallExpression" && parents.get(node).callee === node;
        if (!names.every(name =>
            (!(k & COMPOSER) || composerViews.has(name) || isCall && composerMethods.has(name)) &&
            (!(k & PASS) || passSettings.has(name) || isCall && passMethods.has(name))))
          report(node, "opaque-postprocessing-member");
      }
      else if (kind(node.object) & GPGPU && !names.every(name => computationViews.has(name) ||
          computationMethods.has(name) && parents.get(node)?.type === "CallExpression" && parents.get(node).callee === node))
        report(node, "opaque-gpu-computation-member");
      else if (kind(node.object) & INSPECTOR && !inspectorPanelAttachment(node) && !names.every(name => inspectorViews.has(name) ||
          inspectorMethods.has(name) && parents.get(node)?.type === "CallExpression" && parents.get(node).callee === node))
        report(node, "opaque-inspector-member");
      else if (kind(node.object) & PIPELINE && (!closedConsumerValue(node.object, PIPELINE) ||
          recordWrite(node) && !names.every(name => pipelineSettings.has(name)) || !names.every(name => pipelineViews.has(name) ||
          pipelineMethods.has(name) && parents.get(node)?.type === "CallExpression" && parents.get(node).callee === node)))
        report(node, "opaque-pipeline-member");
      else if (kind(node.object) & PMREM && (!closedConsumerValue(node.object, PMREM) ||
          recordWrite(node) || !names.every(name =>
          pmremMethods.has(name) && parents.get(node)?.type === "CallExpression" && parents.get(node).callee === node)))
        report(node, "opaque-pmrem-member");
      else if (kind(node.object) & CUBE_CAMERA && (!closedConsumerValue(node.object, CUBE_CAMERA) ||
          recordWrite(node) && !names.every(name => cubeCameraSettings.has(name)) || !names.every(name => cubeCameraViews.has(name) ||
          cubeCameraMethods.has(name) && parents.get(node)?.type === "CallExpression" && parents.get(node).callee === node)))
        report(node, "opaque-cube-camera-member");
      else if (kind(node.object) & QUAD_MESH && (!closedConsumerValue(node.object, QUAD_MESH) ||
          recordWrite(node) && !names.every(name => quadMeshSettings.has(name)) || !names.every(name => quadMeshViews.has(name) ||
          quadMeshMethods.has(name) && parents.get(node)?.type === "CallExpression" && parents.get(node).callee === node)))
        report(node, "opaque-quad-mesh-member");
    } else if (node.type === "VariableDeclarator" && node.id.type !== "Identifier" && kind(node.init) & RESOURCE) {
      if (!(node.id.type === "ObjectPattern" && node.id.properties.every(property =>
          property.type === "Property" && property.value.type === "Identifier" &&
          staticPropertyNames(property)?.every(name => name === "domElement" || ctorKind(name)))))
        report(node, "destructured-resource");
    } else if (node.type === "Property" && kind(node.value) & RESOURCE && parents.get(node)?.type !== "ObjectPattern") {
      // Closed record fields retain the normal escape checks at each read.
      // A literal constructor's local canvas is another declared renderer input.
      const object = parents.get(node), owner = parents.get(object);
      if (!recordOf(object) && !(node.kind === "init" && staticPropertyNames(node)?.every(name => name === "canvas") &&
          kind(node.value) & CANVAS && owner?.type === "NewExpression" &&
          owner.arguments[0] === object && kind(owner.callee) & CONSTRUCTOR)) report(node, "resource-container");
    } else if (node.type === "ArrayExpression") {
      if (node.elements.some(element => kind(element?.argument ?? element) & RESOURCE) && !isEffectsArray(node) && !isDiscardedInitPromiseAllArray(node)) report(node, "resource-container");
    } else if (node.type === "SpreadElement" && kind(node.argument) & RESOURCE) report(node, "resource-container");
    else if (classes.has(node.type) && kind(node.superClass) & ALL_CONSTRUCTORS) report(node, "renderer-subclass");
  }
  return {
    escapes,
    readsCanvasImage,
    usesVideoFrameTexture,
    mixedPipelineOutput: drawsScene && drawsPipeline,
    isGpuComputationTextureCall(node) {
      return node?.type === "MemberExpression" && staticPropertyNames(node)?.every(name => name === "createTexture") &&
        closedConsumerValue(node.object, GPGPU);
    },
    constructorName(node) {
      const value = kind(node) & CONSTRUCTOR;
      return value === WEBGL ? "WebGLRenderer" : value === WEBGPU ? "WebGPURenderer" : null;
    },
  };
}

/**
 * Verifies that a node is strictly an import.meta.url property access:
 * noncomputed .url or computed literal ['url'] / [`url`].
 * Strictly rejects new.target.url, variable computed keys like import.meta[url], etc.
 * @param {any} node
 * @returns {boolean}
 */
function isImportMetaUrl(node) {
  if (!node || node.type !== "MemberExpression") return false;

  const obj = node.object;
  if (!obj || obj.type !== "MetaProperty") return false;
  if (!obj.meta || obj.meta.name !== "import") return false;
  if (!obj.property || obj.property.name !== "meta") return false;

  if (!node.computed) {
    return Boolean(
      node.property && node.property.type === "Identifier" && node.property.name === "url",
    );
  } else {
    if (!node.property) return false;
    if (node.property.type === "Literal") {
      return node.property.value === "url";
    }
    if (
      node.property.type === "TemplateLiteral" &&
      node.property.expressions.length === 0 &&
      node.property.quasis.length > 0
    ) {
      const val = node.property.quasis.map((q) => q.value.cooked ?? q.value.raw).join("");
      return val === "url";
    }
    return false;
  }
}

/** Parse once with the same error coordinates for graph analysis and emission. */
export function parseModuleSource(code, moduleUrl, offsets = {}, locations = true, onComment = null) {
  try {
    return acorn.parse(code, {
      ecmaVersion: "latest",
      sourceType: "module",
      locations,
      onComment,
    });
  } catch (err) {
    const span = err.loc
      ? {
          start: {
            line: err.loc.line + (offsets.lineOffset || 0),
            column:
              err.loc.line === 1 ? err.loc.column + (offsets.columnOffset || 0) : err.loc.column,
            offset: (err.pos || 0) + (offsets.charOffset || 0),
          },
          end: {
            line: err.loc.line + (offsets.lineOffset || 0),
            column:
              (err.loc.line === 1 ? err.loc.column + (offsets.columnOffset || 0) : err.loc.column) +
              1,
            offset: (err.pos || 0) + (offsets.charOffset || 0) + 1,
          },
        }
      : null;
    throw new IngestionParseError(
      `Failed to parse module "${moduleUrl}": ${err.message}`,
      moduleUrl,
      span,
    );
  }
}

/** Discover files resolved against this module by the unshadowed URL constructor. */
export function moduleUrlAsset(node, ancestors, classifyImport, offsets = {}) {
  if (node.callee.type !== "Identifier" || node.callee.name !== "URL" ||
      node.arguments.length !== 2 || !isImportMetaUrl(node.arguments[1]) ||
      isIdentifierShadowedAtAncestors("URL", ancestors)) return null;
  const argument = node.arguments[0];
  const classified = classifyImport(argument);
  const candidates = classified.classification === "literal" ? [classified.specifier] : classified.candidates ?? [];
  const assets = candidates.filter(specifier => {
    const path = specifier.split(/[?#]/)[0];
    return !path.endsWith("/") && path !== "." && path !== "..";
  });
  if (!assets.length) return null;
  const span = toSourceSpan(node, offsets);
  return {
    classification: classified.classification,
    specifier: classified.specifier,
    ...(classified.classification === "finite_set" ? {candidates: assets} : {}),
    argument_span: toSourceSpan(argument, offsets),
    source_span: span,
    sourceSpan: span,
  };
}

/**
 * Analyzes ES module source code using Acorn.
 *
 * @param {string} code - JavaScript module source
 * @param {string} moduleUrl - Canonical URL of the module
 * @param {Object} [offsets] - Line/column offsets for inline scripts
 * @returns {Object} Structured module AST analysis
 */
export function analyzeModuleAst(code, moduleUrl, offsets = {}, consumerContract = null, resolveImportedString = null) {
  const ast = parseModuleSource(code, moduleUrl, offsets);

  const staticImports = [];
  const staticExports = [];
  const dynamicImports = [];
  const assetReferences = [];
  const classDeclarations = [];
  const prototypeWrites = [];
  const rendererConstructionSites = [];
  const escapes = [];
  let hasNativeContextAccess = false;
  let hasOpaqueGLEscapes = false;
  let hasUnresolvedContextAccess = false;

  // Track declarations and mutations for live bindings analysis
  const topLevelDeclarations = new Map(); // name -> kind ('const' | 'let' | 'var' | 'function' | 'class')
  const mutatedIdentifiers = new Set();
  const exportedBindingNames = new Set();
  let hasTopLevelSideEffects = false;

  // Process top-level body statements
  for (const node of ast.body) {
    switch (node.type) {
      case "ImportDeclaration": {
        const specifier = node.source.value;
        const importedBindings = [];
        for (const spec of node.specifiers) {
          if (spec.type === "ImportDefaultSpecifier") {
            importedBindings.push({
              local: spec.local.name,
              imported: "default",
              type: "default",
            });
            topLevelDeclarations.set(spec.local.name, "import");
          } else if (spec.type === "ImportNamespaceSpecifier") {
            importedBindings.push({
              local: spec.local.name,
              imported: "*",
              type: "namespace",
            });
            topLevelDeclarations.set(spec.local.name, "import");
          } else if (spec.type === "ImportSpecifier") {
            importedBindings.push({
              local: spec.local.name,
              imported: spec.imported.name,
              type: "named",
            });
            topLevelDeclarations.set(spec.local.name, "import");
          }
        }
        const span = toSourceSpan(node, offsets);
        staticImports.push({
          specifier,
          module_type: classifyImportType(node),
          import_attributes: Object.fromEntries((node.attributes ?? []).map((a) =>
            [a.key.name ?? a.key.value, a.value.value])),
          source_span: span,
          sourceSpan: span,
          imported_bindings: importedBindings,
        });
        break;
      }

      case "ExportNamedDeclaration": {
        const reexportSpecifier = node.source ? node.source.value : null;
        const specifiers = [];
        if (node.specifiers && node.specifiers.length > 0) {
          for (const spec of node.specifiers) {
            specifiers.push({
              local: spec.local.name,
              exported: spec.exported.name,
            });
            exportedBindingNames.add(spec.local.name);
          }
        }
        if (node.declaration) {
          const decl = node.declaration;
          if (decl.type === "VariableDeclaration") {
            for (const d of decl.declarations) {
              for (const name of collectPatternIdentifiers(d.id)) {
                topLevelDeclarations.set(name, decl.kind);
                exportedBindingNames.add(name);
                specifiers.push({ local: name, exported: name });
              }
            }
          } else if (decl.type === "FunctionDeclaration" && decl.id) {
            topLevelDeclarations.set(decl.id.name, "function");
            exportedBindingNames.add(decl.id.name);
            specifiers.push({ local: decl.id.name, exported: decl.id.name });
          } else if (decl.type === "ClassDeclaration" && decl.id) {
            topLevelDeclarations.set(decl.id.name, "class");
            exportedBindingNames.add(decl.id.name);
            specifiers.push({ local: decl.id.name, exported: decl.id.name });
          }
        }
        const span = toSourceSpan(node, offsets);
        staticExports.push({
          type: "named",
          specifier: reexportSpecifier,
          ...(node.source ? {module_type: classifyImportType(node)} : {}),
          specifiers,
          source_span: span,
          sourceSpan: span,
        });
        break;
      }

      case "ExportDefaultDeclaration": {
        let localName = null;
        if (node.declaration) {
          if (node.declaration.id && node.declaration.id.name) {
            localName = node.declaration.id.name;
            topLevelDeclarations.set(
              localName,
              node.declaration.type === "FunctionDeclaration" ? "function" : "class",
            );
          }
        }
        const span = toSourceSpan(node, offsets);
        staticExports.push({
          type: "default",
          local_name: localName,
          localName,
          source_span: span,
          sourceSpan: span,
        });
        break;
      }

      case "ExportAllDeclaration": {
        const span = toSourceSpan(node, offsets);
        staticExports.push({
          type: "all",
          specifier: node.source.value,
          module_type: classifyImportType(node),
          exported: node.exported ? node.exported.name : null,
          source_span: span,
          sourceSpan: span,
        });
        break;
      }

      case "VariableDeclaration": {
        for (const d of node.declarations) {
          for (const name of collectPatternIdentifiers(d.id)) {
            topLevelDeclarations.set(name, node.kind);
          }
        }
        break;
      }

      case "FunctionDeclaration": {
        if (node.id) {
          topLevelDeclarations.set(node.id.name, "function");
        }
        break;
      }

      case "ClassDeclaration": {
        if (node.id) {
          topLevelDeclarations.set(node.id.name, "class");
        }
        break;
      }

      default:
        // Top level statements like call expressions, conditionals, etc. constitute side effects
        hasTopLevelSideEffects = true;
        break;
    }
  }

  // Traverse AST with walk to discover:
  // 1. Dynamic imports (ImportExpression)
  // 2. Mutations to top-level identifiers (AssignmentExpression, UpdateExpression)
  // 3. Classes and prototype writes
  // 4. new URL(..., import.meta.url) asset patterns
  // 5. Renderer construction sites and WebGL escapes
  const classifyImport = createDynamicImportClassifier(ast, resolveImportedString);
  const inspectorImports = verifiedInspectorExtensionImports(code, ast);
  const rendererResources = analyzeRendererResourceEscapes(ast, offsets, consumerContract, classifyImport);
  // Reuse the emitter's shape and scope proofs on this parse. Object identities,
  // live methods, numeric storage and aliases still need the synchronous guards.
  const updateCandidates = [], updateRefusals = [], bindings = numericLoopScopeBindings();
  const rotations = code.includes("rotation"), matrices = code.includes("getMatrixAt") && code.includes("setMatrixAt");
  let constructsBundleGroup = false;
  const bundleConstructors = consumerContract?.inspectorUI && new Set(staticImports.flatMap(edge =>
    edge.imported_bindings.filter(binding => binding.imported === 'BundleGroup').map(binding => binding.local)));
  function inspectUpdateLoop(node, ancestors) {
    const refuse = (kind, {reason, node:site}) => {
      const {start, end} = toSourceSpan(site, offsets);
      updateRefusals.push({kind, module:moduleUrl, reason, line:start.line, column:start.column,
        start:start.offset, end:end.offset, loop_start:toSourceSpan(node, offsets).start.offset});
    };
    const euler = rotations && eulerUpdateCandidate(node, ancestors, bindings, hit => refuse("euler", hit));
    const matrix = !euler && matrices && instancedMatrixCandidate(node, ancestors, bindings, hit => refuse("instanced-matrix", hit));
    if (!euler && !matrix) return;
    const {start, end} = toSourceSpan(node, offsets);
    const candidate = euler || matrix;
    const writes = [];
    if (euler) {
      for (const axis of euler.axes) writes.push("rotation." + axis);
      writes.push("quaternion");
    } else if (matrix.mode === "translation") {
      const [mesh, object] = matrix.captures;
      for (const field of ["position", "quaternion", "rotation", "scale", "matrix.elements", "matrixWorldNeedsUpdate"])
        writes.push(object + "." + field);
      writes.push(mesh + ".instanceMatrix.array");
      if (matrix.tint) writes.push(matrix.tint[5] + ".r", matrix.tint[5] + ".g", matrix.tint[5] + ".b", mesh + ".instanceColor.array");
    } else {
      const [mesh, , rotation, scratch] = matrix.captures;
      if (matrix.mode === "euler") writes.push(rotation + ".elements");
      writes.push(scratch + ".elements", mesh + (matrix.mode === "indexed" ? "._matricesTexture" : ".instanceMatrix.array"));
    }
    updateCandidates.push({
      kind: euler ? "euler" : "instanced-matrix", module: moduleUrl,
      ...(matrix ? {mode: matrix.mode} : {}),
      line: start.line, column: start.column, start: start.offset, end: end.offset,
      inputs: candidate.captures.concat(candidate.tint ?? []).filter(name => name !== null), writes,
      fallback: euler ? EULER_FALLBACK : instancedMatrixFallback(matrix.mode),
    });
  }
  walk.ancestor(ast, {
    ForStatement: inspectUpdateLoop,
    ForOfStatement: inspectUpdateLoop,
    ImportExpression(node) {
      const classified = inspectorImports.get(node.start) ?? classifyImport(node.source);
      const span = toSourceSpan(node, offsets);
      dynamicImports.push({
        ...classified,
        module_type: classifyImportType(node),
        unresolved: classified.classification === "nonliteral" || classified.runtime_fallback === true,
        source_span: span,
        sourceSpan: span,
      });
    },

    AssignmentExpression(node) {
      if (node.left.type === "Identifier") {
        mutatedIdentifiers.add(node.left.name);
      } else if (
        node.left.type === "MemberExpression" &&
        node.left.object.type === "MemberExpression" &&
        node.left.object.property.name === "prototype" &&
        node.left.object.object.type === "Identifier"
      ) {
        const className = node.left.object.object.name;
        const propName =
          node.left.property.name ||
          (node.left.property.value ? String(node.left.property.value) : null);
        const span = toSourceSpan(node, offsets);
        prototypeWrites.push({
          class_name: className,
          className,
          property_name: propName,
          propertyName: propName,
          source_span: span,
          sourceSpan: span,
        });
      }
    },

    UpdateExpression(node) {
      if (node.argument.type === "Identifier") {
        mutatedIdentifiers.add(node.argument.name);
      }
    },

    ClassDeclaration(node) {
      const className = node.id ? node.id.name : null;
      const superClass =
        node.superClass && node.superClass.type === "Identifier" ? node.superClass.name : null;
      const methods = [];
      if (node.body && node.body.body) {
        for (const item of node.body.body) {
          if (item.type === "MethodDefinition" && item.key && item.key.name) {
            methods.push(item.key.name);
          }
        }
      }
      const span = toSourceSpan(node, offsets);
      classDeclarations.push({
        name: className,
        super_class: superClass,
        superClass,
        methods,
        source_span: span,
        sourceSpan: span,
      });
    },

    NewExpression(node, ancestors) {
      const asset = moduleUrlAsset(node, ancestors, classifyImport, offsets);
      if (asset) assetReferences.push(asset);

      // 2. Check for Renderer construction: new THREE.WebGLRenderer, new WebGPURenderer, etc.
      let constructorName = rendererResources.constructorName(node.callee);
      if (!constructorName && node.callee.type === "Identifier") {
        constructorName = node.callee.name;
      } else if (!constructorName) {
        const names = staticPropertyNames(node.callee);
        if (names?.length === 1) constructorName = names[0];
      }
      if (bundleConstructors && (constructorName === 'BundleGroup' ||
          node.callee.type === 'Identifier' && bundleConstructors.has(node.callee.name)))
        constructsBundleGroup = true;

      if (
        [
          "WebGLRenderer",
          "WebGPURenderer",
          "CSS2DRenderer",
          "CSS3DRenderer",
          "SVGRenderer",
        ].includes(constructorName)
      ) {
        const forceValue = sourceOptionValue(node.arguments[0], "forceWebGL");
        const forceWebGLUnresolved = forceValue === null ||
          (forceValue !== undefined && forceValue.type !== "Literal");
        const forceWebGL = forceWebGLUnresolved ? "unresolved" :
          forceValue === undefined ? false : Boolean(forceValue.value);
        const canvasValue = sourceOptionValue(node.arguments[0], "canvas");
        const canvasOption = canvasValue?.type === "Literal" ? String(canvasValue.value) :
          canvasValue?.type === "Identifier" ? canvasValue.name : null;

        const span = toSourceSpan(node, offsets);
        rendererConstructionSites.push({
          constructor_name: constructorName,
          constructorName,
          force_webgl: forceWebGL,
          forceWebGL,
          has_force_webgl: forceWebGL,
          hasForceWebGL: forceWebGL,
          force_webgl_unresolved: forceWebGLUnresolved,
          forceWebGLUnresolved,
          canvas_option: canvasOption,
          canvasOption,
          source_span: span,
          sourceSpan: span,
        });
      }
    },

    MemberExpression(node, ancestors) {
      // A borrowed accessor still exposes a native handle: e.g.
      // const get = renderer['getContext']; get.call(renderer).
      // Direct calls are classified below with their actual context arguments.
      const parent = ancestors.at(-2);
      if (parent?.type === "CallExpression" && parent.callee === node) return;
      const names = staticPropertyNames(node);
      if (!names) return;
      if (names.includes("getContext")) {
        hasNativeContextAccess = true;
        hasUnresolvedContextAccess = true;
        const span = toSourceSpan(node, offsets);
        escapes.push({type: "unresolved_native_context_access", classification: "accessor",
          unresolved: true, source_span: span, sourceSpan: span});
      }
      // The verified addon declares a public texture factory, not a GL method.
      // This marker is supplied only after its complete source/dependency proof.
      const sourceTextureFactory = consumerContract?.sourceConsumer === "gpu-computation" &&
        node.object.type === "ThisExpression" && names.length === 1 && names[0] === "createTexture" &&
        parent?.type === "AssignmentExpression" && parent.left === node && parent.operator === "=" &&
        parent.right.type === "FunctionExpression";
      for (const name of names) if (OPAQUE_GL_METHODS.has(name) && !sourceTextureFactory) {
        hasOpaqueGLEscapes = true;
        escapes.push({type: "opaque_gl_method_access", method: name,
          source_span: toSourceSpan(node, offsets)});
      }
    },

    CallExpression(node) {
      const names = staticPropertyNames(node.callee);
      if (!names) return;
      if (names.includes("getContext")) {
        const contexts = extractFiniteStringCandidates(node.arguments[0]);
        const span = toSourceSpan(node, offsets);
        if (!contexts) {
          hasNativeContextAccess = true;
          hasUnresolvedContextAccess = true;
          escapes.push({
            type: "unresolved_native_context_access", classification: "nonliteral",
            unresolved: true, source_span: span, sourceSpan: span,
          });
        } else for (const ctxType of contexts) {
          // A finite choice of 2D contexts is still provably non-native. Any
          // native alternative keeps the whole application on its exact route.
          if (ctxType === "2d" || ctxType === "bitmaprenderer") continue;
          hasNativeContextAccess = true;
          const webgl = ctxType.includes("webgl");
          if (webgl) hasOpaqueGLEscapes = true;
          escapes.push({
            type: webgl ? "webgl_context_acquisition" : "native_context_acquisition",
            context_type: ctxType, contextType: ctxType,
            source_span: span, sourceSpan: span,
          });
        }
      }

      for (const name of names) if (OPAQUE_GL_METHODS.has(name) && !rendererResources.isGpuComputationTextureCall(node.callee)) {
        hasOpaqueGLEscapes = true;
        escapes.push({type: "opaque_gl_method_call", method: name,
          source_span: toSourceSpan(node, offsets)});
      }
    },
  });

  if (rendererResources.escapes.length) {
    hasOpaqueGLEscapes = true;
    escapes.push(...rendererResources.escapes);
  }

  // Calculate live bindings:
  // Any exported binding whose declaration is 'let' or 'var', or that is mutated anywhere in the module
  const mutableExportedBindings = [];
  for (const name of exportedBindingNames) {
    const kind = topLevelDeclarations.get(name);
    const isMutated = mutatedIdentifiers.has(name);
    if (kind === "let" || kind === "var" || isMutated) {
      mutableExportedBindings.push(name);
    }
  }

  const routingFacts = {
    ...(constructsBundleGroup ? {constructsBundleGroup} : {}),
    ...(rendererResources.readsCanvasImage ? {readsCanvasImage: true} : {}),
    ...(rendererResources.mixedPipelineOutput ? {mixedPipelineOutput: true} : {}),
    ...(rendererResources.usesVideoFrameTexture ? {usesVideoFrameTexture: true} : {}),
    has_opaque_gl_escapes: hasOpaqueGLEscapes,
    has_native_context_access: hasNativeContextAccess,
    has_unresolved_context_access: hasUnresolvedContextAccess,
    hasOpaqueGLEscapes,
    hasNativeContextAccess,
    hasUnresolvedContextAccess,
    renderer_construction_sites: rendererConstructionSites,
    rendererConstructionSites,
    escapes,
  };

  return {
    staticImports,
    updateCandidates,
    updateRefusals,
    staticExports,
    dynamicImports,
    assetReferences,
    asset_references: assetReferences,
    classDeclarations,
    prototypeWrites,
    rendererConstructionSites,
    renderer_construction_sites: rendererConstructionSites,
    routingFacts,
    routing_facts: routingFacts,
    hasTopLevelSideEffects,
    hasLiveBindings: mutableExportedBindings.length > 0,
    mutableExportedBindings,
  };
}
