/**
 * Fail-closed AST startup-boundary classifier (Plan §3.4, §4.8; Bead 6mv.5).
 *
 * Classifies an ES module (or extracted HTML module scripts) into one of:
 *   - "no-gpu-startup"        : No Three.js WebGL/WebGPU renderer construction detected.
 *   - "source-async-boundary" : Source already owns an async boundary (`init()`, `renderAsync()`,
 *                               `compileAsync()`, `computeAsync()`, `loadAsync()`, or TLA) and
 *                               has no disqualifying synchronous canvas/GL/activation blocker.
 *   - "pre-entry-bootstrap"   : Synchronous WebGL-authored startup whose observable behavior admits
 *                               either a pre-entry bootstrap or bounded deferred renders with
 *                               per-use snapshots (no sync canvas/GL reads, no top-level
 *                               activation dependence, no dynamic code).
 *   - "exact-route-required"  : Fail-closed exact compatible route from construction (parse error,
 *                               dynamic code, sync canvas/GL readback, top-level activation call,
 *                               or first-frame sync observation before readiness).
 */

import * as acorn from 'acorn';
import * as walk from 'acorn-walk';

// Encoders with asynchronous delivery can still take their snapshot at
// invocation. The application builder needs this contract before substitution.
const CANVAS_CAPTURE_METHODS = new Set([
  'toDataURL',
  'toBlob',
  'convertToBlob',
  'transferToImageBitmap',
  'transferControlToOffscreen',
  'captureStream',
]);
export const isCanvasCaptureMethod = name => CANVAS_CAPTURE_METHODS.has(name);

const SYNC_CANVAS_GL_METHODS = new Set([
  'getContext',
  'readPixels',
  'readRenderTargetPixels',
]);

const ASYNC_BOUNDARY_METHODS = new Set([
  'init',
  'renderAsync',
  'compileAsync',
  'computeAsync',
  'clearAsync',
  'initTextureAsync',
  'loadAsync',
]);

const ACTIVATION_METHODS = new Set([
  'requestPointerLock',
  'requestFullscreen',
  'webkitRequestFullscreen',
  'requestSession',
  'play',
]);

const EVENT_REG_METHODS = new Set(['addEventListener']);

const staticPropName = node => {
  if (!node || node.type !== 'MemberExpression') return null;
  if (!node.computed && node.property.type === 'Identifier') return node.property.name;
  if (node.computed && node.property.type === 'Literal' && typeof node.property.value === 'string') {
    return node.property.value;
  }
  return null;
};

const calleeName = callee => {
  if (!callee) return null;
  if (callee.type === 'Identifier') return callee.name;
  if (callee.type === 'MemberExpression') return staticPropName(callee);
  if (callee.type === 'SequenceExpression') return calleeName(callee.expressions.at(-1));
  if (callee.type === 'ChainExpression') return calleeName(callee.expression);
  return null;
};

/**
 * Extracts concatenated `<script type="module">` inline contents from an HTML page.
 * External module `<script type="module" src="...">` tags are reported separately.
 */
export function extractInlineModuleScripts(html) {
  const inline = [];
  const external = [];
  const re = /<script\b([^>]*)>([\s\S]*?)<\/script>/gi;
  for (const match of html.matchAll(re)) {
    const attrs = match[1] ?? '';
    if (!/\btype\s*=\s*["']?module["']?/i.test(attrs)) continue;
    const srcMatch = attrs.match(/\bsrc\s*=\s*["']([^"']+)["']/i);
    if (srcMatch) {
      external.push(srcMatch[1]);
    } else if (match[2].trim().length > 0) {
      inline.push(match[2]);
    }
  }
  return {inline, external};
}

/**
 * Classify startup boundary & pre-entry bootstrap eligibility for a JS/ESM source string.
 */
export function classifyStartupBoundary(source, {sourceType = 'module'} = {}) {
  const result = {
    mode: 'exact-route-required',
    renderers: {webgl: false, webgpu: false},
    sourceAsyncBoundaries: [],
    blockers: [],
    eventActivationHandlers: [],
    hasTopLevelAwait: false,
    admitsPreEntryBootstrap: false,
    admitsDeferredWebglSnapshots: false,
  };

  if (typeof source !== 'string') {
    result.blockers.push('invalid-source');
    return result;
  }

  let ast;
  try {
    ast = acorn.parse(source, {ecmaVersion: 'latest', sourceType, locations: true});
  } catch (err) {
    result.blockers.push(`parse-error:${err?.message ?? 'unknown'}`);
    return result;
  }

  const pushUnique = (list, item) => { if (!list.includes(item)) list.push(item); };

  const inFunctionDepth = ancestors => {
    let depth = 0;
    for (let i = 0; i < ancestors.length - 1; i++) {
      const t = ancestors[i].type;
      if (t === 'FunctionDeclaration' || t === 'FunctionExpression' || t === 'ArrowFunctionExpression') depth++;
    }
    return depth;
  };

  const isInsideEventListener = ancestors => {
    for (let i = ancestors.length - 2; i >= 1; i--) {
      const node = ancestors[i];
      if (node.type === 'FunctionExpression' || node.type === 'ArrowFunctionExpression') {
        const parent = ancestors[i - 1];
        if (parent?.type === 'CallExpression' && parent.arguments[1] === node) {
          const m = calleeName(parent.callee);
          if (EVENT_REG_METHODS.has(m)) return true;
        }
        if (parent?.type === 'AssignmentExpression' && parent.right === node) {
          const prop = staticPropName(parent.left);
          if (prop && /^on[a-z]+/.test(prop)) return true;
        }
      }
    }
    return false;
  };

  const webglCtors = new Set(['WebGLRenderer', 'WebGL1Renderer']);
  const webgpuCtors = new Set(['WebGPURenderer']);

  walk.ancestor(ast, {
    ImportSpecifier(node) {
      const imported = node.imported?.type === 'Identifier' ? node.imported.name : node.imported?.value;
      const local = node.local?.name;
      if (!local) return;
      if (imported === 'WebGLRenderer' || imported === 'WebGL1Renderer') webglCtors.add(local);
      if (imported === 'WebGPURenderer') webgpuCtors.add(local);
    },
    AwaitExpression(node, ancestors) {
      if (inFunctionDepth(ancestors) === 0) {
        result.hasTopLevelAwait = true;
        pushUnique(result.sourceAsyncBoundaries, 'top-level-await');
      }
      if (node.argument?.type === 'CallExpression') {
        const name = calleeName(node.argument.callee);
        if (name && ASYNC_BOUNDARY_METHODS.has(name)) {
          pushUnique(result.sourceAsyncBoundaries, `await:${name}`);
        } else if (name === 'fetch') {
          pushUnique(result.sourceAsyncBoundaries, 'await:fetch');
        }
      }
    },
    NewExpression(node) {
      const name = calleeName(node.callee);
      if (webglCtors.has(name)) result.renderers.webgl = true;
      if (webgpuCtors.has(name)) result.renderers.webgpu = true;
      if (name === 'Function') pushUnique(result.blockers, 'dynamic-code:Function');
    },
    CallExpression(node, ancestors) {
      const name = calleeName(node.callee);
      if (!name) return;
      if (name === 'eval') {
        pushUnique(result.blockers, 'dynamic-code:eval');
        return;
      }
      if (node.callee.type === 'MemberExpression' && (SYNC_CANVAS_GL_METHODS.has(name) || isCanvasCaptureMethod(name))) {
        pushUnique(result.blockers, `sync-canvas-gl:${name}`);
        return;
      }
      if (node.callee.type === 'MemberExpression' && ASYNC_BOUNDARY_METHODS.has(name)) {
        if (name === 'renderAsync' || name === 'compileAsync' || name === 'computeAsync' || name === 'loadAsync') {
          pushUnique(result.sourceAsyncBoundaries, `call:${name}`);
        }
      }
      if (node.callee.type === 'MemberExpression' && ACTIVATION_METHODS.has(name)) {
        if (isInsideEventListener(ancestors)) {
          pushUnique(result.eventActivationHandlers, name);
        } else {
          pushUnique(result.blockers, `sync-activation:${name}`);
        }
      }
    },
    MemberExpression(node) {
      const name = staticPropName(node);
      if (name === 'getContext' && node.computed) {
        pushUnique(result.blockers, 'sync-canvas-gl:getContext-computed');
      }
    },
  });

  if (result.blockers.length > 0) {
    result.mode = 'exact-route-required';
    return result;
  }
  if (!result.renderers.webgl && !result.renderers.webgpu) {
    result.mode = 'no-gpu-startup';
    return result;
  }
  if (result.sourceAsyncBoundaries.length > 0 || result.renderers.webgpu) {
    // WebGPURenderer always owns an async init()/renderAsync() boundary in r186.
    if (result.renderers.webgpu && result.sourceAsyncBoundaries.length === 0) {
      pushUnique(result.sourceAsyncBoundaries, 'webgpu-renderer-init-contract');
    }
    result.mode = 'source-async-boundary';
    return result;
  }
  result.mode = 'pre-entry-bootstrap';
  result.admitsPreEntryBootstrap = true;
  result.admitsDeferredWebglSnapshots = true;
  return result;
}
