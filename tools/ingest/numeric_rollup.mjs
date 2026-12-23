/**
 * Post-link numeric specialization for real application bundles. Running after
 * Rollup links each ES chunk exposes closed update functions and their callers
 * across source-module boundaries without replacing public function exports.
 * One content-addressed dispatcher connects producer and consumer chunks by
 * original function identity. Assets are emitted when a kernel or imported
 * lookup is needed; a rewritten lookup is not a guaranteed native invocation.
 */

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import * as acorn from "acorn";
import { numericApplicationSettings, specializeNumericModule } from "./numeric_specialization.mjs";

const REPORT_FILE = "f3d-numeric-specialization.json";
const INGEST_DIR_URL = new URL("./", import.meta.url).href;
const COMPAT_DIR_URL = new URL("../compat/", import.meta.url).href;
const PINNED_THREE_BUILD_RE = /\/(?:upstream\/three\.js|node_modules\/three)\/build\/three\.(?:core|module|webgpu|tsl)(?:\.min)?\.js(?:[?#]|$)/;

function isCompilerOrLibraryModule(id) {
  if (typeof id !== "string" || !id) return false;
  if (id.startsWith("\0")) return true;
  if (id.startsWith(INGEST_DIR_URL) || id.startsWith(COMPAT_DIR_URL)) return true;
  return PINNED_THREE_BUILD_RE.test(id);
}

const hash = (source) => crypto.createHash("sha256").update(source).digest("hex");
const relativeImport = (from, to) => {
  const relative = path.posix.relative(path.posix.dirname(from), to);
  return relative.startsWith(".") ? relative : "./" + relative;
};

/** @returns {import('rollup').Plugin} */
export function numericKernelRollupPlugin(options = {}, rustCoreModuleUrl = null) {
  // Application specialization is already opt-in. Connect its separate output
  // chunks by default; explicit false retains the old within-chunk behavior.
  // Explicit legacy crossModule:false also preserves its old defaults unless
  // loopIslands is independently enabled.
  // Closed loops inside retained callbacks/methods participate in the same
  // opt-in application build; users need not extract functions by hand.
  // The standalone source-transform API keeps its own conservative defaults.
  // Validate budgets even for applications with no candidates.
  const settings = numericApplicationSettings(options);
  // wasm-bindgen's encoder uses view.set(buf). Rewriting the binding itself
  // would inject a second dispatcher into the code that initializes the core.
  const isBinding = id => rustCoreModuleUrl != null && id === rustCoreModuleUrl;
  const retainedModule = id => isBinding(id) ||
    (!settings.includeLibraryChunks && isCompilerOrLibraryModule(id));
  let units, assets, finalReport;

  function runtime(context) {
    if (assets.size) return [...assets.keys()][1];
    const runtimeSource = fs.readFileSync(
      new URL("./numeric_kernel_runtime.mjs", import.meta.url),
      "utf8",
    );
    const runtimeName = `f3d-runtime/numeric-kernel-${hash(runtimeSource).slice(0, 20)}.mjs`;
    let dispatcher = fs.readFileSync(new URL("./numeric_dispatch.mjs", import.meta.url), "utf8");
    const ast = acorn.parse(dispatcher, { ecmaVersion: "latest", sourceType: "module" });
    const imports = ast.body.filter((node) => node.type === "ImportDeclaration");
    if (imports.length !== 1 || imports[0].source.value !== "./numeric_kernel_runtime.mjs") {
      throw new Error("Numeric dispatch runtime dependency contract changed");
    }
    const literal = imports[0].source;
    dispatcher =
      dispatcher.slice(0, literal.start) +
      JSON.stringify("./" + path.posix.basename(runtimeName)) +
      dispatcher.slice(literal.end);
    const dispatchName = `f3d-runtime/numeric-dispatch-${hash(dispatcher).slice(0, 20)}.mjs`;
    for (const [fileName, source] of [
      [runtimeName, runtimeSource],
      [dispatchName, dispatcher],
    ]) {
      context.emitFile({ type: "asset", fileName, source });
      assets.set(fileName, source);
    }
    return dispatchName;
  }

  return {
    name: "f3d-numeric-specialization",
    api: {
      getReport() {
        return finalReport;
      },
    },
    renderStart() {
      units = new Map();
      assets = new Map();
      finalReport = null;
    },
    renderChunk(code, chunk, output, meta) {
      const moduleIds = [...(chunk.moduleIds ?? Object.keys(chunk.modules ?? {}))];
      let result;
      if (output.format !== "es") {
        // Preserve the application's requested output contract. This pass does
        // not rewrite CommonJS or wrapper formats into ES modules.
        result = {
          changed: false,
          report: {
            version: 1,
            sourceName: chunk.name,
            route: "retained-js",
            accelerated: false,
            compiledKernels: 0,
            rewrittenCalls: 0,
            candidates: [],
            refusal: {
              code: "NON_ES_OUTPUT",
            },
          },
        };
      } else if (moduleIds.length > 0 && moduleIds.every(retainedModule)) {
        // Skip generic speculative AST loop compilation on pure FrankenThreeD
        // renderer-runtime and pinned monolithic Three.js library chunks.
        // Proven Three.js library kernels run through marchingCubesRollupPlugin;
        // --specialize-library-all still preserves the injected Wasm binding.
        result = {
          changed: false,
          report: {
            version: 1,
            sourceName: chunk.name,
            route: "retained-js",
            accelerated: false,
            compiledKernels: 0,
            rewrittenCalls: 0,
            candidates: [],
            refusal: {
              code: "COMPILER_OR_LIBRARY_CHUNK",
            },
          },
        };
      } else {
        const { includeLibraryChunks: _ignored, ...moduleSettings } = settings;
        // A mixed chunk should apply the same policy to the compiler and
        // library modules as separate chunks. Only known virtual adapters
        // qualify here, since other plugins can also emit user code.
        const retainedSpans = [];
        for (const id of moduleIds) {
          const pinned = isBinding(id) || this?.getModuleInfo?.(id)?.meta?.f3dMarchingCubes;
          if (!pinned && (settings.includeLibraryChunks || !isCompilerOrLibraryModule(id) ||
              (id.startsWith("\0") && !id.startsWith("\0f3d-")))) continue;
          const body = chunk.modules?.[id]?.code?.trim();
          if (!body && (!pinned || chunk.modules?.[id]?.renderedLength === 0)) continue;
          const start = body ? code.indexOf(body) : -1;
          if (start < 0 || code.indexOf(body, start + 1) !== -1) {
            if (!pinned) continue;
            // Another render hook may have edited the module. Keep the
            // linked code intact instead of guessing ownership of a loop.
            retainedSpans.push({start: 0, end: code.length});
            break;
          }
          retainedSpans.push({start, end: start + body.length});
        }
        // A skipped producer cannot register generic numeric kernels. Keep
        // direct imports into those chunks as ordinary JS calls, including
        // private adapter calls in otherwise mixed application chunks.
        const retainedImports = new Set();
        for (const name of chunk.imports ?? []) {
          const ids = meta?.chunks?.[name]?.moduleIds;
          if (ids?.length && ids.every(retainedModule))
            retainedImports.add(relativeImport(chunk.fileName, name));
        }
        result = specializeNumericModule(code, {
          ...moduleSettings,
          retainedSpans, retainedImports,
          sourceName: chunk.name,
          runtimeModule: () => relativeImport(chunk.fileName, runtime(this)),
          sourcemap: !!output.sourcemap,
        });
      }
      units.set(chunk.fileName, {
        ...result.report,
        coordinateSpace: "renderChunk-before-specialization-and-hash-substitution",
        inputSha256: hash(code),
        moduleIds,
      });
      if (!result.changed) return null;
      const dispatchName = runtime(this);
      // Rollup explicitly requires renderChunk plugins to update this metadata
      // when adding imports; downstream emitters must see the actual dependency.
      if (!chunk.imports.includes(dispatchName)) chunk.imports.push(dispatchName);
      const bindings = [
        ...((result.report.functionKernels ?? result.report.compiledKernels) ? [
          settings.crossModule ? "registerNumericDispatch" : "createNumericDispatch",
          "dispatchNumericCall",
        ] : []),
        ...(result.report.importedCalls?.length ? ["dispatchImportedNumericCall"] : []),
        ...(result.report.loopIslands?.compiledKernels ? [
          "createNumericLoopDispatch",
          ...(result.report.loopIslands.candidates.some(item => item.route === "guarded-loop-wasm" && !item.scalarOutputs)
            ? ["dispatchNumericLoop"] : []),
          ...(result.report.loopIslands.candidates.some(item => item.route === "guarded-loop-wasm" && item.scalarOutputs)
            ? ["dispatchNumericStateLoop"] : []),
        ] : []),
      ];
      // Consumer-only chunks import only the lookup; producer-only chunks do
      // not pretend to call imports. Preserve any pre-existing runtime binding.
      chunk.importedBindings[dispatchName] = [...new Set([
        ...(chunk.importedBindings[dispatchName] ?? []), ...bindings,
      ])];
      // Rollup composes this with its linked modules and other output plugins.
      return { code: result.code, map: result.map ?? null };
    },
    generateBundle(_output, bundle) {
      const chunks = Object.values(bundle).filter((item) => item.type === "chunk");
      const reports = [...units]
        .map(([preliminaryFileName, report]) => {
          const chunk = chunks.find(
            (item) =>
              item.preliminaryFileName === preliminaryFileName ||
              item.fileName === preliminaryFileName,
          );
          if (!chunk)
            throw new Error(
              `Numeric specialization report lost its output chunk: ${preliminaryFileName}`,
            );
          return { ...report, fileName: chunk.fileName };
        })
        .sort((a, b) => a.fileName.localeCompare(b.fileName, "en"));
      // Explicit content-addressed names must not be shadowed by another output.
      for (const [fileName, source] of assets) {
        const asset = bundle[fileName];
        if (
          asset?.type !== "asset" ||
          Buffer.from(asset.source).compare(Buffer.from(source)) !== 0
        ) {
          throw new Error(`Numeric runtime asset collision: ${fileName}`);
        }
      }
      if (Object.hasOwn(bundle, REPORT_FILE))
        throw new Error(`Numeric report asset collision: ${REPORT_FILE}`);
      finalReport = {
        version: 1,
        enabled: true,
        accelerated: false,
        scope: settings.crossModule ? "guarded-direct-calls-across-linked-es-chunks"
          : "guarded-direct-calls-within-linked-es-chunks",
        ...(settings.crossModule ? {
          dispatchSemantics: "shared-original-function-identity-v1",
          registeredKernels: reports.reduce((sum, report) => sum + (report.registeredKernels ?? 0), 0),
          importedCalls: reports.reduce((sum, report) => sum + (report.importedCalls?.length ?? 0), 0),
        } : {}),
        compiledKernels: reports.reduce((sum, report) => sum + report.compiledKernels, 0),
        ...(settings.loopIslands ? {
          compiledLoopIslands: reports.reduce((sum, report) => sum + (report.loopIslands?.compiledKernels ?? 0), 0),
          loopIslandScope: "closed-loop-statements-with-live-lexical-captures",
        } : {}),
        rewrittenCalls: reports.reduce((sum, report) => sum + report.rewrittenCalls, 0),
        runtimeAssets: [...assets].map(([fileName, source]) => ({
          fileName,
          sha256: hash(source),
        })),
        units: reports,
        reportFile: REPORT_FILE,
      };
      this.emitFile({
        type: "asset",
        fileName: REPORT_FILE,
        source: JSON.stringify(finalReport, null, 2) + "\n",
      });
    },
  };
}
