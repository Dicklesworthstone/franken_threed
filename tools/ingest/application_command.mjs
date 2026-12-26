/** Build-time adapter for the native f3d binary. Only the normalized graph and
 * deployment facts cross back to Rust, never the chunk bodies or asset bytes. */
import fs from "node:fs";
import * as nodeModule from "node:module";
import path from "node:path";
import { parseArgs } from "node:util";
import { serveApplicationCommand } from "./serve_application.mjs";

function requireFresh(name) {
  if (fs.lstatSync(name, { throwIfNoEntry: false }))
    throw new Error(`OUTPUT_EXISTS: refusing to overwrite ${name}`);
}

function readProfile(file) {
  const profile = JSON.parse(fs.readFileSync(file, "utf8"));
  if (!profile || Array.isArray(profile) || typeof profile !== "object")
    throw new Error("INVALID_PROFILE: expected a JSON object");
  const fields = Object.keys(profile).sort();
  for (const key of fields) {
    if (!["inputs", "settings", "permissions", "workloads"].includes(key))
      throw new Error(`INVALID_PROFILE: unsupported field '${key}'. A profile cannot narrow full compatibility or remove controls.`);
  }
  // Run selections never become compiler assumptions or embedded credentials.
  return { path: path.resolve(file), fields };
}

const VISUAL_CHOICES = {
  "visual-staging": ["none", "shadows", "full", "ground"], "agx-look": ["none", "medium-high", "punchy"],
  "visual-idle-refine": ["auto", "off"], "visual-shader-f16": ["auto", "off"], "visual-hiz-cull": ["auto", "off"],
};

function number(values, name, low, high, lowOpen = false) {
  const text = values[name];
  if (text === undefined) return undefined;
  const value = Number(text);
  if (!/^\d+(\.\d+)?$/.test(text) || (lowOpen ? value <= low : value < low) || value > high)
    throw new Error(`--${name} expects a number ${lowOpen ? "above" : "from"} ${low}${lowOpen ? " up" : ""} to ${high}`);
  return value;
}

/** Visual options use cli.mjs's spellings. buildApplication keeps the parity and preset rules. */
function visualOptions(values) {
  for (const [name, choices] of Object.entries(VISUAL_CHOICES))
    if (values[name] !== undefined && !choices.includes(values[name]))
      throw new Error(`--${name} expects ${choices.join(", ")}`);
  const focus = number(values, "dof-focus", 0.05, 1e6, true), fStop = number(values, "dof-fstop", 0.7, 32);
  if (fStop !== undefined && focus === undefined) throw new Error("--dof-fstop requires --dof-focus");
  const blur = values["visual-motion-blur"];
  let motionBlur;
  if (blur !== undefined) {
    motionBlur = blur === "on" ? true : blur === "off" ? false : Number(blur);
    if (typeof motionBlur === "number" && !(/^\d+(\.\d+)?$/.test(blur) && motionBlur > 0 && motionBlur <= 2))
      throw new Error("--visual-motion-blur expects on, off or a shutter scale above 0 up to 2");
  }
  const options = {
    visualStaging: values["visual-staging"], agxLook: values["agx-look"],
    dof: focus === undefined ? undefined : {enabled: true, focusDistance: focus, ...(fStop === undefined ? {} : {fStop})},
    renderScale: number(values, "render-scale", 0.5, 1),
    idleRefine: values["visual-idle-refine"] === undefined ? undefined : values["visual-idle-refine"] !== "off",
    shaderF16: values["visual-shader-f16"],
    adaptiveGovernor: values["visual-adaptive-governor"], motionBlur,
    hizCulling: values["visual-hiz-cull"] === undefined ? undefined : values["visual-hiz-cull"] !== "off",
    skyBackdrop: values["sky-backdrop"],
  };
  for (const key of Object.keys(options)) if (options[key] === undefined) delete options[key];
  return options;
}

// Use the same position-preserving frontend in the graph and in emission.
// No project configuration, plugins, or application code are executed here.
function transformModule(source, {url}) {
  if (!/\.m?ts$/i.test(new URL(url).pathname)) return null;
  if (typeof nodeModule.stripTypeScriptTypes !== "function")
    throw new Error("TypeScript requires a Node.js host with module.stripTypeScriptTypes");
  return nodeModule.stripTypeScriptTypes(source, {mode: "strip"});
}

async function application(command, args) {
  const string = { type: "string" }, flag = { type: "boolean" };
  const options = { "document-root": string, target: string };
  if (command === "build") Object.assign(options, {
    out: string, compat: string, deployment: string, standalone: flag, profile: string,
    "require-accelerated-webgpu": flag,
    "route-webgpu-renderer": flag, "route-webgl-renderer": flag, "specialize-numeric": flag,
    "max-memory-pages": string,
    "visual-preset": string, "specialize-rust-core": flag, "rust-wasm-pkg": string,
    "specialize-library-all": flag, "marching-cubes-kernels": string,
    "visual-staging": string, "agx-look": string, "dof-focus": string, "dof-fstop": string,
    "render-scale": string, "visual-idle-refine": string, "visual-shader-f16": string,
    "visual-adaptive-governor": flag, "visual-motion-blur": string, "visual-hiz-cull": string,
    "sky-backdrop": flag,
  });
  const { values, positionals, tokens } = parseArgs({args, allowPositionals: true, tokens: true, options});
  const seen = new Set();
  for (const token of tokens) if (token.kind === "option") {
    if (seen.has(token.name)) throw new Error(`Duplicate option --${token.name}`);
    seen.add(token.name);
  }
  const [entry] = positionals;
  const frontend = {target: values.target ?? "browser", documentRoot: values["document-root"], transformModule};
  if (command === "inspect") {
    if (positionals.length !== 1 || !entry)
      throw new Error("Usage: f3d inspect <entry> [--target browser|node] [--document-root <dir>]");
    const {buildModuleGraph} = await import("./module_graph.mjs");
    return {graph: await buildModuleGraph(entry, frontend)};
  }
  if (positionals.length !== 1 || !entry || !values.out)
    throw new Error("Usage: f3d build <entry> --out <destination> [--standalone | --deployment networked|networked-html]");
  if ((values.compat ?? "full") !== "full") throw new Error("Only --compat full is supported");
  const pages = values["max-memory-pages"];
  let specializeNumeric = values["specialize-numeric"] ?? false;
  if (pages !== undefined) {
    if (!specializeNumeric) throw new Error("--max-memory-pages requires --specialize-numeric");
    const maxMemoryPages = Number(pages);
    if (!/^\d+$/.test(pages) || maxMemoryPages < 1 || maxMemoryPages > 16384)
      throw new Error("--max-memory-pages expects an integer from 1 to 16384");
    specializeNumeric = {maxMemoryPages};
  }
  for (const name of ["specialize-library-all", "marching-cubes-kernels"])
    if (values[name] !== undefined && !specializeNumeric) throw new Error(`--${name} requires --specialize-numeric`);
  if (values["specialize-library-all"])
    specializeNumeric = {...(specializeNumeric === true ? {} : specializeNumeric), includeLibraryChunks: true};
  const visual = visualOptions(values);
  const rustCore = values["specialize-rust-core"] ?? false;
  if (values["rust-wasm-pkg"] !== undefined && (!rustCore || !values["rust-wasm-pkg"]))
    throw new Error("--rust-wasm-pkg requires a package directory and --specialize-rust-core");
  const deployment = values.deployment ?? (values.standalone ? "standalone" : "networked");
  if (!["networked", "standalone", "networked-html"].includes(deployment) ||
      (values.standalone && deployment !== "standalone"))
    throw new Error("Invalid or conflicting --deployment and --standalone options");
  const packed = deployment !== "networked", networkedImports = deployment === "networked-html";
  const output = path.resolve(values.out);
  if (packed && (!/\.html?$/.test(entry) || !/\.html?$/.test(output)))
    throw new Error("Single-file deployment requires an HTML entry and HTML output");
  const report = (packed ? output.slice(0, -path.extname(output).length) : output) + ".f3d-report.json";
  requireFresh(output);
  requireFresh(report);
  const profile = values.profile === undefined ? null : readProfile(values.profile);
  const outDir = packed ? path.dirname(output) : output;
  const { buildApplication } = await import("./build_application.mjs");
  const app = await buildApplication(entry, outDir, {
    ...frontend,
    routeWebGPURenderer: values["route-webgpu-renderer"], routeWebGLRenderer: values["route-webgl-renderer"],
    specializeNumeric, marchingCubesKernels: values["marching-cubes-kernels"],
    visualPreset: values["visual-preset"], ...visual,
    specializeRustCore: rustCore, requireRustWasm: rustCore, rustWasmPkgDir: values["rust-wasm-pkg"],
    prepareStandaloneLoaders: packed, prepareStandaloneWorkers: packed,
    networkedImports, inMemory: packed, includeGraph: true,
  });
  // The networked directory ships the package. A single document keeps only
  // reachable assets, which can exclude the runtime on a retained route.
  let rustCoreBytes = packed ? 0 : app.rustCore?.wasmBytes;
  let singleHtml = null;
  if (packed) {
    const { packHtml } = await import("./pack_html.mjs");
    fs.mkdirSync(outDir, { recursive: true });
    singleHtml = packHtml(path.join(outDir, app.htmlFile), output, {
      rootDir: outDir, documentRoot: values["document-root"] ? outDir : null,
      networkedImports, outputFiles: app.outputFiles,
      onWasmAsset(file, bytes) {
        if (rustCore && file === path.resolve(outDir, app.rustCore.wasmBinary)) rustCoreBytes = bytes;
      },
    });
    // The in-memory document is not a second file on disk.
    delete singleHtml.entryPoint;
  }
  return { graph: app.moduleGraph, application: {
    output, report, deployment, compat: "full", target: app.target, profile,
    entries: packed ? [path.basename(output)] : app.isHtml ? [app.htmlFile] : app.entryFiles,
    file_count: packed ? 1 : app.emittedFiles.length, single_html: singleHtml,
    renderer_route: app.rendererRoute ?? null,
    ...(app.visualPreset ? {visual_preset: app.visualPreset.name} : {}),
    // Requested, not proof of a visible effect: they reach the renderer only on a routed build.
    ...(Object.keys(visual).length ? {visual_options: visual} : {}),
    ...(rustCore ? {rust_core_wasm_bytes: rustCoreBytes, rust_core: {
      input_wasm_bytes: app.rustCore.wasmBytes, initialization: app.rustCore.initialization,
      package_selection: app.rustCore.packageSelection, loader_injected: app.rustCore.runtimeIntegrated,
      component: app.rustCore.component, instance_scope: app.rustCore.instanceScope,
      new_device_preparation: rustCoreBytes ? app.rustCore.newDevicePreparation : undefined,
      transform_batches: app.rustCore.transformBatches, skeleton_palettes: app.rustCore.skeletonPalettes,
      action_samples: app.rustCore.actionSamples,
      euler_quaternions: app.rustCore.eulerQuaternions,
      instance_bounds: app.rustCore.instanceBounds,
      instance_raycast: app.rustCore.instanceRaycast,
      marching_cubes_fields: app.rustCore.marchingCubesFields,
      marching_cubes_polygonization: app.rustCore.marchingCubesPolygonization,
    }} : {}),
    numeric_kernels: app.numericSpecialization?.compiledKernels ?? 0,
    library_kernels: app.numericSpecialization?.libraryKernels,
    runtime_execution: "unobserved",
    require_accelerated_webgpu: values["require-accelerated-webgpu"] ?? false,
  } };
}

const [command, format, ...args] = process.argv.slice(2);
try {
  if (command === "serve") await serveApplicationCommand(args, { format });
  else if (command === "build" || command === "inspect") {
    const result = await application(command, args);
    result.update_candidates = Object.values(result.graph.modules).flatMap(node => node.update_candidates ?? []);
    result.update_refusals = Object.values(result.graph.modules).flatMap(node => node.update_refusals ?? []);
    process.stdout.write(JSON.stringify(result));
  }
  else throw new Error("Expected build, inspect or serve");
} catch (error) {
  const message = error.message.slice(0, 4096);
  console.error(command === "serve" && format === "json"
    ? JSON.stringify({ schema_version: "1.0.0", command, error: message }) : message);
  process.exitCode = 1;
}
