#!/usr/bin/env node
/**
 * CLI interface for FrankenThreeD module ingestion (f3d-04).
 */

import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { documentRelativePath, normalizeDocumentRoot } from "./document_urls.mjs";

function printHelp() {
  console.log(`
FrankenThreeD Module Graph Ingestion & Application Build Tool (f3d-04)

Usage:
  node tools/ingest/cli.mjs --entry <path_to_html_or_js> [options]
  node tools/ingest/cli.mjs serve <directory-or-html> [--document-root <dir>] [--port 8080] [--isolate] [--csp]

Options:
  --entry <path>        Path to HTML, ESM, or glTF/GLB entry (required)
  --build-app <dir>     Emit runnable application build to target directory (must be fresh)
  --target <host>       Module deployment host: browser (default) or node
                       Node keeps native builtins and uses Node package conditions
  --out-dir <dir>       Alias for --build-app
  --pack-html <file>    Export emitted HTML as one file, alone or after --build-app
                       With --build-app, embeds discovered pinned Three.js loader resources
  --networked-imports   With --pack-html, keep live absolute URL imports and source import maps
  --specialize-numeric Discover and compile guarded numeric updates in --build-app
  --specialize-rust-core  Package the application Rust core in --build-app (requires a built Wasm pair)
  --rust-wasm-pkg <dir>  Select an explicit package for --specialize-rust-core
  --marching-cubes-kernels LIST  With --specialize-numeric, select polygonize,fields,batch (default all) or none
  --specialize-library-all  Also scan compiler-runtime/pinned-Three chunks in --specialize-numeric
  --route-webgpu-renderer Route WebGPURenderer to the general new WebGPU backend in --build-app
                       when the whole-graph route decision admits every construction site
  --route-webgl-renderer  Route WebGLRenderer likewise when no GL escape or GL-state read exists
  --visual-preset <name>  Override automatic forward lighting with parity, studio, or cinematic
                       Studio and cinematic try both eligible renderers unless route flags narrow the choice.
                       Non-parity presets are explicitly labeled and never count as parity benchmarks
  --visual-staging <mode> Opt-in staging policy: none, shadows, full, or ground (studio cyclorama, non-parity)
  --agx-look <name>     Opt-in AgX creative CDL look: none, medium-high, or punchy (non-parity)
  --dof-focus <meters>  Opt-in linear HDR bokeh DoF focus distance in meters (non-parity, never auto-focus)
  --dof-fstop <n>       Opt-in bokeh DoF lens aperture f-stop [0.7..32] (default 2.8; requires --dof-focus)
  --render-scale <r>    Opt-in TSR internal render scale [0.5..1.0] with auto negative mip-LOD bias (non-parity)
  --visual-idle-refine <auto|off>  Control idle progressive 64-spp settling & converged-frame reuse (default: auto for non-parity)
  --sky-backdrop        Enable Hillaire physical sky dome backdrop on far-plane pixels (requires --visual-preset cinematic)
  --build-animation <dir>  Export a glTF/GLB pose player to a fresh directory
  --animation-webgpu   Include opt-in GPU deformation with --build-animation
  --animation-three-scene  Include explicit r186 scene submission; requires --animation-webgpu
  --build-kernel <dir>  Compile one closed numeric function to a fresh Wasm package
  --parameter-types <csv>  Kernel parameter ABI, for example 'f64[],f64[],f64'
  --max-memory-pages <n>   Kernel memory ceiling in 64 KiB pages (default: 1024)
  --output <path>       Output JSON file path (default: stdout)
  --include-chunk-source  Include raw chunk .code/.map strings inside --build-app --output JSON
  --package-root <url>  Base URL or directory for Three.js package fallback
  --document-root <dir>  Local directory served as the browser origin root for /assets URLs
                       Preserves HTML paths within this root in --build-app output
  --transform-module <file>  Project frontend module exporting synchronous transformModule
                       Applies to graph analysis and --build-app, including package sources
  --help, -h            Show this help message
`);
}

function writeOutputFile(resolvedOutput, contentStr, displayPath) {
  const outDir = path.dirname(resolvedOutput);
  if (!fs.existsSync(outDir)) {
    fs.mkdirSync(outDir, { recursive: true });
  }
  try {
    fs.writeFileSync(resolvedOutput, contentStr, { encoding: "utf-8", flag: "wx" });
  } catch (err) {
    if (err.code === "EEXIST") {
      console.error(`Error: Refusing to overwrite existing destination file: "${displayPath}".`);
      process.exit(1);
    }
    throw err;
  }
}

async function main() {
  const args = process.argv.slice(2);
  if (args[0] === "serve") {
    try {
      const { serveApplicationCommand } = await import("./serve_application.mjs");
      await serveApplicationCommand(args.slice(1));
    } catch (error) {
      console.error(`Serve failed: ${error.message}`);
      process.exitCode = 1;
    }
    return;
  }
  let entry = null;
  let output = null;
  let includeChunkSource = false;
  let packageRoot = null;
  let documentRoot = null;
  let target = 'browser';
  let transformModulePath = null;
  let buildAppDir = null;
  let packHtmlFile = null;
  let networkedImports = false;
  let specializeNumeric = false;
  let marchingCubesKernels;
  let specializeLibraryAll = false;
  let specializeRustCore = false;
  let rustWasmPkgDir = null;
  let routeWebGPURenderer;
  let routeWebGLRenderer;
  let visualPreset;
  let visualStaging;
  let agxLook;
  let dofFocus;
  let dofFstop;
  let renderScale;
  let idleRefine;
  let shaderF16;
  let adaptiveGovernor;
  let motionBlur;
  let hizCulling;
  let skyBackdrop = false;
  let buildKernelDir = null;
  let buildAnimationDir = null;
  let animationWebGpu = false;
  let animationThreeScene = false;
  let parameterTypes = null;
  let maxMemoryPages;

  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === "--help" || arg === "-h") {
      printHelp();
      process.exit(0);
    } else if (arg === "--entry") {
      if (i + 1 >= args.length || args[i + 1].startsWith("-")) {
        console.error("Error: --entry requires a path argument.");
        process.exit(1);
      }
      entry = args[++i];
    } else if (arg === "--build-animation") {
      if (i + 1 >= args.length || args[i + 1].startsWith("-")) {
        console.error("Error: --build-animation requires a fresh output directory.");
        process.exit(1);
      }
      buildAnimationDir = args[++i];
    } else if (arg === "--animation-webgpu") {
      animationWebGpu = true;
    } else if (arg === "--animation-three-scene") {
      animationThreeScene = true;
    } else if (arg === "--pack-html") {
      if (i + 1 >= args.length || args[i + 1].startsWith("-")) {
        console.error("Error: --pack-html requires a fresh HTML output path.");
        process.exit(1);
      }
      packHtmlFile = args[++i];
    } else if (arg === "--networked-imports") {
      networkedImports = true;
    } else if (arg === "--specialize-numeric") {
      specializeNumeric = true;
    } else if (arg === "--marching-cubes-kernels") {
      if (marchingCubesKernels !== undefined || !args[i + 1] || args[i + 1].startsWith("-")) {
        console.error("Error: --marching-cubes-kernels requires one comma-separated list or none.");
        process.exit(1);
      }
      marchingCubesKernels = args[++i];
    } else if (arg === "--specialize-library-all") {
      specializeLibraryAll = true;
    } else if (arg === "--specialize-rust-core") {
      specializeRustCore = true;
    } else if (arg === "--rust-wasm-pkg") {
      if (!args[i + 1] || args[i + 1].startsWith("-")) {
        console.error("Error: --rust-wasm-pkg requires a directory path containing f3d_runtime.js and f3d_runtime_bg.wasm.");
        process.exit(1);
      }
      rustWasmPkgDir = args[++i];
    } else if (arg === "--route-webgpu-renderer") {
      routeWebGPURenderer = true;
    } else if (arg === "--route-webgl-renderer") {
      routeWebGLRenderer = true;
    } else if (arg === "--visual-preset" || arg.startsWith("--visual-preset=")) {
      const inline = arg.startsWith("--visual-preset=");
      if (!inline && (i + 1 >= args.length || args[i + 1].startsWith("-"))) {
        console.error('Error: --visual-preset requires "parity", "studio", or "cinematic".');
        process.exit(1);
      }
      visualPreset = inline ? arg.slice("--visual-preset=".length) : args[++i];
      if (!["parity", "studio", "cinematic"].includes(visualPreset)) {
        console.error(`Error: Unknown --visual-preset "${visualPreset}". Expected parity, studio, or cinematic.`);
        process.exit(1);
      }
    } else if (arg === "--visual-staging") {
      if (i + 1 >= args.length || args[i + 1].startsWith("-")) {
        console.error('Error: --visual-staging requires "none", "shadows", "full", or "ground".');
        process.exit(1);
      }
      visualStaging = args[++i];
      if (!["none", "shadows", "full", "ground"].includes(visualStaging)) {
        console.error(`Error: Unknown --visual-staging "${visualStaging}". Expected none, shadows, full, or ground.`);
        process.exit(1);
      }
    } else if (arg === "--agx-look") {
      if (i + 1 >= args.length || args[i + 1].startsWith("-")) {
        console.error('Error: --agx-look requires "none", "medium-high", or "punchy".');
        process.exit(1);
      }
      agxLook = args[++i];
      if (!["none", "medium-high", "punchy"].includes(agxLook)) {
        console.error(`Error: Unknown --agx-look "${agxLook}". Expected none, medium-high, or punchy.`);
        process.exit(1);
      }
    } else if (arg === "--dof-focus") {
      if (i + 1 >= args.length || args[i + 1].startsWith("-")) {
        console.error("Error: --dof-focus requires a positive distance in meters.");
        process.exit(1);
      }
      dofFocus = Number(args[++i]);
      if (!Number.isFinite(dofFocus) || dofFocus <= 0.05) {
        console.error(`Error: --dof-focus must be a finite number > 0.05, got "${args[i]}".`);
        process.exit(1);
      }
    } else if (arg === "--dof-fstop") {
      if (i + 1 >= args.length || args[i + 1].startsWith("-")) {
        console.error("Error: --dof-fstop requires a number in [0.7, 32].");
        process.exit(1);
      }
      dofFstop = Number(args[++i]);
      if (!Number.isFinite(dofFstop) || dofFstop < 0.7 || dofFstop > 32) {
        console.error(`Error: --dof-fstop must be in [0.7, 32], got "${args[i]}".`);
        process.exit(1);
      }
    } else if (arg === "--render-scale") {
      if (i + 1 >= args.length || args[i + 1].startsWith("-")) {
        console.error("Error: --render-scale requires a number in [0.5, 1.0].");
        process.exit(1);
      }
      renderScale = Number(args[++i]);
      if (!Number.isFinite(renderScale) || renderScale < 0.5 || renderScale > 1.0) {
        console.error(`Error: --render-scale must be in [0.5, 1.0], got "${args[i]}".`);
        process.exit(1);
      }
    } else if (arg === "--visual-idle-refine") {
      if (i + 1 >= args.length || args[i + 1].startsWith("-")) {
        console.error("Error: --visual-idle-refine requires one of: auto, off.");
        process.exit(1);
      }
      idleRefine = args[++i].toLowerCase();
      if (!["auto", "off"].includes(idleRefine)) {
        console.error(`Error: --visual-idle-refine must be one of auto, off (got "${idleRefine}").`);
        process.exit(1);
      }
    } else if (arg === "--visual-shader-f16") {
      if (i + 1 >= args.length || args[i + 1].startsWith("-")) {
        console.error("Error: --visual-shader-f16 requires one of: auto, off.");
        process.exit(1);
      }
      shaderF16 = args[++i].toLowerCase();
      if (!["auto", "off"].includes(shaderF16)) {
        console.error(`Error: --visual-shader-f16 must be one of auto, off (got "${shaderF16}").`);
        process.exit(1);
      }
    } else if (arg === "--visual-adaptive-governor") {
      adaptiveGovernor = true;
    } else if (arg === "--visual-motion-blur") {
      if (i + 1 < args.length && !args[i + 1].startsWith("-")) {
        const nextVal = args[i + 1].toLowerCase();
        if (nextVal === "off" || nextVal === "false") { motionBlur = false; i++; }
        else if (nextVal === "on" || nextVal === "true") { motionBlur = true; i++; }
        else if (Number.isFinite(Number(nextVal)) && Number(nextVal) > 0 && Number(nextVal) <= 2) { motionBlur = Number(nextVal); i++; }
        else { motionBlur = true; }
      } else {
        motionBlur = true;
      }
    } else if (arg === "--visual-hiz-cull") {
      if (i + 1 >= args.length || args[i + 1].startsWith("-")) {
        console.error("Error: --visual-hiz-cull requires one of: auto, off.");
        process.exit(1);
      }
      const v = args[++i].toLowerCase();
      if (!["auto", "off"].includes(v)) {
        console.error(`Error: --visual-hiz-cull must be one of auto, off (got "${v}").`);
        process.exit(1);
      }
      hizCulling = v !== "off";
    } else if (arg === "--sky-backdrop") {
      skyBackdrop = true;
    } else if (arg === "--build-app" || arg === "--out-dir") {
      if (i + 1 >= args.length || args[i + 1].startsWith("-")) {
        console.error(`Error: ${arg} requires a directory path argument.`);
        process.exit(1);
      }
      buildAppDir = args[++i];
    } else if (arg === "--target") {
      if (i + 1 >= args.length || !['browser', 'node'].includes(args[i + 1])) {
        console.error('Error: --target requires "browser" or "node".');
        process.exit(1);
      }
      target = args[++i];
    } else if (
      arg === "--build-kernel" ||
      arg === "--parameter-types" ||
      arg === "--max-memory-pages"
    ) {
      if (i + 1 >= args.length || args[i + 1].startsWith("-")) {
        console.error(`Error: ${arg} requires an argument.`);
        process.exit(1);
      }
      const value = args[++i];
      if (arg === "--build-kernel") buildKernelDir = value;
      else if (arg === "--parameter-types")
        parameterTypes = value.split(",").map((type) => type.trim());
      else maxMemoryPages = Number(value);
    } else if (arg === "--output") {
      if (i + 1 >= args.length || args[i + 1].startsWith("-")) {
        console.error("Error: --output requires a file path argument.");
        process.exit(1);
      }
      output = args[++i];
    } else if (arg === "--include-chunk-source") {
      includeChunkSource = true;
    } else if (arg === "--package-root") {
      if (i + 1 >= args.length || args[i + 1].startsWith("-")) {
        console.error("Error: --package-root requires an argument.");
        process.exit(1);
      }
      packageRoot = args[++i];
    } else if (arg === "--document-root") {
      if (i + 1 >= args.length || args[i + 1].startsWith("-")) {
        console.error("Error: --document-root requires a directory path argument.");
        process.exit(1);
      }
      documentRoot = args[++i];
    } else if (arg === "--transform-module") {
      if (i + 1 >= args.length || args[i + 1].startsWith("-")) {
        console.error("Error: --transform-module requires a frontend module path.");
        process.exit(1);
      }
      transformModulePath = args[++i];
    } else if (!arg.startsWith("-") && !entry) {
      entry = arg;
    } else {
      console.error(`Error: Unknown or invalid argument: "${arg}".`);
      printHelp();
      process.exit(1);
    }
  }

  if (!entry) {
    console.error("Error: --entry <path> is required.");
    printHelp();
    process.exit(1);
  }
  if (networkedImports && !packHtmlFile) {
    console.error("Error: --networked-imports requires --pack-html.");
    process.exit(1);
  }

  if (target === 'node' && (/\.html?$/i.test(entry) || documentRoot || packHtmlFile ||
      routeWebGPURenderer || routeWebGLRenderer || buildAnimationDir || buildKernelDir)) {
    console.error('Error: --target node requires a JavaScript entry and cannot be combined with browser, animation or explicit-kernel output options.');
    process.exit(1);
  }

  if (animationWebGpu && !buildAnimationDir) {
    console.error("Error: --animation-webgpu requires --build-animation.");
    process.exit(1);
  }
  if (animationThreeScene && (!animationWebGpu || !buildAnimationDir)) {
    console.error("Error: --animation-three-scene requires --animation-webgpu and --build-animation.");
    process.exit(1);
  }

  if (
    buildAnimationDir &&
    (buildAppDir ||
      buildKernelDir ||
      packHtmlFile ||
      specializeNumeric ||
      parameterTypes ||
      maxMemoryPages !== undefined ||
      output ||
      packageRoot ||
      documentRoot ||
      transformModulePath ||
      !/\.gl(?:tf|b)$/i.test(entry))
  ) {
    console.error(
      "Error: --build-animation requires a glTF/GLB entry and cannot be combined with other build or output options; its manifest is included in the package.",
    );
    process.exit(1);
  }

  if (rustWasmPkgDir && !specializeRustCore) {
    console.error("Error: --rust-wasm-pkg requires --specialize-rust-core.");
    process.exit(1);
  }
  if (specializeRustCore && !buildAppDir) {
    console.error("Error: --specialize-rust-core requires --build-app.");
    process.exit(1);
  }
  if ((routeWebGPURenderer || routeWebGLRenderer) && !buildAppDir) {
    console.error("Error: --route-webgpu-renderer/--route-webgl-renderer require --build-app.");
    process.exit(1);
  }
  if (visualPreset !== undefined && visualPreset !== "parity" && !buildAppDir) {
    console.error("Error: --visual-preset requires --build-app.");
    process.exit(1);
  }
  if (visualStaging !== undefined && (!buildAppDir || visualPreset === "parity")) {
    console.error("Error: --visual-staging requires --build-app and a non-parity --visual-preset.");
    process.exit(1);
  }
  if (agxLook !== undefined && (!buildAppDir || visualPreset === "parity")) {
    console.error("Error: --agx-look requires --build-app and a non-parity --visual-preset.");
    process.exit(1);
  }
  if (dofFstop !== undefined && dofFocus === undefined) {
    console.error("Error: --dof-fstop requires --dof-focus.");
    process.exit(1);
  }
  if (dofFocus !== undefined && (!buildAppDir || visualPreset === "parity")) {
    console.error("Error: --dof-focus requires --build-app and a non-parity --visual-preset.");
    process.exit(1);
  }
  if (renderScale !== undefined && (!buildAppDir || visualPreset === "parity")) {
    console.error("Error: --render-scale requires --build-app and a non-parity --visual-preset.");
    process.exit(1);
  }
  if (idleRefine !== undefined && (!buildAppDir || (visualPreset === "parity" && idleRefine !== "off"))) {
    console.error("Error: --visual-idle-refine requires --build-app (and a non-parity --visual-preset when set to auto).");
    process.exit(1);
  }
  if (shaderF16 !== undefined && (!buildAppDir || (visualPreset === "parity" && shaderF16 !== "off"))) {
    console.error("Error: --visual-shader-f16 requires --build-app (and a non-parity --visual-preset when set to auto).");
    process.exit(1);
  }
  if (adaptiveGovernor && (!buildAppDir || visualPreset === "parity")) {
    console.error("Error: --visual-adaptive-governor requires --build-app and a non-parity --visual-preset.");
    process.exit(1);
  }
  if (motionBlur && (!buildAppDir || visualPreset === "parity")) {
    console.error("Error: --visual-motion-blur requires --build-app and a non-parity --visual-preset.");
    process.exit(1);
  }
  if (hizCulling !== undefined && (!buildAppDir || (visualPreset === "parity" && hizCulling !== false))) {
    console.error("Error: --visual-hiz-cull requires --build-app (and a non-parity --visual-preset when set to auto).");
    process.exit(1);
  }
  if (skyBackdrop && (!buildAppDir || visualPreset !== "cinematic")) {
    console.error("Error: --sky-backdrop requires --build-app and --visual-preset cinematic.");
    process.exit(1);
  }
  if (marchingCubesKernels !== undefined && !specializeNumeric) {
    console.error("Error: --marching-cubes-kernels requires --specialize-numeric.");
    process.exit(1);
  }
  if (specializeNumeric && (!buildAppDir || buildKernelDir)) {
    console.error(
      "Error: --specialize-numeric requires --build-app and cannot be combined with --build-kernel.",
    );
    process.exit(1);
  }
  if (buildKernelDir && (!parameterTypes || buildAppDir || output || packageRoot || documentRoot || transformModulePath)) {
    console.error(
      "Error: --build-kernel requires --parameter-types and cannot be combined with --build-app, --output, --package-root, --document-root or --transform-module.",
    );
    process.exit(1);
  }
  if (
    (!buildKernelDir && parameterTypes) ||
    (!buildKernelDir && !specializeNumeric && maxMemoryPages !== undefined)
  ) {
    console.error(
      "Error: --parameter-types requires --build-kernel; --max-memory-pages requires --build-kernel or --specialize-numeric.",
    );
    process.exit(1);
  }

  if (
    packHtmlFile &&
    (buildKernelDir || !/\.html?$/i.test(entry) || (!buildAppDir && (packageRoot || transformModulePath)))
  ) {
    console.error(
      "Error: --pack-html requires an HTML entry and cannot be combined with --build-kernel; --package-root and --transform-module require --build-app when packing.",
    );
    process.exit(1);
  }

  const resolvedEntry = path.resolve(entry);
  if (!fs.existsSync(resolvedEntry)) {
    console.error(`Error: Entry file "${entry}" does not exist.`);
    process.exit(1);
  }
  let emittedEntryName = path.basename(resolvedEntry);
  try {
    documentRoot = normalizeDocumentRoot(documentRoot);
    if (documentRoot) emittedEntryName = documentRelativePath(resolvedEntry, documentRoot);
  } catch (error) {
    console.error(`Error: ${error.message}`);
    process.exit(1);
  }

  let resolvedOutput = null;
  let resolvedBuildAppDir = null;

  if (buildAppDir) {
    resolvedBuildAppDir = path.resolve(buildAppDir);
  }

  if (packHtmlFile) {
    const packed = path.resolve(packHtmlFile);
    if (
      packed === resolvedEntry ||
      (output && packed === path.resolve(output)) ||
      (resolvedBuildAppDir &&
        (packed === resolvedBuildAppDir ||
          packed === path.join(resolvedBuildAppDir, emittedEntryName)))
    ) {
      console.error(
        "Error: --pack-html output collides with an input, build entry, or manifest path.",
      );
      process.exit(1);
    }
    try {
      fs.lstatSync(packed);
      console.error("Error: --pack-html output already exists; refusing to overwrite it.");
      process.exit(1);
    } catch (error) {
      if (error.code !== "ENOENT") {
        console.error(`Error: Cannot inspect HTML output: ${error.message}`);
        process.exit(1);
      }
    }
  }

  if (output) {
    resolvedOutput = path.resolve(output);

    // 1. Output cannot collide with input entry file
    if (resolvedOutput === resolvedEntry) {
      console.error(`Error: Output path "${output}" collides with the input entry file.`);
      process.exit(1);
    }

    // 2. Output cannot collide with buildAppDir or generated application entry
    if (resolvedBuildAppDir) {
      if (resolvedOutput === resolvedBuildAppDir) {
        console.error(
          `Error: Output path "${output}" collides with the application build directory.`,
        );
        process.exit(1);
      }
      const expectedEmittedEntry = path.join(resolvedBuildAppDir, emittedEntryName);
      if (resolvedOutput === expectedEmittedEntry) {
        console.error(
          `Error: Output path "${output}" collides with generated application file "${emittedEntryName}".`,
        );
        process.exit(1);
      }
    }

    // 3. Preflight check: reject existing destinations, symlinks, or directories before build
    try {
      const outputStat = fs.lstatSync(resolvedOutput);
      if (outputStat.isSymbolicLink()) {
        console.error(
          `Error: Output destination "${output}" is a symlink. Refusing to write to symlinks.`,
        );
      } else if (outputStat.isDirectory()) {
        console.error(
          `Error: Output destination "${output}" is a directory. Expected a file path.`,
        );
      } else {
        console.error(
          `Error: Output destination "${output}" already exists. Refusing to overwrite existing files.`,
        );
      }
      process.exit(1);
    } catch (err) {
      if (err.code !== "ENOENT") {
        console.error(`Error: Cannot inspect output path "${output}": ${err.message}`);
        process.exit(1);
      }
    }
  }

  async function exportHtml(htmlEntry, root = documentRoot) {
    const { packHtml } = await import("./pack_html.mjs");
    const packed = packHtml(htmlEntry, packHtmlFile, {networkedImports, ...(root ? {documentRoot: root, rootDir: root} : {})});
    console.log(`Single HTML exported to: ${packed.outputFile}`);
    console.log(
      `Embedded ${packed.moduleCount} modules and ${packed.assetCount} static assets (${packed.outputBytes} bytes).`,
    );
    console.log(
      networkedImports ? `Networked HTML with ${packed.liveImportSites} live module import sites.` :
        "Static resource graph only; application-created networking and host services are unchanged.",
    );
    return packed;
  }

  try {
    let transformModule;
    if (transformModulePath) {
      ({ transformModule } = await import(pathToFileURL(path.resolve(transformModulePath)).href));
      if (typeof transformModule !== "function")
        throw new TypeError("The --transform-module frontend must export a transformModule function");
    }
    if (buildAnimationDir) {
      const { buildAnimation } = await import("./build_animation.mjs");
      const result = buildAnimation(entry, buildAnimationDir, { webgpu: animationWebGpu, threeScene: animationThreeScene });
      console.log(`Animation pose package emitted to: ${result.outDir}`);
      console.log(
        `${result.clips.length} clips, ${result.nodeCount} nodes, ${result.instances.length} skinned mesh instances.`,
      );
      console.log(
        "Entry: animation.mjs; explicit CPU pose sampling, not an AnimationMixer or renderer replacement.",
      );
      if (result.gpuEntry)
        console.log(
          `GPU entry: ${result.gpuEntry}; opt-in f32 compute deformation on a caller-owned device; no speedup claim.`,
        );
      return;
    }
    if (packHtmlFile && !buildAppDir) {
      const packed = await exportHtml(entry);
      if (output) writeOutputFile(resolvedOutput, JSON.stringify(packed, null, 2), output);
      return;
    }
    if (buildKernelDir) {
      const { buildNumericKernel } = await import("./numeric_kernel_build.mjs");
      const result = buildNumericKernel(entry, buildKernelDir, { parameterTypes, maxMemoryPages });
      console.log(`Numeric kernel package emitted to: ${result.outDir}`);
      console.log(`Entry: ${result.entry}; binary: ${result.binary}`);
      console.log(
        "Execution: explicit guarded Wasm with original JavaScript fallback; no speedup claim.",
      );
      return;
    }
    if (buildAppDir) {
      const { buildApplication } = await import("./build_application.mjs");
      const appResult = await buildApplication(entry, buildAppDir, {
        target,
        packageRootUrl: packageRoot,
        documentRoot,
        transformModule,
        marchingCubesKernels,
        specializeNumeric: specializeNumeric
          ? { maxMemoryPages, ...(specializeLibraryAll ? { includeLibraryChunks: true } : {}) }
          : false,
        specializeRustCore,
        requireRustWasm: specializeRustCore,
        ...(rustWasmPkgDir ? { rustWasmPkgDir } : {}),
        routeWebGPURenderer,
        routeWebGLRenderer,
        visualPreset,
        ...(visualStaging !== undefined ? { visualStaging } : {}),
        ...(agxLook !== undefined ? { agxLook } : {}),
        ...(dofFocus !== undefined ? { dof: { enabled: true, focusDistance: dofFocus, ...(dofFstop !== undefined ? { fStop: dofFstop } : {}) } } : {}),
        ...(renderScale !== undefined ? { renderScale } : {}),
        ...(idleRefine !== undefined ? { idleRefine: idleRefine !== "off" } : {}),
        ...(shaderF16 !== undefined ? { shaderF16 } : {}),
        ...(adaptiveGovernor !== undefined ? { adaptiveGovernor } : {}),
        ...(motionBlur !== undefined ? { motionBlur } : {}),
        ...(hizCulling !== undefined ? { hizCulling } : {}),
        ...(skyBackdrop ? { skyBackdrop: true } : {}),
        prepareStandaloneLoaders: Boolean(packHtmlFile),
        prepareStandaloneWorkers: Boolean(packHtmlFile),
        networkedImports,
      });
      if (appResult.rendererRoute) {
        const route = appResult.rendererRoute;
        console.log(
          route.routed
            ? `Renderer route: general-webgpu (new backend, retained JS command preparation) for ${route.targets.map((t) => t.exportName).join(", ")}; substituted ${route.substitutedModules.join(", ")}. No speedup claim.`
            : route.surfaceEnhancement
              ? `Three.js retains renderer submission with enhanced built-in materials (${route.reason}).`
              : `Renderer route: unchanged retained upstream (${route.reason}).`,
        );
      }
      console.log(`Runnable application build emitted to: ${appResult.outDir}`);
      console.log(
        `Emitted files (${appResult.emittedFiles.length}): ${appResult.emittedFiles.join(", ")}`,
      );
      console.log(
        `Entry files: ${appResult.entryFiles.join(", ")} (multi-chunk: ${appResult.isMultiChunk})`,
      );
      if (appResult.rustCore) {
        const core = appResult.rustCore;
        console.log(`Rust package ${core.packageSelection}, ${core.wasmBytes} Wasm bytes in directory, loader ${core.initialization}.`);
      }
      if (appResult.numericSpecialization) {
        const report = appResult.numericSpecialization;
        console.log(
          `Numeric specialization: ${report.compiledKernels} kernels, ${report.rewrittenCalls} guarded call sites; report: ${report.reportFile}`,
        );
        const marching = report.libraryKernels?.marchingCubes;
        if (marching?.compiledAddons) {
          console.log(
            `MarchingCubes specialization: ${marching.compiledAddons} pinned addons, ${marching.compiledFieldKernels} field kernels` +
            `${marching.compiledPolygonizers ? " plus polygonization" : ""}, ${marching.compiledBallLoops} batched caller loops.`,
          );
        }
        console.log("Original JavaScript remains the guard/policy fallback; no speedup claim.");
      }

      if (packHtmlFile) {
        appResult.singleHtml = await exportHtml(path.join(appResult.outDir, appResult.htmlFile),
          documentRoot ? appResult.outDir : null);
      }

      if (output) {
        if (appResult.emittedFiles) {
          const colliding = appResult.emittedFiles.find(
            (rel) => path.join(resolvedBuildAppDir, rel) === resolvedOutput,
          );
          if (colliding) {
            console.error(
              `Error: Output path "${output}" collides with emitted application file "${colliding}".`,
            );
            process.exit(1);
          }
        }
        const manifestPayload =
          includeChunkSource || !Array.isArray(appResult.chunks)
            ? appResult
            : {
                ...appResult,
                chunks: appResult.chunks.map((chunk) => {
                  if (typeof chunk?.code !== "string" && chunk?.map === undefined) return chunk;
                  const codeStr = typeof chunk?.code === "string" ? chunk.code : "";
                  const { code: _code, map: _map, ...rest } = chunk;
                  return {
                    ...rest,
                    ...(typeof chunk.code === "string"
                      ? {
                          bytes: Buffer.byteLength(codeStr, "utf8"),
                          sha256: createHash("sha256").update(codeStr, "utf8").digest("hex"),
                        }
                      : {}),
                    sourceOmitted: true,
                  };
                }),
              };
        writeOutputFile(resolvedOutput, JSON.stringify(manifestPayload, null, 2), output);
        console.log(`Application build manifest written to: ${output}`);
      }
      return;
    }

    const { buildModuleGraph } = await import("./module_graph.mjs");
    const bundle = await buildModuleGraph(entry, {
      target,
      packageRootUrl: packageRoot,
      documentRoot,
      transformModule,
    });

    const jsonStr = JSON.stringify(bundle, null, 2);

    if (output) {
      writeOutputFile(resolvedOutput, jsonStr, output);
      console.log(`Module graph bundle written to: ${output}`);
      console.log(
        `Total modules: ${bundle.summary.total_modules}, Static imports: ${bundle.summary.total_static_imports}, Cycles: ${bundle.summary.cycles_count}`,
      );
      if (
        bundle.summary.total_unresolved_native_context_access ||
        bundle.summary.total_unresolved_force_webgl
      ) {
        console.log(
          `Unresolved facts: ${bundle.summary.total_unresolved_native_context_access || 0} context access, ${bundle.summary.total_unresolved_force_webgl || 0} forceWebGL`,
        );
      }
    } else {
      process.stdout.write(jsonStr + "\n");
    }
  } catch (err) {
    console.error(`Ingestion failed: ${err.message}`);
    if (err.span) {
      console.error(`  at line ${err.span.line}, column ${err.span.column}`);
    }
    process.exit(1);
  }
}

main();
