/** Test-only instrumentation of the pinned r186 webgl_marchingcubes example.
 * Keep the application update, loader, GUI, renderer and geometry on their
 * original source paths. Only the schedule and the destination change. */
export function instrumentH2(source, {compiled = false} = {}) {
  function replaceOnce(anchor, replacement) {
    if (source.split(anchor).length !== 2) throw new Error('Missing or duplicate H2 probe site: ' + anchor);
    source = source.replace(anchor, () => replacement);
  }
  replaceOnce('renderer.setAnimationLoop( animate );', '/* Driven by fixed logical steps. */');
  replaceOnce('timer.connect( document );', `timer.connect( document );
    timer._startTime = 0;
    let logicalFrame = 0, assets;`);
  replaceOnce('timer.update();', 'timer.update( logicalFrame * ( 1000 / 60 ) );');
  replaceOnce('const reflectionCube = ', `assets = new Promise((resolve, reject) => {
      cubeTextureLoader.manager.onLoad = resolve;
      cubeTextureLoader.manager.onError = url => reject(new Error('H2 load failed: ' + url));
    });
    const reflectionCube = `);
  replaceOnce('container.appendChild( renderer.domElement );', `container.appendChild( renderer.domElement );
    globalThis.h2Reference = {
      renderer, assets,
      step() {
        if (document.hidden) throw new Error('Hidden H2 document would freeze the application timer');
        logicalFrame++;
        animate();
      },
      state() { return [logicalFrame, time, current_material, effect.count, effect.geometry.drawRange.count]; },
      inspect() { return {effect, camera, effectController}; },
      offscreen() {
        const target = new ${compiled ? '__f3dH2Target' : 'THREE.WebGLRenderTarget'}(renderer.domElement.width, renderer.domElement.height,
          {colorSpace: renderer.outputColorSpace, samples: 0, depthBuffer: true, stencilBuffer: false});
        renderer.setRenderTarget(target);
        return target;
      }
    };`);
  return source;
}

export function validateH2State(state, expectedFrame) {
  const [frame, time, material, vertices, drawn] = state;
  // H2 defaults to speed 1.0 and scales its 60 Hz timer delta by 0.5.
  if (frame !== expectedFrame || !Number.isFinite(time) || Math.abs(time - frame / 120) > 1e-10 ||
      material !== 'shiny' || !Number.isSafeInteger(vertices) || vertices <= 0 || drawn !== vertices) {
    throw new Error('Unexpected H2 state at frame ' + expectedFrame + ': ' + JSON.stringify(state));
  }
}

/** Capture every public stream before the first yield. A completion fence or
 * even one digest await could hide a deferred write to another attribute. */
export async function captureH2Geometry({effect, camera}) {
  const {start, count} = effect.geometry.drawRange;
  if (start !== 0 || count !== effect.count) throw Error('H2 draw range differs from the published mesh');
  const view = camera.matrixWorld.toArray(), transform = effect.matrixWorld.toArray();
  const entries = ['position', 'normal', 'uv', 'color'].map(async name => {
    const {array, itemSize, version} = effect.geometry.getAttribute(name);
    const bytes = array.subarray(0, itemSize * count);
    const length = bytes.length;
    if (length !== itemSize * count) throw Error('H2 attribute too short: ' + name);
    // SubtleCrypto copies the input bytes on entry.
    const hash = await crypto.subtle.digest('SHA-256', bytes);
    return [name, [version, length, ...new Uint8Array(hash)]];
  });
  return {attributes: Object.fromEntries(await Promise.all(entries)), camera: view, transform};
}

/** Upstream H2 RGB tolerances. Both GL readbacks use the same bottom-left origin. */
export function compareH2Pixels(reference, candidate, width, height) {
  const count = width * height;
  if (!Number.isSafeInteger(count) || count <= 0 || reference.length !== count * 4 || candidate.length !== count * 4) {
    throw new Error('Incomplete H2 pixel readback');
  }
  const colors = new Set();
  let above12 = 0, total = 0;
  for (let p = 0; p < reference.length; p += 4) {
    colors.add(reference[p] * 65536 + reference[p + 1] * 256 + reference[p + 2]);
    const delta = Math.max(Math.abs(reference[p] - candidate[p]), Math.abs(reference[p+1] - candidate[p+1]),
      Math.abs(reference[p+2] - candidate[p+2]));
    if (delta > 12) above12++;
    total += delta;
  }
  const metrics = {fractionAbove12: above12 / count, meanMaxError: total / count};
  if (colors.size < 3 || metrics.fractionAbove12 >= .005 || metrics.meanMaxError >= 1) {
    throw new Error('H2 screen/offscreen mismatch: ' + JSON.stringify(metrics));
  }
  return metrics;
}
