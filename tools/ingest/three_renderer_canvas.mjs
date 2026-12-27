/** Native canvas-session ownership for source CanvasTarget selection.
 *
 * The public target is independent of the canvas currently being submitted.
 * Accepted requests lease their destination until FIFO submission finishes;
 * removing an Inspector preview cannot unconfigure a queued producer.
 * A context requested by the application can precede a drawing session.
 */
import {getGpuCanvasContext, releaseGpuCanvasContext} from './gpu_canvas.mjs';

export function createThreeRendererCanvases(THREE, renderer, canvas, fail, webgl) {
  const mark = element => element.setAttribute?.('data-engine', `three.js r${THREE.REVISION} webgpu`);
  const contextOwner = webgl ? undefined : {mark, keepConfiguration: true};
  if (!webgl) mark(canvas);
  // The WebGL-authored facade also uses these sessions, but its source module
  // does not export CanvasTarget. Keep its existing private canvas state; the
  // native WebGPU facade always uses the actual source CanvasTarget class.
  const initial = typeof THREE.CanvasTarget === 'function' ? new THREE.CanvasTarget(canvas)
    : Object.assign(new THREE.EventDispatcher(), {domElement: canvas, _width: canvas.width, _height: canvas.height,
      _pixelRatio: 1, _viewport: new THREE.Vector4(0, 0, canvas.width, canvas.height),
      _scissor: new THREE.Vector4(0, 0, canvas.width, canvas.height), _scissorTest: false,
      dispose() { this.dispatchEvent({type: 'dispose'}); }});
  renderer._canvasTarget = initial;
  if (!webgl) initial.isDefaultCanvasTarget = true;
  // Source CanvasTarget is authoritative, including direct changes made by
  // Inspector's Viewer. No second copy of viewport or logical size can drift.
  for (const key of ['_width', '_height', '_pixelRatio', '_viewport', '_scissor', '_scissorTest'])
    Object.defineProperty(renderer, key, {configurable: true,
      get() { return this._canvasTarget[key]; }, set(value) { this._canvasTarget[key] = value; }});
  Object.defineProperty(renderer, '_viewportDepth', {configurable: true,
    get() { return [this._viewport.minDepth ?? 0, this._viewport.maxDepth ?? 1]; },
    set(value) { [this._viewport.minDepth, this._viewport.maxDepth] = value; }});

  // Different source targets may wrap the same canvas (Viewer recreates a
  // split target on resize). Its native context still has exactly one owner.
  const entries = new Map();
  const deferredSizes = new Map();
  const onResize = () => { if (renderer._initialized) renderer.backend.updateSize(); };
  if (!webgl) initial.addEventListener('resize', onResize);
  let active = null;
  const fields = ['_session', '_dispatcher', '_hdr', '_sourceCanvasOutput', '_srgbView', '_outputProfileKey', '_canvasOutputKey', '_canvasColorSpace'];
  const validate = (target, canvas = target?.domElement) => {
    if ((target !== initial && !(typeof THREE.CanvasTarget === 'function' && target instanceof THREE.CanvasTarget)) ||
        typeof canvas?.getContext !== 'function')
      fail('SOURCE', 'Expected a pinned source CanvasTarget with a canvas');
    return target;
  };
  const save = () => {
    if (active) for (const field of fields) active[field] = renderer[field];
  };
  function release(selected, disposing = false) {
    // A failed dispatcher or canvas hook must not strand later contexts.
    let failure;
    const finish = operation => {
      try { operation(); } catch (error) { failure ??= {error}; }
    };
    for (const entry of selected) {
      if (entries.get(entry.canvas) !== entry) continue;
      // An earlier unconfigure hook may have accepted work on this canvas.
      entry.retired = true;
      if (!disposing && entry.references) continue;
      finish(() => entry._session?.dispose());
      if (entry.programs) {
        for (const slot of entry.programs.values()) finish(() => retire(slot));
        entry.programs.clear();
      }
      finish(() => releaseGpuCanvasContext(entry.canvas, contextOwner));
      for (const [target, listener] of entry.targets) finish(() => target.removeEventListener('dispose', listener));
      entry.targets.clear();
      entries.delete(entry.canvas);
      deferredSizes.delete(entry.canvas);
      if (active === entry) {
        active = null; renderer._session = null; renderer._dispatcher = null;
      }
    }
    if (failure) throw failure.error;
  }
  function retire(slot) {
    slot.lifetime.abort();
    slot.dispatcher.dispose();
  }
  function forget(target) {
    save();
    // domElement is mutable source state. Retire every session leased through
    // this target, including an accepted destination it no longer points to.
    release([...entries.values()].filter(entry => entry.targets.has(target)));
  }
  function get(target, canvas = target.domElement) {
    validate(target, canvas);
    let entry = entries.get(canvas);
    if (!entry) {
      entry = {canvas, targets: new Map(), references: 0, retired: false,
        _session: null, _dispatcher: null, _hdr: false, _sourceCanvasOutput: false,
        _srgbView: true, _outputProfileKey: null, _canvasOutputKey: null, _canvasColorSpace: 'srgb'};
      entries.set(entry.canvas, entry);
    }
    if (!entry.targets.has(target)) {
      const listener = () => forget(target);
      entry.targets.set(target, listener); target.addEventListener('dispose', listener);
    }
    return entry;
  }
  return {
    contextOwner,
    // The Inspector can alternate a raw MSAA scene and a single-sample
    // output quad every frame. The canvas owns at most one dispatcher for
    // each supported sample count. Only the attachment session is transient.
    nativeFactory(canvas, create) {
      const entry = entries.get(canvas);
      const programs = entry.programs ??= new Map();
      return (device, attachments) => {
        const {format, depthFormat, sampleCount} = attachments;
        let slot = programs.get(sampleCount);
        if (slot?.leased) fail('REENTRANT', 'Canvas programs still in use');
        if (slot && (slot.device !== device || slot.format !== format || slot.depthFormat !== depthFormat ||
            slot.dispatcher.disposed || slot.dispatcher.failed)) {
          programs.delete(sampleCount);
          retire(slot); slot = null;
        }
        if (!slot) {
          const lifetime = new AbortController();
          const dispatcher = create(device, attachments, {signal: lifetime.signal});
          slot = {device, format, depthFormat, dispatcher, lifetime};
          programs.set(sampleCount, slot);
        }
        renderer._dispatcher = slot.dispatcher;
        slot.leased = true;
        // Reopening a session needs the original construction result. An
        // idle wait here would fence the previous frame on every switch.
        return Object.create(slot.dispatcher, {
          whenReady: {value: () => slot.ready ??= slot.dispatcher.whenIdle()},
          dispose: {value() { slot.leased = false; }},
        });
      };
    },
    context(target, configuration) {
      const entry = get(target);
      return getGpuCanvasContext(entry.canvas, contextOwner, configuration);
    },
    select(target) {
      validate(target);
      if (!webgl) renderer._canvasTarget.removeEventListener('resize', onResize);
      renderer._canvasTarget = target;
      if (!webgl) target.addEventListener('resize', onResize);
    },
    noteResize() {
      // CanvasTarget publishes the DOM dimensions and viewport synchronously.
      // Only the next consumer knows which sample count and format to allocate.
      if (!renderer._drain && !renderer._governorPending) return;
      const canvas = renderer._canvasTarget.domElement;
      // The drawing buffer can change and change back before GPU timing
      // resolves, without ever changing the deferred attachment generation.
      if (renderer._governorPending && active?.canvas === canvas && renderer._session &&
          (renderer._session.width !== canvas.width || renderer._session.height !== canvas.height))
        renderer._governorEpoch++;
      if (renderer._drain) deferredSizes.set(canvas, [canvas.width, canvas.height]);
    },
    retain(target, canvas = target.domElement) {
      const entry = get(target, canvas); entry.references++;
      let released = false;
      return () => {
        if (released) return; released = true;
        entry.references--; save();
        if (entry.retired && entry.references === 0) release([entry]);
      };
    },
    activate(target, canvas = target.domElement) {
      const entry = get(target, canvas);
      if (entry !== active) {
        save(); active = entry;
        for (const field of fields) renderer[field] = entry[field];
      }
    },
    resume(target, canvas) {
      if (active?.canvas !== canvas && entries.get(canvas)?._session) this.activate(target, canvas);
    },
    matches(target, width, height, canvas = target.domElement, allowResize = false) {
      return active?.canvas === canvas && renderer._session !== null &&
        (allowResize && !webgl || renderer._session.width === width && renderer._session.height === height) &&
        canvas.width === width && canvas.height === height;
    },
    save,
    retireScene(scene) {
      save();
      // A graph can retire while another canvas is active. Its prepared
      // bridges belong to the canvases that accepted it, not the public target
      // selected at retirement time.
      for (const entry of entries.values()) {
        entry._dispatcher?.retire(scene);
        if (entry.programs) for (const slot of entry.programs.values())
          if (!slot.leased) slot.dispatcher.retire(scene);
      }
    },
    forget,
    resize(target, width, height) {
      save();
      const session = entries.get(target.domElement)?._session;
      // A source resize may occur while another request prepares. Keep source
      // size observable now; the serialized request boundary resizes storage.
      if (session && !renderer._preparing && !renderer._drain) {
        deferredSizes.delete(target.domElement);
        session.resize(width, height);
      } else {
        target.domElement.width = width; target.domElement.height = height;
        if (renderer._drain) deferredSizes.set(target.domElement, [width, height]);
      }
    },
    finishResizes() {
      // The last queued draw may predate the most recent setSize(), even
      // when the application never requests another frame after the resize.
      if (!deferredSizes.size) return;
      save();
      try {
        for (const [canvas, size] of deferredSizes) {
          if (webgl) entries.get(canvas)?._session?.resize(...size);
          else if (canvas.width !== size[0] || canvas.height !== size[1]) [canvas.width, canvas.height] = size;
        }
      } finally { deferredSizes.clear(); }
    },
    async whenIdle(fence) {
      save();
      const waits = [];
      for (const entry of entries.values()) {
        waits.push(entry._session?.whenIdle(fence));
        if (entry.programs) for (const slot of entry.programs.values())
          if (!slot.leased) waits.push(slot.dispatcher.whenIdle(fence));
      }
      await Promise.all(waits);
    },
    dispose() {
      if (!webgl) renderer._canvasTarget.removeEventListener('resize', onResize);
      deferredSizes.clear();
      save();
      release([...entries.values()], true);
    },
  };
}
