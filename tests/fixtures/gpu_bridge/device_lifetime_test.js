import { WebGpuBridgeHost } from "./bridge_runtime.js";

// Exercise the ordinary renderer separately from direct bridge packets.
export async function testRendererDevice(wasm) {
  const THREE = await import("/upstream/three.js/build/three.webgpu.js");
  const { createWebGPURendererClass } = await import("/tools/ingest/three_renderer.mjs");
  const options = { loadRustCore: () => wasm, rustDevice: true };
  // Hold delivery of a real device until after disposal has drained. A
  // cancelled renderer must retire that device without binding its canvas.
  const adapter = await navigator.gpu.requestAdapter();
  const issued = Promise.withResolvers(), deliver = Promise.withResolvers();
  const Pending = createWebGPURendererClass(THREE, { ...options, gpu: { requestAdapter: async () => ({
    features: adapter.features, limits: adapter.limits,
    requestDevice(descriptor) {
      issued.resolve(adapter.requestDevice(descriptor));
      return deliver.promise;
    }
  }) } });
  const prior = new Pending({ canvas: document.createElement("canvas") });
  const stopped = prior.init().catch(error => error);
  const late = await Promise.race([issued.promise, stopped.then(error => { throw error; })]);
  await prior.dispose();
  deliver.resolve(late);
  if ((await stopped).code !== "F3D_RENDERER_DISPOSED" || (await late.lost).reason !== "destroyed" || prior.backend.device)
    throw new Error("Cancelled renderer did not retire its late device");
  const Renderer = createWebGPURendererClass(THREE, options);
  const renderer = new Renderer({ canvas: document.createElement("canvas") });
  const scene = new THREE.Scene(), camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 10);
  camera.position.z = 2;
  const target = new THREE.RenderTarget(8, 8);
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.MeshBasicMaterial());
  scene.add(mesh);
  const errors = [];
  renderer.onError = info => errors.push(info.message);
  try {
    const before = wasm.pump_turns();
    await renderer.init();
    if (wasm.pump_turns() <= before || renderer.info.f3d.devicePreparation !== "rust-wasm-asupersync")
      throw new Error("Renderer did not drive device preparation through the application pump");
    renderer.setRenderTarget(target);
    for (const [r, b] of [[1, 0], [0, 1]]) {
      mesh.material.color.setRGB(r, 0, b);
      await renderer.renderAsync(scene, camera);
      const pixel = await renderer.readRenderTargetPixelsAsync(target, 4, 4, 1, 1);
      if (pixel[0] !== 255 * r || pixel[1] !== 0 || pixel[2] !== 255 * b || pixel[3] !== 255)
        throw new Error(`Unexpected renderer pixel ${pixel}`);
    }
    if (!renderer.info.f3d.rustCore.allocations || errors.length)
      throw new Error(`Expected Rust uniform allocations and clean device, errors: ${errors}`);
    return "Drained cancellation, destroyed late GPUDevice, new renderer on the same pump, Rust allocations and red then blue readbacks";
  } finally {
    renderer.setRenderTarget(null);
    target.dispose();
    mesh.geometry.dispose();
    mesh.material.dispose();
    await renderer.dispose();
  }
}

// Real device requests, rendering and loss. Packet generation stays in Rust;
// device replacement and publication guards are owned by the JS host bridge.
export async function testDeviceReplacement(buildPacket) {
  const host = new WebGpuBridgeHost();
  const devices = new Set();
  const assert = (condition, message) => {
    if (!condition) throw new Error(message);
  };
  const resourceMaps = [
    "buffers",
    "textures",
    "pipelines",
    "bindGroups",
    "bundles",
  ];
  let readbackBuffer;
  const assertEmpty = () => {
    for (const name of resourceMaps)
      assert(host[name].size === 0, `${name} retained old-device residency`);
    assert(!host.bufferEpochs.has(readbackBuffer), "Readback epoch survived device loss");
  };

  async function render() {
    let observed = 0;
    const completion = host.executePacket(buildPacket(true), null, () => {
      assert(!host.errorScopeActive, "Submission observer ran inside shared device error scopes");
      assert(
        host.buffers.has(40) && host.buffers.has(41),
        "Submission observer preceded packet execution",
      );
      observed++;
    });
    assert(observed === 1, "Submission observer did not run synchronously exactly once");
    await completion;
    readbackBuffer = host.buffers.get(40);
    assert(host.bufferEpochs.has(readbackBuffer), "Submitted readback has no epoch");
    const red = await host.readbackBuffer(40, 256 * 64);
    const blue = await host.readbackBuffer(41, 256 * 64);
    const offset = 32 * 256 + 32 * 4;
    assert(
      red[offset] > 200 && red[offset + 2] < 50 && blue[offset + 2] > 200 && blue[offset] < 50,
      "Recreated device did not render red-A/blue-B",
    );
    assert(
      red.deviceGeneration === host.deviceGeneration &&
        blue.deviceGeneration === host.deviceGeneration,
      "Readback has the wrong device generation",
    );
  }

  try {
    // Both begin in the same task, so the first adapter continuation is obsolete.
    const requests = await Promise.allSettled([
      host.negotiateAndCreateDevice(),
      host.negotiateAndCreateDevice(),
    ]);
    if (host.device) devices.add(host.device);
    assert(
      requests[0].status === "rejected" && /superseded/.test(requests[0].reason.message),
      "Older device request published after a newer request started",
    );
    assert(requests[1].status === "fulfilled", "Latest device request failed");
    await render();

    // Fail during scoped command decoding, before submit. A failed preparation
    // must not tell the adapter to publish uploads or clear update ranges.
    const malformed = buildPacket(true).slice();
    new DataView(malformed.buffer, malformed.byteOffset, malformed.byteLength).setUint16(
      16,
      0xffff,
      true,
    );
    let invalidObserved = false;
    const invalid = await host
      .executePacket(malformed, null, () => {
        invalidObserved = true;
      })
      .then(
        () => null,
        (error) => error,
      );
    assert(
      invalid && !invalidObserved,
      "Malformed packet notified submission despite never reaching submit",
    );

    const asyncObserver = await host
      .executePacket(buildPacket(true), null, () => host.executePacket(malformed))
      .then(
        () => null,
        (error) => error,
      );
    assert(
      asyncObserver instanceof TypeError && /synchronously/.test(asyncObserver.message),
      "Async submission observer was accepted or its nested rejection was left unowned",
    );

    const firstDevice = host.device;
    const firstGeneration = host.deviceGeneration;
    await host.negotiateAndCreateDevice();
    devices.add(host.device);
    assert(
      host.device !== firstDevice && host.deviceGeneration > firstGeneration,
      "Device replacement did not change device identity and generation",
    );
    assertEmpty();
    const missing = await host.readbackBuffer(40, 256 * 64).then(
      () => null,
      (error) => error,
    );
    assert(
      missing && /unknown bufferId/.test(missing.message),
      "Old-device buffer remained readable after replacement",
    );
    await render();

    // A real delayed loss of the retired device must leave the new renderer usable.
    const replacement = host.device;
    firstDevice.destroy();
    await firstDevice.lost;
    assert(
      host.device === replacement && host.buffers.size > 0,
      "Retired device loss invalidated its successor",
    );
    await render();

    // Mapping starts before host-owned destruction. Observe rejection immediately to avoid
    // an unhandled promise rejection while awaiting the real device.lost signal.
    const pending = host.readbackBuffer(40, 256 * 64).then(
      () => ({ published: true }),
      (error) => ({ published: false, error }),
    );
    const beforeLoss = host.deviceGeneration;
    host.destroyDevice();
    await replacement.lost;
    const outcome = await pending;
    assert(!outcome.published, "Readback published after its GPU device was destroyed");
    assert(
      host.device === null && host.capabilityRecord === null && host.deviceGeneration > beforeLoss,
      "Active device loss did not invalidate the host",
    );
    assertEmpty();

    await host.negotiateAndCreateDevice();
    devices.add(host.device);
    await render();

    // Loss outside the host is observable through the real device.lost signal.
    // A map may finish before that signal; once notified, residency must be gone.
    const externallyLost = host.device;
    externallyLost.destroy();
    await externallyLost.lost;
    assert(
      host.device === null && host.capabilityRecord === null,
      "External device loss notification did not invalidate the host",
    );
    assertEmpty();
    await host.negotiateAndCreateDevice();
    devices.add(host.device);
    await render();
    return "Real GPU devices: latest request wins; replacement clears residency; retired loss preserves successor; owned destruction rejects pending readback; external loss notification clears residency; recreated device renders Rust red-A/blue-B packet";
  } finally {
    host.destroyDevice();
    for (const device of devices) device.destroy();
  }
}
