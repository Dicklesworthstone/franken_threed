/** Measure completed logical frames with two outstanding credits. A completion
 * may acknowledge later submissions too, but can only retire its own credit. */
export async function measureCompletedFrames({frames, update, complete, now = () => performance.now()}) {
  if (!Number.isSafeInteger(frames) || frames < 1 || frames > 10000) {
    throw new RangeError('Expected 1 to 10000 logical frames');
  }
  const pending = [];
  let credited = 0;
  async function retire() {
    const result = await pending.shift();
    if (!result.ok) throw result.error;
    credited++;
  }
  await complete(); // Exclude earlier application work.
  const start = now();
  for (let frame = 0; frame < frames; frame++) {
    if (pending.length === 2) await retire();
    update(frame);
    // Observe rejections immediately even when an older credit is still pending.
    pending.push(Promise.resolve(complete()).then(() => ({ok: true}), error => ({ok: false, error})));
  }
  while (pending.length) await retire();
  const elapsedMs = now() - start;
  if (!(elapsedMs > 0) || !Number.isFinite(elapsedMs)) throw new Error('Invalid measurement duration');
  return {completedFrames: credited, elapsedMs, completedFramesPerSecond: credited * 1000 / elapsedMs};
}

/** Release the sync on success, failed polling, or context loss. */
export async function completeWebGL2(gl, yieldHost = () => new Promise(resolve => setTimeout(resolve, 0))) {
  const fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
  if (fence === null) throw new Error('Could not create WebGL2 completion fence');
  try {
    gl.flush();
    for (;;) {
      if (gl.isContextLost()) throw new Error('WebGL2 context lost');
      const status = gl.clientWaitSync(fence, 0, 0);
      if (status === gl.ALREADY_SIGNALED || status === gl.CONDITION_SATISFIED) return;
      if (status !== gl.TIMEOUT_EXPIRED) throw new Error('WebGL2 completion fence failed');
      await yieldHost();
    }
  } finally {
    gl.deleteSync(fence);
  }
}
