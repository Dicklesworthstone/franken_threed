/** Measure completed logical frames with two outstanding credits. A completion
 * may acknowledge later submissions too, but can only retire its own credit.
 * When `trace: true`, also records per-frame `{frame, submit_ts, ack_ts, credits, api}`
 * events and `maxObservedInFlight` (default false preserves compact output).
 * checkOnly exercises the same credits without sampling a clock or reporting rates. */
export async function measureCompletedFrames({frames, update, complete, now = () => performance.now(), trace = false, api = 'unknown', checkOnly = false}) {
  if (!Number.isSafeInteger(frames) || frames < 1 || frames > 10000) {
    throw new RangeError('Expected 1 to 10000 logical frames');
  }
  const pending = [];
  const events = trace && !checkOnly ? [] : null;
  let credited = 0;
  let maxObservedInFlight = 0;
  async function retire() {
    const entry = pending.shift();
    const result = await entry.promise;
    if (!result.ok) throw result.error;
    credited++;
    if (events) {
      events.push({
        frame: entry.frame,
        submit_ts: entry.submitTs,
        ack_ts: result.ackTs,
        credits: 2 - pending.length,
        api,
      });
    }
  }
  await complete(); // Exclude earlier application work.
  const start = checkOnly ? 0 : now();
  if (!Number.isFinite(start)) throw new Error('Invalid measurement start');
  function timestamp() {
    const t = now();
    return Number.isFinite(t) ? t - start : NaN;
  }
  for (let frame = 0; frame < frames; frame++) {
    if (pending.length === 2) await retire();
    const submitTs = events ? timestamp() : 0;
    update(frame);
    // Observe rejections immediately even when an older credit is still pending.
    const promise = Promise.resolve(complete()).then(
      () => ({ok: true, ackTs: events ? timestamp() : 0}),
      error => ({ok: false, error}),
    );
    pending.push({frame, submitTs, promise});
    if (pending.length > maxObservedInFlight) maxObservedInFlight = pending.length;
  }
  while (pending.length) await retire();
  if (checkOnly) return {completedFrames: credited, maxObservedInFlight};
  const elapsedMs = timestamp();
  if (!(elapsedMs > 0) || !Number.isFinite(elapsedMs)) throw new Error('Invalid measurement duration');
  const summary = {completedFrames: credited, elapsedMs, completedFramesPerSecond: credited * 1000 / elapsedMs};
  if (trace) {
    for (const {frame, submit_ts, ack_ts} of events) {
      if (!(0 <= submit_ts && submit_ts <= ack_ts && ack_ts <= elapsedMs)) {
        throw new Error(`Invalid completion timestamps for frame ${frame}`);
      }
    }
    summary.api = api;
    summary.maxObservedInFlight = maxObservedInFlight;
    summary.events = events;
  }
  return summary;
}

/** Acknowledge a WebGPU queue high-water mark via `queue.onSubmittedWorkDone()`. */
export function completeWebGPU(device) {
  if (!device?.queue || typeof device.queue.onSubmittedWorkDone !== 'function') {
    return Promise.reject(new Error('WebGPU device.queue.onSubmittedWorkDone is unavailable'));
  }
  return device.queue.onSubmittedWorkDone();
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
