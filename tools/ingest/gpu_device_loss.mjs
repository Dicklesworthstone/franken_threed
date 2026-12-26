/** One loss observer per native promise, with removable resource subscriptions.
 * GPUDevice.lost cannot be unsubscribed. Direct per-resource continuations keep
 * disposed source graphs alive until the device is lost, even after GPU cleanup.
 */
const observers = new WeakMap();

function deliver(subscription, rejected, value) {
  if (!subscription) return;
  const callback = rejected ? subscription.reject : subscription.fulfill;
  subscription.fulfill = subscription.reject = null;
  callback?.(value);
}

function observer(lost) {
  let record = observers.get(lost);
  if (record) return record;
  record = {subscriptions: new Set(), settled: false, rejected: false, value: undefined};
  observers.set(lost, record);
  const settle = (rejected, value) => {
    record.settled = true; record.rejected = rejected; record.value = value;
    const pending = [...record.subscriptions]; record.subscriptions.clear();
    for (const subscription of pending) {
      try { deliver(subscription, rejected, value); }
      catch (error) {
        // Independent promise reactions do not prevent other owners cleaning
        // up when one callback throws. Preserve that rejected-reaction behavior.
        Promise.reject(error);
      }
    }
  };
  lost.then(value => settle(false, value), error => settle(true, error));
  return record;
}

/** Return an idempotent unsubscribe; neither subscription nor disposal owns the
 * device. Rejected loss promises retain their original reason and error route.
 */
export function subscribeGpuDeviceLoss(lost, fulfill, reject) {
  let record = observer(lost), subscription = {fulfill, reject};
  if (record.settled) {
    const {rejected, value} = record;
    // Subscribing to an already lost device still notifies asynchronously.
    Promise.resolve().then(() => deliver(subscription, rejected, value));
  } else record.subscriptions.add(subscription);
  return () => {
    if (!subscription) return;
    record.subscriptions.delete(subscription);
    subscription.fulfill = subscription.reject = null;
    subscription = record = null;
  };
}

const commonFilters = ['out-of-memory', 'validation'];
const internalFilters = ['out-of-memory', 'internal', 'validation'];

/** Issue one operation synchronously and pop all its device-wide scopes before
 * awaiting anything. Each report can independently reject via failOnError,
 * including while the operation or another report is still pending. Synchronous
 * owners can require a thrown pop to prevent publication in this turn.
 * Pass the matching filter with each error, in reverse push order. */
export function scopedGpuOperation(device, operation, failOnError, {throwOnPop = false, internal = false} = {}) {
  let value, depth = 0, issued = false, failedPop;
  const filters = internal ? internalFilters : commonFilters;
  const reports = [];
  try {
    for (const filter of filters) { device.pushErrorScope(filter); depth++; }
    value = operation();
    issued = true;
  } finally {
    while (depth-- > 0) {
      try { reports.push(Promise.resolve(device.popErrorScope())); }
      catch (error) {
        if (throwOnPop) failedPop ??= {error};
        else reports.push(Promise.reject(error));
      }
    }
    // A synchronous failure must reach the submitter in this turn. Observe
    // any late rejections from the scopes we already opened in that case.
    if (!issued || failedPop) Promise.all(reports).catch(() => {});
  }
  if (failedPop) throw failedPop.error;
  const checks = reports.map((report, i) => report.then(error => {
    if (error) failOnError(error, filters[filters.length - 1 - i]);
  }));
  return {value, checks};
}

export async function checkedGpuOperation(device, operation, failOnError) {
  const {value, checks} = scopedGpuOperation(device, operation, failOnError);
  const [result] = await Promise.all([value, ...checks]);
  return result;
}

/** Wait for one GPU operation while a longer-lived loss or shutdown promise
 * remains pending. A plain Promise.race installs a permanent reaction on that
 * promise on every frame. Share its native reaction and retire this operation's
 * subscription as soon as the operation settles.
 */
export function waitForGpuWork(work, stopped) {
  return new Promise((resolve, reject) => {
    const release = subscribeGpuDeviceLoss(stopped, reject, reject);
    Promise.resolve(work).then(
      value => { release(); resolve(value); },
      error => { release(); reject(error); },
    );
  });
}
