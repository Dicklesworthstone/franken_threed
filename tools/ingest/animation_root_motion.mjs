/** Translation and rigid root motion for packed animation actions. This module samples
 * explicit clip-local endpoints, never a wall clock. It owns no pose or device.
 * Yaw decomposition and automatic blend-weight policies are not implied.
 */
export class AnimationRootMotionError extends Error {
  constructor(code, message) {
    super(`${code}: ${message}`);
    this.name = "AnimationRootMotionError";
    this.code = code;
  }
}
const fail = (code, message) => {
  throw new AnimationRootMotionError("ANIMATION_ROOT_MOTION_" + code, message);
};
const finite = (value, label) => {
  if (typeof value !== "number" || !Number.isFinite(value)) fail("VALUE", `Invalid ${label}`);
  return value;
};
function fields(value, allowed, label) {
  if (!value || typeof value !== "object" || Array.isArray(value) ||
      Object.keys(value).some(key => !allowed.includes(key))) fail("OPTIONS", `Invalid ${label}`);
}
function numbers(value, length, label) {
  if ((!Array.isArray(value) && !ArrayBuffer.isView(value)) || value.length !== length)
    fail("SHAPE", `Invalid ${label}`);
  if (ArrayBuffer.isView(value)) {
    if (!(value.buffer instanceof ArrayBuffer) || value.buffer.resizable)
      fail("STORAGE", `${label} must use fixed unshared storage`);
    try { new Uint8Array(value.buffer, 0, 0); } catch { fail("STORAGE", `Detached ${label}`); }
  }
  const result = new Array(length);
  for (let i = 0; i < length; i++) result[i] = finite(value[i], label);
  return result;
}
const identity = () => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

function normalize(q) {
  const length = Math.hypot(...q);
  if (!(length > 0) || !Number.isFinite(length)) fail("ROTATION", "Undefined sampled root rotation");
  return q.map(value => value / length);
}
function channelShape(input, rotation) {
  fields(input, ["interpolation", "times", "values"], "root-motion channel");
  const interpolation = input.interpolation ?? "LINEAR";
  if (!["STEP", "LINEAR", "CUBICSPLINE"].includes(interpolation)) fail("INTERPOLATION", "Unknown interpolation");
  const cubic = interpolation === "CUBICSPLINE", count = input.times?.length;
  if (!Number.isSafeInteger(count) || count < (cubic ? 2 : 1) || count > 1048576)
    fail("LIMIT", "Invalid root-motion key count");
  const width = rotation ? 4 : 3;
  return { interpolation, cubic, count, width, components: count * (1 + width * (cubic ? 3 : 1)) };
}
function motionChannel(input, duration, rotation, shape) {
  const { interpolation, cubic, count, width } = shape;
  const times = numbers(input.times, count, "key times"),
    values = numbers(input.values, count * width * (cubic ? 3 : 1), "key values");
  for (let i = 0; i < count; i++) {
    if (times[i] < 0 || times[i] > duration || (i && times[i] <= times[i - 1]))
      fail("KEYS", "Root-motion times must increase within the clip duration");
    if (rotation) {
      const offset = (i * (cubic ? 3 : 1) + (cubic ? 1 : 0)) * width;
      if (Math.abs(Math.hypot(...values.slice(offset, offset + 4)) - 1) > 1e-3)
        fail("ROTATION", "Root rotation keys must be normalized");
    }
  }
  const definition = Object.freeze({ interpolation, times: Object.freeze(times), values: Object.freeze(values) });
  function sample(time) {
    finite(time, "local time");
    if (time < 0 || time > duration) fail("RANGE", "Local time exceeds clip duration");
    let lo = 0, hi = count - 1;
    if (time >= times[hi]) lo = hi;
    else while (lo + 1 < hi) {
      const mid = lo + Math.floor((hi - lo) / 2);
      if (times[mid] <= time) lo = mid; else hi = mid;
    }
    const stride = cubic ? width * 3 : width, left = lo * stride + (cubic ? width : 0);
    if (interpolation === "STEP" || lo === count - 1 || time <= times[0] || time === times[lo]) {
      const result = values.slice(left, left + width);
      return rotation ? normalize(result) : result;
    }
    const span = times[lo + 1] - times[lo], t = (time - times[lo]) / span, right = left + stride;
    const result = new Array(width);
    if (cubic) {
      const t2 = t * t, t3 = t2 * t, h00 = 2 * t3 - 3 * t2 + 1,
        h10 = t3 - 2 * t2 + t, h01 = -2 * t3 + 3 * t2, h11 = t3 - t2;
      for (let i = 0; i < width; i++) result[i] = finite(
        h00 * values[left + i] + h10 * span * values[left + width + i] +
        h01 * values[right + i] + h11 * span * values[right - width + i], "sampled root motion");
    } else if (rotation) {
      let dot = 0;
      for (let i = 0; i < 4; i++) dot += values[left + i] * values[right + i];
      const sign = dot < 0 ? -1 : 1;
      dot = Math.min(1, Math.abs(dot));
      let a = 1 - t, b = t;
      if (1 - dot > Number.EPSILON) {
        const angle = Math.acos(dot), sin = Math.sin(angle);
        a = Math.sin((1 - t) * angle) / sin; b = Math.sin(t * angle) / sin;
      }
      for (let i = 0; i < 4; i++) result[i] = a * values[left + i] + b * sign * values[right + i];
    } else for (let i = 0; i < width; i++)
      result[i] = finite((1 - t) * values[left + i] + t * values[right + i], "sampled translation");
    return rotation ? normalize(result) : result;
  }
  return { definition, sample };
}
function rotate(q, v) {
  const [x, y, z, w] = q, [a, b, c] = v;
  return [
    (1 - 2 * (y*y + z*z)) * a + 2 * (x*y - z*w) * b + 2 * (x*z + y*w) * c,
    2 * (x*y + z*w) * a + (1 - 2 * (x*x + z*z)) * b + 2 * (y*z - x*w) * c,
    2 * (x*z - y*w) * a + 2 * (y*z + x*w) * b + (1 - 2 * (x*x + y*y)) * c,
  ].map(value => finite(value, "rotated root translation"));
}
function compose(a, b) {
  const [x,y,z,w] = a.q, [u,v,s,t] = b.q, translated = rotate(a.q, b.t);
  return { t: translated.map((value, i) => finite(value + a.t[i], "composed root translation")),
    q: normalize([w*u + x*t + y*s - z*v, w*v - x*s + y*t + z*u,
      w*s + x*v - y*u + z*t, w*t - x*u - y*v - z*s]) };
}
function inverse(value) {
  const q = value.q.map((v, i) => i === 3 ? v : -v);
  return { q, t: rotate(q, value.t.map(v => -v)) };
}
function matrix(value) {
  const [x,y,z,w] = value.q;
  return [1-2*(y*y+z*z), 2*(x*y+z*w), 2*(x*z-y*w), 0,
    2*(x*y-z*w), 1-2*(x*x+z*z), 2*(y*z+x*w), 0,
    2*(x*z+y*w), 2*(y*z-x*w), 1-2*(x*x+y*y), 0, ...value.t, 1];
}

/** Copy a translation or rigid-transform track. Keys hold at the clip endpoints.
 * advance() consumes actual monotone travel; once/ping-pong use zero wraps.
 * Rigid cycles compose in traversal order, in logarithmic work even for many loops.
 */
export function createAnimationRootMotionTrack(input, duration, options = {}) {
  fields(options, ["maxComponents"], "root-motion limits");
  const { maxComponents = 16777216 } = options;
  if (!Number.isSafeInteger(maxComponents) || maxComponents < 0 || maxComponents > 16777216)
    fail("LIMIT", "Invalid root-motion component budget");
  const transform = input?.format === "f3d-root-transform-v1";
  fields(input, transform ? ["format", "duration", "translation", "rotation"] :
    ["format", "duration", "interpolation", "times", "values"], "root-motion track");
  finite(duration, "clip duration");
  if (duration < 0 || (!transform && input.format !== "f3d-root-translation-v1") || input.duration !== duration)
    fail("CLIP", "Root motion must match the associated clip duration");
  // Preflight both channels before reading either values array. Controller-wide
  // limits therefore still bound retained motion data, including replacement.
  const translationInput = transform ? input.translation : {
    interpolation: input.interpolation, times: input.times, get values() { return input.values; } };
  const translationShape = channelShape(translationInput, false),
    rotationShape = transform ? channelShape(input.rotation, true) : null;
  const components = translationShape.components + (rotationShape?.components ?? 0);
  if (components > maxComponents) fail("LIMIT", "Root-motion component budget exceeded");
  const translation = motionChannel(translationInput, duration, false, translationShape);
  if (transform) {
    const rotation = motionChannel(input.rotation, duration, true, rotationShape);
    const definition = Object.freeze({ format: input.format, duration,
      translation: translation.definition, rotation: rotation.definition });
    const reference = inverse({ t: translation.sample(0), q: rotation.sample(0) });
    const relative = time => compose({ t: translation.sample(time), q: rotation.sample(time) }, reference);
    const cycle = relative(duration);
    function advance(start, end, wraps = 0, direction = 1) {
      if (!Number.isSafeInteger(wraps) || wraps < 0 || (direction !== 1 && direction !== -1))
        fail("ADVANCE", "Invalid repeat-seam count or direction");
      const a = relative(start), b = relative(end);
      if (wraps === 0 && start === end) return identity();
      let power = direction > 0 ? cycle : inverse(cycle),
        stride = { t: [0,0,0], q: [0,0,0,1] };
      while (wraps) {
        if (wraps % 2) stride = compose(stride, power);
        wraps = Math.floor(wraps / 2);
        if (wraps) power = compose(power, power);
      }
      return matrix(compose(compose(inverse(a), stride), b));
    }
    return Object.freeze({ definition, components, transform, advance });
  }
  const definition = Object.freeze({ format: input.format, duration, ...translation.definition });
  const sample = translation.sample;
  const first = sample(0), last = sample(duration);
  function advance(start, end, wraps = 0, direction = 1) {
    if (!Number.isSafeInteger(wraps) || wraps < 0 || (direction !== 1 && direction !== -1))
      fail("ADVANCE", "Invalid repeat-seam count or direction");
    const a = sample(start), b = sample(end), result = new Array(3);
    for (let i = 0; i < 3; i++) {
      // Do not form a potentially overflowing stride for a non-wrapping segment.
      const seam = wraps === 0 ? 0 : finite((last[i] - first[i]) * wraps * direction, "repeat displacement");
      result[i] = finite(b[i] - a[i] + seam, "root displacement");
    }
    return result;
  }
  return Object.freeze({ definition, components, transform, advance });
}

/** Separate one root's selected translation axes, or full translation/rotation,
 * from a live player's copied
 * clip. The player, clip table, controls and current pose are unchanged. Install
 * result.clip with pose.addClips(), then attach result.rootMotion to its action.
 * Only a forest-root TRS node is admitted: local translation is then model-space
 * motion. Rotation extraction requires both authored channels and all XYZ axes.
 */
export function extractAnimationRootMotion(pose, options = {}) {
  fields(options, ["clip", "node", "axes", "rotation", "name"], "extraction options");
  if (!pose || pose.disposed || typeof pose.snapshotClips !== "function" ||
      typeof pose.snapshotLocalPose !== "function") fail("POSE", "Expected a live animation player");
  const { clip: sourceClip = 0, node, rotation = false,
    axes: inputAxes = rotation ? [true, true, true] : [true, false, true], name } = options;
  if (typeof rotation !== "boolean") fail("OPTIONS", "Rotation extraction must be boolean");
  if (!Number.isSafeInteger(node) || node < 0 || node >= pose.nodeCount) fail("NODE", "Invalid root node");
  if (!Array.isArray(inputAxes) || inputAxes.length !== 3) fail("AXES", "Expected three boolean translation axes");
  const axes = [inputAxes[0], inputAxes[1], inputAxes[2]];
  if (axes.some(value => typeof value !== "boolean") || !axes.some(Boolean))
    fail("AXES", "Select at least one translation axis");
  if (rotation && !axes.every(Boolean)) fail("AXES", "Rotation extraction requires all translation axes");
  if (name !== undefined && (typeof name !== "string" || name.length > 4096)) fail("VALUE", "Invalid clip name");
  const local = pose.snapshotLocalPose();
  if (local.format !== "f3d-local-pose-v1" || local.nodeCount !== pose.nodeCount ||
      local.parents[node] !== -1 || local.matrices.some(entry => entry.node === node))
    fail("NODE", "Root motion requires a forest-root TRS node");
  const snapshot = pose.snapshotClips([sourceClip]);
  const clip = snapshot.clips[0];
  const channel = clip.channels.find(item => item.node === node && item.path === "translation");
  if (!channel) fail("CHANNEL", "Selected clip has no translation channel on this root");
  const rotationChannel = rotation ? clip.channels.find(item => item.node === node && item.path === "rotation") : null;
  if (rotation && !rotationChannel) fail("CHANNEL", "Selected clip has no rotation channel on this root");
  const duration = pose.clips[sourceClip].duration;
  const cubic = channel.interpolation === "CUBICSPLINE", stride = cubic ? 9 : 3;
  const motionValues = channel.values.slice(), reference = channel.values.slice(cubic ? 3 : 0, cubic ? 6 : 3);
  for (let key = 0; key < channel.times.length; key++) {
    for (let slot = 0; slot < (cubic ? 3 : 1); slot++) for (let axis = 0; axis < 3; axis++) {
      const index = key * stride + slot * 3 + axis;
      if (axes[axis]) channel.values[index] = !cubic || slot === 1 ? reference[axis] : 0;
      else motionValues[index] = 0;
    }
  }
  clip.name = name ?? `${clip.name}-in-place`;
  let rootMotion = { format: "f3d-root-translation-v1", duration,
    interpolation: channel.interpolation, times: channel.times.slice(), values: motionValues };
  if (rotation) {
    const cubicRotation = rotationChannel.interpolation === "CUBICSPLINE", width = cubicRotation ? 12 : 4;
    const rotationValues = rotationChannel.values.slice(),
      first = rotationValues.slice(cubicRotation ? 4 : 0, cubicRotation ? 8 : 4);
    for (let key = 0; key < rotationChannel.times.length; key++)
      for (let slot = 0; slot < (cubicRotation ? 3 : 1); slot++)
        for (let component = 0; component < 4; component++)
          rotationChannel.values[key * width + slot * 4 + component] =
            !cubicRotation || slot === 1 ? first[component] : 0;
    rootMotion = { format: "f3d-root-transform-v1", duration,
      translation: { interpolation: channel.interpolation, times: channel.times.slice(), values: motionValues },
      rotation: { interpolation: rotationChannel.interpolation, times: rotationChannel.times.slice(), values: rotationValues } };
  }
  // Admit with the exact same track contract used by the action before returning
  // anything. Return caller-owned arrays, not the internal frozen validation copy.
  createAnimationRootMotionTrack(rootMotion, duration);
  return Object.freeze({ format: "f3d-root-motion-clip-v1", sourceClip, node,
    axes: Object.freeze(axes), rotation, clip, rootMotion });
}

/** Post-compose a three-component translation or a 16-component affine motion
 * matrix with the scene placement. Translation-only motion leaves its linear
 * part unchanged. Transform motion rotates around the extracted first T/R pivot.
 * Returns a frozen independent ordinary array suitable for pose rootMatrix.
 */
export function applyAnimationRootMotion(rootMatrix, displacement) {
  const matrix = rootMatrix == null ? identity() : numbers(rootMatrix, 16, "root matrix");
  if (matrix[3] !== 0 || matrix[7] !== 0 || matrix[11] !== 0 || matrix[15] !== 1)
    fail("MATRIX", "Root matrix must be affine");
  const transform = displacement?.length === 16;
  const delta = numbers(displacement, transform ? 16 : 3, "root displacement");
  if (transform) {
    if (delta[3] !== 0 || delta[7] !== 0 || delta[11] !== 0 || delta[15] !== 1)
      fail("MATRIX", "Root motion must be affine");
    const result = identity();
    for (let column = 0; column < 4; column++) for (let row = 0; row < 3; row++)
      result[column * 4 + row] = finite(
        matrix[row] * delta[column * 4] + matrix[4 + row] * delta[column * 4 + 1] +
        matrix[8 + row] * delta[column * 4 + 2] + (column === 3 ? matrix[12 + row] : 0),
        "placed root transform");
    return Object.freeze(result);
  }
  for (let row = 0; row < 3; row++) matrix[12 + row] = finite(
    matrix[12 + row] + matrix[row] * delta[0] + matrix[4 + row] * delta[1] + matrix[8 + row] * delta[2],
    "placed translation");
  return Object.freeze(matrix);
}
