// Build-only. Use the repository's pinned decoder, never code supplied by
// the input application. Missing pins leave the normal loader route intact.
import fs from 'node:fs';
import {createHash} from 'node:crypto';
import {runInNewContext} from 'node:vm';
import {readGltfAssets} from './pack_gltf.mjs';
import {bakeDracoOcclusion} from './asset_gi_bake.mjs';

async function pinnedDecoder() {
  const root = new URL('../../upstream/three.js/examples/jsm/libs/draco/gltf/', import.meta.url);
  const wrapper = fs.readFileSync(new URL('draco_wasm_wrapper.js', root));
  const wasmBinary = fs.readFileSync(new URL('draco_decoder.wasm', root));
  const sha = bytes => createHash('sha256').update(bytes).digest('hex');
  if (sha(wrapper) !== '8bb2952d2ba7d67e1414f8df819410cb0434a666be53f671fff75f68843d76f6' ||
      sha(wasmBinary) !== 'a680d927bed9cb864ddbd63521868891af2bfbe755092761b4837487618df8ac') return null;
  const init = runInNewContext(wrapper.toString() + '\nDracoDecoderModule', {TextDecoder});
  return init({wasmBinary});
}

function decode(d, bytes, ids, count, size) {
  const decoder = new d.Decoder(), mesh = new d.Mesh(), input = new d.DecoderBuffer();
  const face = new d.DracoInt32Array(), values = new d.DracoFloat32Array();
  try {
    input.Init(new Int8Array(bytes.buffer, bytes.byteOffset, bytes.length), bytes.length);
    if (!decoder.DecodeBufferToMesh(input, mesh).ok() ||
        mesh.num_points() !== count || mesh.num_faces() * 3 !== size) return null;
    const indices = new Uint32Array(size);
    for (let f = 0; f < size / 3; f++) {
      if (!decoder.GetFaceFromMesh(mesh, f, face)) return null;
      for (let j = 0; j < 3; j++) indices[f * 3 + j] = face.GetValue(j);
    }
    if (indices.some(i => i >= count)) return null;
    const arrays = [indices];
    for (const [key, width] of [['POSITION', 3], ['NORMAL', 3], ['TEXCOORD_0', 2]]) {
      if (!Number.isInteger(ids[key]) || ids[key] < 0) return null;
      const a = decoder.GetAttributeByUniqueId(mesh, ids[key]);
      if (!a?.ptr || a.num_components() !== width || !decoder.GetAttributeFloatForAllPoints(mesh, a, values) ||
          values.size() !== count * width) return null;
      const data = Float32Array.from({length: values.size()}, (_, i) => values.GetValue(i));
      if (!data.every(Number.isFinite)) return null;
      arrays.push(data);
    }
    return arrays;
  } finally {
    for (const value of [values, face, input, mesh, decoder]) d.destroy(value);
  }
}

export async function prepareDracoOcclusion(resources) {
  const table = {};
  let decoder, remaining = 16384, jobs = 64;
  for (const [name, asset] of resources) {
    if (!/\.glb$/i.test(name)) continue;
    try {
      const {model, tail} = readGltfAssets(asset.source, true, (_, reason) => { throw Error(reason); });
      if (tail.length < 8 || tail.readUInt32LE(4) !== 0x004e4942 || model.buffers?.[0]?.uri) continue;
      for (const mesh of model.meshes ?? []) for (const p of mesh.primitives) {
        const ext = p.extensions?.KHR_draco_mesh_compression;
        if (!ext || p.targets || (p.mode ?? 4) !== 4 || Object.keys(p.attributes).length !== 3 ||
            ['POSITION','NORMAL','TEXCOORD_0'].some(k => model.accessors[p.attributes[k]]?.componentType !== 5126)) continue;
        const material = model.materials?.[p.material];
        if (material?.occlusionTexture || (material?.alphaMode ?? 'OPAQUE') !== 'OPAQUE') continue;
        const view = model.bufferViews[ext.bufferView], offset = view.byteOffset ?? 0;
        const count = model.accessors[p.attributes.POSITION].count, size = model.accessors[p.indices]?.count;
        if (!Number.isInteger(count) || count < 3 || count > Math.min(remaining, 1024) ||
            !Number.isInteger(size) || size < 3 || size > 3840 || size % 3 ||
            view.buffer !== 0 || !Number.isSafeInteger(offset) || offset < 0 ||
            !Number.isSafeInteger(view.byteLength) || view.byteLength < 1 || view.byteLength > 65536 ||
            offset + view.byteLength > tail.readUInt32LE(0)) continue;
        if (jobs === 0) return table;
        jobs--;
        remaining -= count;
        decoder ??= await pinnedDecoder();
        if (!decoder) return table;
        const arrays = decode(decoder, tail.subarray(8 + offset, 8 + offset + view.byteLength), ext.attributes, count, size);
        if (!arrays) continue;
        const hash = createHash('sha256');
        for (const array of arrays) hash.update(array);
        const shape = count + '/' + size;
        const key = hash.digest('base64');
        if (table[shape]?.[key]) continue;
        const data = bakeDracoOcclusion(arrays[1], arrays[2], arrays[0]);
        if (data?.some(v => v < 255)) (table[shape] ??= {})[key] = Buffer.from(data).toString('base64');
      }
    } catch {
      // A model the optional preprocessing step cannot read remains the
      // source loader's responsibility, including its original error path.
    }
  }
  return table;
}
