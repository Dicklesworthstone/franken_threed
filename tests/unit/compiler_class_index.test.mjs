import assert from 'node:assert/strict';
import {test} from 'node:test';
import {normalClasses,withNormalClassIndex} from '../../tools/ingest/geometry_normals_compile.mjs';

test('specializers share one parse of the current source and own their class maps',()=>{
  const source='class Scene {} class Mesh {}',other='class Mesh {}';
  const first=withNormalClassIndex(source,()=>{
    const a=normalClasses(source),mesh=a.get('Mesh');
    a.delete('Mesh');
    assert.equal(normalClasses(source).get('Mesh'),mesh);
    assert.notEqual(normalClasses(other).get('Mesh'),normalClasses(other).get('Mesh'));
    assert.throws(()=>withNormalClassIndex(other,()=>{
      assert.equal(normalClasses(other).get('Mesh'),normalClasses(other).get('Mesh'));
      throw new Error('failed transform');
    }),/failed transform/);
    assert.equal(normalClasses(source).get('Mesh'),mesh);
    return mesh;
  });
  assert.notEqual(normalClasses(source).get('Mesh'),first);
  assert.notEqual(withNormalClassIndex(source,()=>normalClasses(source).get('Mesh')),first);
});
