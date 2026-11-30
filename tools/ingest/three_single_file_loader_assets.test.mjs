import assert from 'node:assert/strict';
import fs from 'node:fs';
import {createRequire} from 'node:module';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {parse} from 'acorn';
import {buildApplication} from './build_application.mjs';
import {packHtml} from './pack_html.mjs';
import {findThreeLoaderRequests} from './three_loader_assets.mjs';

const upstream = new URL('../../upstream/three.js/', import.meta.url);
const loaders = new URL('examples/jsm/loaders/', upstream);
const files = {
  'shape.svg': 'models/svg/hexagon.svg',
  'model.amf': 'models/amf/rook.amf',
  'mesh.md2': 'models/md2/ogro/ogro.md2',
  'motion.mdd': 'models/mdd/cube.mdd',
  'image.tif': 'textures/tiff/crate_uncompressed.tif',
  'map.pvr': 'textures/compressed/disturb_4bpp_rgb.pvr',
  'lut.png': 'luts/NeutralLUT.png',
};
const types = ['SVGLoader', 'AMFLoader', 'MD2Loader', 'MDDLoader', 'TIFFLoader', 'PVRLoader', 'LUTImageLoader'];

function application(base, includeTiff = true) {
  const loaders = types.filter(type => includeTiff || type !== 'TIFFLoader');
  return loaders.map(type => `import {${type}} from ${JSON.stringify(base + type + '.js')};`).join('\n') + `
    globalThis.runLoaders = async function() {
      const svg = new SVGLoader().setPath('assets/');
      svg.defaultDPI = 96; svg.defaultUnit = 'mm';
      const drawing = await svg.loadAsync('shape.svg');
      const model = await new AMFLoader().setPath('assets/').loadAsync('model.amf');
      const geometry = await new MD2Loader().setPath('assets/').loadAsync('mesh.md2');
      const motion = await new MDDLoader().setPath('assets/').loadAsync('motion.mdd');
      ${includeTiff ? "const pixels = await new TIFFLoader().setPath('assets/').loadAsync('image.tif');" : ''}
      const mipmaps = await new PVRLoader().setPath('assets/').loadAsync('map.pvr');
      const colors = new LUTImageLoader().setPath('assets/'); colors.flip = true;
      const lut = await colors.loadAsync('lut.png');
      const positions = [];
      model.traverse(object => {if (object.isMesh) positions.push(object.geometry.attributes.position.count);});
      return {
        curves: drawing.paths.flatMap(shape => shape.subPaths.map(path => path.getPoints().map(p => p.toArray()))),
        positions,
        geometry: [geometry.attributes.position.count, geometry.morphAttributes.position.length, geometry.animations.map(clip => clip.name)],
        motion: [motion.clip.duration, motion.morphTargets.length, [...motion.morphTargets[0].array]],
        ${includeTiff ? 'pixels: [pixels.image.width, pixels.image.height, [...pixels.image.data.subarray(0,128)]],' : ''}
        mipmaps: mipmaps.mipmaps.map(mip => [mip.width, mip.height, [...mip.data.subarray(0,128)]]),
        lut: [lut.size, [...lut.texture3D.image.data.subarray(0,128)]],
      };
    };`;
}

test('finite loader discovery follows scalar parse settings and six PVR faces, retaining opaque calls', () => {
  const resolveModule = specifier => new URL(specifier, loaders).href;
  const discover = source => findThreeLoaderRequests(parse(source, {ecmaVersion: 'latest', sourceType: 'module'}), {resolveModule});
  assert.deepEqual(discover(application(loaders.href)).map(r => r.url),
    Object.keys(files).map(name => 'assets/' + name));
  const font = `import {TTFLoader} from './TTFLoader.js'; const font = new TTFLoader().setPath('fonts/');
    font.reversed = true; font.loadAsync('type%20%23.ttf?rev=1#glyphs');`;
  assert.deepEqual(discover(font).map(r => r.url), ['fonts/type%20%23.ttf?rev=1#glyphs']);
  const cube = `import {PVRLoader} from './PVRLoader.js'; const faces=['r','l','t','b','f','k'];`;
  assert.equal(discover(cube + `new PVRLoader().load(faces);`).length, 6);
  assert.deepEqual(discover(cube + `mutate(faces); new PVRLoader().load(faces);`), []);
  const svg = `import {SVGLoader} from './SVGLoader.js';const svg=new SVGLoader();`;
  assert.deepEqual(discover(svg + `svg.defaultUnit = () => svg.setPath('moved/'); svg.load('x.svg');`), []);
  assert.deepEqual(discover(svg + `leak(svg); svg.load('x.svg');`), []);
  assert.deepEqual(discover(`import {TTFLoader} from 'file:///other/TTFLoader.js'; new TTFLoader().load('x.ttf');`), []);
});

test('relocated loaders retain their assets and self-contained parsers pack offline', async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-single-file-loaders-'));
  const source = path.join(dir, 'source'), out = path.join(dir, 'out'), deployed = path.join(dir, 'deployed');
  fs.mkdirSync(path.join(source, 'assets'), {recursive: true});
  for (const [name, original] of Object.entries(files))
    fs.copyFileSync(new URL('examples/' + original, upstream), path.join(source, 'assets', name));
  const html = '<script type="module" src="./app.mjs"></script>';
  fs.writeFileSync(path.join(source, 'index.html'), html);
  fs.writeFileSync(path.join(source, 'app.mjs'), application(loaders.href));
  await buildApplication(path.join(source, 'index.html'), out, {prepareStandaloneLoaders: true});
  fs.renameSync(out, deployed);
  for (const name of Object.keys(files)) assert.deepEqual(
    fs.readFileSync(path.join(deployed, 'assets', name)), fs.readFileSync(path.join(source, 'assets', name)), name);
  // Pinned UTIF also exports a page-image replacement API with a live XHR.
  // Preserve this library in the ordinary build and the packer's host boundary.
  assert.throws(() => packHtml(path.join(deployed, 'index.html'), path.join(dir, 'tiff.html')),
    error => error.code === 'HOST_RESOURCE' && /XMLHttpRequest/.test(error.message));
  fs.writeFileSync(path.join(source, 'app.mjs'), application(loaders.href, false));
  const selfContained = path.join(dir, 'self-contained');
  await buildApplication(path.join(source, 'index.html'), selfContained, {prepareStandaloneLoaders: true});
  const packed = path.join(dir, 'offline.html');
  packHtml(path.join(selfContained, 'index.html'), packed);
  fs.renameSync(selfContained, selfContained + '-unavailable');

  // Opt in to native XML, image, canvas and font decoding in a real browser.
  await t.test('pinned parsers agree across source, relocated modules and offline HTML', {skip: !process.env.CHROMIUM_PATH}, async () => {
    const {chromium} = createRequire(process.env.PLAYWRIGHT_MODULE_DIR ?? '/opt/node-tools/node_modules/')('playwright');
    const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH, args: ['--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage']});
    async function run(profile) {
      const context = await browser.newContext({offline: profile === 'offline'});
      try {
        const page = await context.newPage(), external = [];
        const origin = 'http://app.example.test';
        page.on('request', req => {if (profile === 'offline' && /^https?:/.test(req.url())) external.push(req.url());});
        if (profile !== 'offline') await page.route(origin + '/**', async route => {
          const uri = decodeURIComponent(new URL(route.request().url()).pathname);
          if (profile === 'source' && uri === '/index.html') return route.fulfill({contentType:'text/html',
            body:'<script type="importmap">{"imports":{"three":"/upstream/build/three.module.js"}}</script>' + html});
          if (profile === 'source' && uri === '/app.mjs') return route.fulfill({contentType:'text/javascript', body: application('/upstream/examples/jsm/loaders/')});
          const file = uri.startsWith('/upstream/') ? fileURLToPath(new URL(uri.slice(10), upstream)) :
            path.join(profile === 'source' ? source : deployed, uri);
          if (!fs.existsSync(file)) return route.fulfill({status:404});
          const type = /\.m?js$/.test(file) ? 'text/javascript' : file.endsWith('.html') ? 'text/html' :
            file.endsWith('.png') ? 'image/png' : 'application/octet-stream';
          return route.fulfill({contentType:type, body:fs.readFileSync(file)});
        });
        await page.goto(profile === 'offline' ? pathToFileURL(packed).href : origin + '/index.html');
        await page.waitForFunction(() => typeof globalThis.runLoaders === 'function');
        const result = await page.evaluate(() => globalThis.runLoaders());
        assert.deepEqual(external, []);
        return result;
      } finally { await context.close(); }
    }
    try {
      const original = await run('source');
      for (const value of Object.values(original)) assert.ok(value.length > 0);
      assert.ok(original.geometry[0] && original.geometry[1] && original.motion[1] && original.lut[0]);
      fs.renameSync(source, source + '-unavailable');
      assert.deepEqual(await run('relocated'), original);
      fs.renameSync(deployed, deployed + '-unavailable');
      const {pixels, ...selfContainedResult} = original;
      assert.ok(pixels[0] > 0 && pixels[1] > 0 && pixels[2].length > 0);
      assert.deepEqual(await run('offline'), selfContainedResult);
    } finally { await browser.close(); }
  });
});


test('TrueType fonts relocate while the source OpenType CDN dependency stays explicit', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-ttf-deployment-'));
  const source = path.join(dir, 'source'), out = path.join(dir, 'out');
  fs.mkdirSync(path.join(source, 'fonts'), {recursive: true});
  const original = new URL('examples/fonts/ttf/kenpixel.ttf', upstream);
  fs.copyFileSync(original, path.join(source, 'fonts', 'type #.ttf'));
  fs.writeFileSync(path.join(source, 'index.html'), '<script type="module" src="./font.mjs"></script>');
  fs.writeFileSync(path.join(source, 'font.mjs'), `import {TTFLoader} from ${JSON.stringify(new URL('TTFLoader.js', loaders).href)};
    const font = new TTFLoader().setPath('fonts/'); font.reversed = true;
    globalThis.readFont = () => font.loadAsync('type%20%23.ttf?rev=1#glyphs');`);
  await buildApplication(path.join(source, 'index.html'), out);
  assert.deepEqual(fs.readFileSync(path.join(out, 'fonts', 'type #.ttf')), fs.readFileSync(original));
  assert.throws(() => packHtml(path.join(out, 'index.html'), path.join(dir, 'font.html')),
    error => error.code === 'EXTERNAL_RESOURCE' && /opentype/.test(error.message));
});
