const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFile, sliceBetween } = require('./_harness.cjs');

const source = readFile('static/v2-player.js');
const code = sliceBetween(source, 'const toggleFs = () =>', 'const onFs = () =>');
const handler = code.slice(0, code.lastIndexOf('useEffect('));

function load(document, element, video, warnings) {
  const ctx = vm.createContext({
    document, colRef: { current: element }, vref: { current: video },
    say: (...args) => warnings.push(args), tr: s => s, Promise,
  });
  vm.runInContext(handler + '\nthis.toggle = toggleFs;', ctx);
  return ctx.toggle;
}

test('uses the native video API synchronously when container fullscreen is disabled', () => {
  let native = 0;
  const warnings = [];
  load(
    { fullscreenEnabled: false },
    { requestFullscreen() { assert.fail(); } },
    { webkitEnterFullscreen() { native++; } },
    warnings,
  )();
  assert.equal(native, 1);
  assert.equal(warnings.length, 0);
});

test('uses container fullscreen and falls back when the browser rejects it', async () => {
  let native = 0, container = 0;
  const warnings = [];
  load(
    { fullscreenEnabled: true },
    { requestFullscreen() { container++; return Promise.reject(new Error('unsupported')); } },
    { webkitEnterFullscreen() { native++; } },
    warnings,
  )();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(container, 1);
  assert.equal(native, 1);
  assert.equal(warnings.length, 0);
});

test('reports failure when neither fullscreen API is available', () => {
  const warnings = [];
  load({}, {}, {}, warnings)();
  assert.equal(warnings.length, 1);
  assert.equal(warnings[0][1], 'warn');
});

test('exits an existing fullscreen session without entering a second one', () => {
  let exited = 0;
  load(
    { fullscreenElement: {}, exitFullscreen() { exited++; return Promise.resolve(); } },
    { requestFullscreen() { assert.fail(); } },
    {},
    [],
  )();
  assert.equal(exited, 1);
});
