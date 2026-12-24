const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFile, sliceBetween, createTimers, createReactRuntime, loadV2Core } = require('./_harness.cjs');

const source = readFile('static/composition.js');
const app = readFile('static/app.js');
const plain = value => JSON.parse(JSON.stringify(value));
const reference = id => ({
  version: `v${id}`, name: `${id}.jpg`,
  axes: {
    overall: { available: true }, scene: { available: true },
    clothing: { available: true, subjects: [11] }, pose: { available: true, subjects: [11] },
    person: { available: true, faces: [21] },
  },
  subjects: [{ subject_id: 11, face_id: 21, person_idx: 0, bbox: [0, 0, 1, 1] }], faces: [],
});

// Evaluate the whole production module. Each renderer owns an independent hook lifetime.
function harness() {
  const pending = [], writes = [], events = [], notices = [];
  const timers = createTimers();
  const runtime = createReactRuntime();
  const saved = {
    v: 1, slots: { scene: { ref: { kind: 'image', image_id: 999 }, priority: 'primary', mode: 'lock', weight: 1 } },
    binding: 'same', media: 'all', applied: true,
  };
  const context = vm.createContext({
    React: runtime.React, htm: { bind: () => () => null },
    tr: (text, args = {}) => text.replace(/\{(\w+)\}/g, (_, key) => args[key]),
    localStorage: {
      getItem: key => key === 'lis.composition.draft' ? JSON.stringify(saved) : null,
      setItem: (key, value) => writes.push({ key, value }),
    },
    sessionStorage: { getItem: () => null, setItem() {} },
    window: { dispatchEvent: event => events.push(event.type) },
    Event: class Event { constructor(type) { this.type = type; } },
    setTimeout: (fn, delay) => timers.setTimeout(fn, delay),
    clearTimeout: id => timers.clearTimeout(id),
    fetch(url, options) {
      return new Promise((resolve, reject) => pending.push({
        url, body: JSON.parse(options.body), reject,
        resolve: value => resolve({ ok: true, status: 200, json: async () => value }),
      }));
    },
  });
  loadV2Core(context);
  Object.assign(context, {
    imageThumbUrl: id => `/thumb/${id}`,
    videoThumbUrl() {},
    fmtTime: String,
  });
  vm.runInContext(source, context);
  // Also exercise the production panel initialization and outer-image reset.
  const panelDefault = sliceBetween(app, 'const defaultViewerPanel =', 'function DetailModal(');
  const panelCode = sliceBetween(app, '  const [panel, setPanel] =', '  const [albumOpen');
  vm.runInContext(panelDefault + '\nthis.usePanel = (imageIdProp) => {' + panelCode
    + '\nreturn {panel, setPanel};};', context);
  Object.assign(context, runtime.React);
  context.window.matchMedia = () => ({ matches: false });

  function renderer(props, panel = false) {
    const owner = runtime.createOwner(props);
    const renderFn = (p) => panel
      ? context.usePanel(p.imageId)
      : context.window.useViewerSimilar({ ...p, say: (text, undo) => notices.push({ text, undo }) });
    const render = (patch = {}) => runtime.runConverged(owner, renderFn, patch);
    render();
    return { render, unmount: () => runtime.unmountOwner(owner), get value() { return owner.result; } };
  }
  async function settle(r) { await runtime.settle(); r.render(); }
  return {
    renderer, settle, runTimers: () => timers.runAll(), pending, writes, events, notices,
    snapshot: () => plain(context.window.compositionSnapshot()),
    compositionSearch: (...args) => context.window.compositionSearch(...args),
    compositionClear: () => context.window.compositionClear(),
  };
}

test('closing an image resets the similar panel before another image opens', () => {
  const h = harness(), a = h.renderer({ imageId: 1 }, true);
  assert.equal(a.value.panel, null);
  a.value.setPanel('sim'); a.render(); assert.equal(a.value.panel, 'sim');
  a.unmount();
  const b = h.renderer({ imageId: 2 }, true);
  assert.equal(b.value.panel, null);
  b.value.setPanel('sim'); b.render({ imageId: 3 });
  assert.equal(b.value.panel, 'sim', 'outer-image navigation preserves the open panel within one session');
});

test('viewer conditions stay local and a new image starts without previous choices or results', async () => {
  const h = harness(), before = h.snapshot();
  const a = h.renderer({ imageId: 1, sessionId: 1, open: true, scope: { label: 'current', queries: ['q=x'] } });
  assert.equal(a.value.filledCount, 0, 'do not inherit the library draft');
  h.pending[0].resolve(reference(1)); await h.settle(a);
  a.value.setMode('parts'); a.render(); await a.value.usePart('scene'); a.render();
  a.value.setDir('scene', 'differ'); a.value.toggleScope(); a.render();
  h.runTimers();
  const preview = h.pending.find(p => p.url === '/api/composition/search');
  assert.equal(preview.body.conditions[0].reference.image_id, 1);
  preview.resolve({ items: [{ id: 7 }], total: 1 }); await h.settle(a);
  assert.equal(a.value.preview.items[0].id, 7);
  assert.deepEqual(h.snapshot(), before);
  assert.equal(h.writes.length, 0, 'preview must not persist the library draft');
  a.unmount();
  const b = h.renderer({ imageId: 2, sessionId: 2, open: false });
  assert.equal(b.value.mode, 'whole');
  assert.equal(b.value.filledCount, 0);
  assert.equal(b.value.scopeOn, true);
  assert.equal(b.value.preview, null);
  assert.equal(b.value.stripOn, false);
  assert.ok(b.value.rows.every(row => !row.filled && row.dir === 'similar'));
});

test('a new outer image resets conditions and ignores the previous pending preview', async () => {
  const h = harness(), view = h.renderer({ imageId: 1, sessionId: 1, open: true });
  h.pending[0].resolve(reference(1)); await h.settle(view);
  view.value.setMode('parts'); view.render(); await view.value.usePart('scene'); view.render();
  h.runTimers(); const old = h.pending.at(-1);
  view.render({ imageId: 2, sessionId: 2, open: false });
  old.resolve({ items: [{ id: 'old' }], total: 1 }); await h.settle(view);
  assert.equal(view.value.filledCount, 0);
  assert.equal(view.value.mode, 'whole');
  assert.equal(view.value.preview, null);
  assert.equal(view.value.previewLoading, false);
});

test('similar-result navigation keeps this session references and apply transfers only its conditions', async () => {
  const h = harness(), view = h.renderer({ imageId: 1, sessionId: 1, open: true });
  h.pending[0].resolve(reference(1)); await h.settle(view);
  view.value.setMode('parts'); view.render(); await view.value.usePart('scene'); view.render();
  view.value.setDir('scene', 'differ'); view.render();
  view.render({ imageId: 2 });
  h.pending.at(-1).resolve(reference(2)); await h.settle(view);
  assert.equal(view.value.rows.find(row => row.axis === 'scene').isOther, true);
  await view.value.usePart('clothing'); view.render();
  assert.equal(await view.value.apply(), true);
  const applied = h.snapshot();
  assert.deepEqual(Object.keys(applied.slots).sort(), ['clothing', 'scene']);
  assert.equal(applied.slots.scene.ref.image_id, 1);
  assert.equal(applied.slots.scene.mode, 'differ');
  assert.equal(applied.slots.clothing.ref.image_id, 2);
  assert.equal(applied.slots.clothing.subject_id, 11);
  assert.equal(applied.applied, true);
  assert.ok(h.events.includes('lis:composition-run'));
});

test('clear and undo work only within the active viewer session', async () => {
  const h = harness(), view = h.renderer({ imageId: 1, sessionId: 1, open: true });
  h.pending[0].resolve(reference(1)); await h.settle(view);
  view.value.setMode('parts'); view.render(); await view.value.usePart('scene'); view.render();
  view.value.clearParts(); view.render();
  assert.equal(view.value.filledCount, 0);
  h.notices.at(-1).undo(); view.render();
  assert.equal(view.value.filledCount, 1);
  view.value.clearParts(); view.render(); const undo = h.notices.at(-1).undo;
  view.render({ imageId: 2, sessionId: 2 }); undo(); view.render();
  assert.equal(view.value.filledCount, 0);
  assert.equal(h.writes.length, 0);
});

test('whole-image apply uses the current photo without inheriting library elements', async () => {
  const h = harness(), view = h.renderer({ imageId: 2, sessionId: 2, open: true });
  h.pending[0].resolve(reference(2)); await h.settle(view);
  assert.equal(await view.value.apply(), true);
  assert.deepEqual(Object.keys(h.snapshot().slots), ['overall']);
  assert.equal(h.snapshot().slots.overall.ref.image_id, 2);
  view.unmount();
  const next = h.renderer({ imageId: 3, sessionId: 3, open: false });
  assert.equal(next.value.filledCount, 0);
  assert.equal(h.snapshot().slots.overall.ref.image_id, 2, 'closing does not clear an applied library query');
});

test('an old mode-switch undo cannot change the next image mode', async () => {
  const h = harness(), view = h.renderer({ imageId: 1, sessionId: 1, open: true });
  h.pending[0].resolve(reference(1)); await h.settle(view);
  view.value.setMode('parts'); view.render(); await view.value.usePart('scene'); view.render();
  view.value.setMode('whole'); view.render(); const undo = h.notices.at(-1).undo;
  view.render({ imageId: 2, sessionId: 2 }); undo(); view.render();
  assert.equal(view.value.mode, 'whole');
  assert.equal(view.value.filledCount, 0);
});

test('compositionSearch rejects with structured empty and not_ready errors', async () => {
  const h = harness();
  assert.equal(h.snapshot().slots.scene.ref.image_id, 999);
  await assert.rejects(
    () => h.compositionSearch(),
    (err) => err && !(err instanceof ReferenceError) && err.code === 'not_ready' && err.axis === 'scene'
  );

  h.compositionClear();
  await assert.rejects(
    () => h.compositionSearch(),
    (err) => err && !(err instanceof ReferenceError) && err.code === 'empty'
  );
});
