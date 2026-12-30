const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFile, createReactRuntime } = require('./_harness.cjs');

const guidesSource = readFile('static/v2-guides.js');

function loadGuides({ storageImpl } = {}) {
  const runtime = createReactRuntime();
  const htm = () => () => null;
  htm.bind = () => () => null;
  const ctx = {
    React: runtime.React,
    htm,
    tr: s => s,
    window: { useDialogFocus: () => {} },
    globalThis: null,
  };
  ctx.globalThis = ctx;
  if (storageImpl !== undefined) ctx.localStorage = storageImpl;
  const context = vm.createContext(ctx);
  vm.runInContext(guidesSource, context);
  return { guides: ctx.V2Guides, runtime };
}

function memoryStorage() {
  const map = new Map();
  return {
    getItem: k => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => { map.set(k, String(v)); },
    removeItem: k => { map.delete(k); },
    _map: map,
  };
}

test('hasSeenGuide, markGuideSeen, and resetGuideSeen persist via localStorage', () => {
  const storage = memoryStorage();
  const { guides } = loadGuides({ storageImpl: storage });

  assert.equal(guides.hasSeenGuide('label'), false);
  assert.equal(guides.hasSeenGuide('review'), false);

  guides.markGuideSeen('label');
  assert.equal(guides.hasSeenGuide('label'), true);
  assert.equal(guides.hasSeenGuide('review'), false);
  assert.equal(storage.getItem('lis.guide.seen.label'), '1');

  guides.markGuideSeen('review');
  assert.equal(guides.hasSeenGuide('review'), true);

  guides.resetGuideSeen('label');
  assert.equal(guides.hasSeenGuide('label'), false);
  assert.equal(guides.hasSeenGuide('review'), true);
});

test('guide persistence degrades safely when localStorage is missing or throws', () => {
  const missing = loadGuides({});
  assert.equal(missing.guides.hasSeenGuide('label'), false);
  assert.doesNotThrow(() => missing.guides.markGuideSeen('label'));
  assert.doesNotThrow(() => missing.guides.resetGuideSeen('label'));

  const broken = loadGuides({
    storageImpl: {
      getItem() { throw new Error('blocked'); },
      setItem() { throw new Error('quota'); },
      removeItem() { throw new Error('blocked'); },
    },
  });
  assert.equal(broken.guides.hasSeenGuide('review'), false);
  assert.doesNotThrow(() => broken.guides.markGuideSeen('review'));
  assert.doesNotThrow(() => broken.guides.resetGuideSeen('review'));
});

test('usePageGuide opens on first visit, marks seen on close, stays closed next mount, and reopens', () => {
  const storage = memoryStorage();
  const { guides, runtime } = loadGuides({ storageImpl: storage });

  const owner1 = runtime.createOwner();
  let g1 = runtime.runConverged(owner1, () => guides.usePageGuide('label'));
  assert.equal(g1.open, true);

  g1.closeGuide();
  g1 = runtime.runConverged(owner1, () => guides.usePageGuide('label'));
  assert.equal(g1.open, false);
  assert.equal(guides.hasSeenGuide('label'), true);

  g1.openGuide();
  g1 = runtime.runConverged(owner1, () => guides.usePageGuide('label'));
  assert.equal(g1.open, true);
  runtime.unmountOwner(owner1);

  const owner2 = runtime.createOwner();
  const g2 = runtime.runConverged(owner2, () => guides.usePageGuide('label'));
  assert.equal(g2.open, false);
  runtime.unmountOwner(owner2);

  // Independent page key still opens on first visit
  const owner3 = runtime.createOwner();
  const g3 = runtime.runConverged(owner3, () => guides.usePageGuide('review'));
  assert.equal(g3.open, true);
  runtime.unmountOwner(owner3);
});
