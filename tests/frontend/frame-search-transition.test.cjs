const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFile, sliceBetween, effectAfter } = require('./_harness.cjs');

const source = readFile('static/app.js');

const effects = [
  effectAfter(source, '// Uploaded query images stay in memory only'),
  effectAfter(source, '  useEffect(() => {\n    if (!frameSearch)'),
  effectAfter(source, '  useEffect(() => {\n    if (!frameSource || frameSearch)'),
  effectAfter(source, '// ---------- Visual similarity (composition search) ranking ----------'),
];
const clearCode = sliceBetween(source, '  const clearImageQuery =', '  const startImageQuery');

// Run the production effects with React-style dependency cleanup and batched setters.
// Requests remain pending so old image/composition responses can arrive after the frame.
function harness(mode) {
  const file = { type: 'image/jpeg' };
  const image = { file, name: 'source.jpg', key: 'image-1', url: 'blob:source' };
  const state = {
    imageQuery: mode === 'image' ? image : null, frameSearch: null, frameSource: null,
    compActive: mode === 'composition', compReady: true, compSig: 'reference',
    strictness: '寬', media: 'all', searchRetry: 0, frameRefreshTick: 0,
    queryUsed: '', q: '', similarTo: null, similarSpace: 'image',
    poseComparison: null, selected: null,
    filters: {}, alpha: .7, threshold: .35, matchMode: 'explore', personIds: [],
    personCount: null, nudity: { classes: [] }, dateMode: 'any', dateFrom: '', dateTo: '',
    dirIds: [], albumIds: [], poseLikeFilter: null, scopes: {}, ocrReady: false,
    items: [{ id: 'old-result' }], total: 1, searchError: null, loading: false,
  };
  const pending = [], revoked = [], gen = { current: 0 };
  let slots = [], dirty = true;
  const setters = {};
  for (const key of Object.keys(state)) {
    setters['set' + key[0].toUpperCase() + key.slice(1)] = value => {
      const next = typeof value === 'function' ? value(state[key]) : value;
      if (!Object.is(state[key], next)) { state[key] = next; dirty = true; }
    };
  }
  const request = (url, options) => new Promise((resolve, reject) => pending.push({ url, options, resolve, reject }));
  function render() {
    let passes = 0;
    while (dirty) {
      assert.ok(++passes < 20, 'effects converge');
      dirty = false;
      const registered = [];
      const context = vm.createContext({
        ...state, ...setters, fetchGenRef: gen,
        mediaApi: state.media === 'moments' ? 'video' : state.media,
        momentsQs: state.media === 'moments' ? '&moments=1' : '', imageScope: '', libraryQueries: () => [],
        URLSearchParams, encodeURIComponent, Math, Set,
        URL: { revokeObjectURL: url => revoked.push(url) },
        useCallback: fn => fn, useEffect: (fn, deps) => registered.push({ fn, deps }),
        api: request, window: { compositionSearch: (limit, options) => request('composition', options) },
        beginFetch() { state.searchError = null; state.loading = true; return ++gen.current; },
        endFetch(id) { if (id === gen.current) state.loading = false; },
        setCompActive: setters.setCompActive,
        searchLanes() { return { base: new URLSearchParams(), lanes: ['q'] }; },
        onFrameSearchHandled() { setters.setFrameSearch(null); },
        persistSearch() {}, setSearchWarnings() {}, setSelection() {},
        setNbNotes() {}, setSortApplied() {}, toast() {},
      });
      vm.runInContext(clearCode + effects.join('\n'), context);
      const changed = registered.map((entry, i) => !slots[i]
        || entry.deps.some((dep, j) => !Object.is(dep, slots[i].deps[j])));
      registered.forEach((entry, i) => { if (changed[i] && slots[i]?.cleanup) slots[i].cleanup(); });
      slots = registered.map((entry, i) => changed[i]
        ? { ...entry, cleanup: entry.fn() } : slots[i]);
    }
  }
  async function settle() { await new Promise(resolve => setImmediate(resolve)); render(); }
  function change(patch) { Object.assign(state, patch); dirty = true; render(); }
  render();
  return { state, pending, image, revoked, change, settle };
}

for (const mode of ['image', 'composition']) {
  test(`${mode} results yield to a paused frame and cannot return on media changes`, async () => {
    const h = harness(mode);
    const old = h.pending[0];
    h.change({ frameSearch: { videoId: 2, ts: 6.5, live: true } });
    assert.equal(h.state.imageQuery, null);
    assert.equal(h.state.compActive, false);
    assert.equal(h.pending.length, 2, 'only the frame search starts during transition');
    assert.match(h.pending[1].url, /similar-frame\/2\/6500.*media=all.*live=true/);
    h.pending[1].resolve({ items: [{ id: 'frame-result' }], total: 1, source: { ts: 6.5 } });
    await h.settle();
    old.resolve({ items: [{ id: 'stale-image-result' }], total: 1 });
    await h.settle();
    assert.equal(h.state.items[0].id, 'frame-result');
    assert.equal(h.state.loading, false);
    assert.equal(h.state.frameSource.videoId, 2);
    h.change({ media: 'moments' });
    assert.equal(h.pending.length, 3, 'media changes rerun only the frame source');
    assert.match(h.pending[2].url, /similar-frame\/2\/6500.*media=video&moments=1.*live=true/);
    h.pending[2].resolve({ items: [{ id: 'moment-result' }], total: 1 });
    await h.settle();
    assert.equal(h.state.items[0].id, 'moment-result');
    if (mode === 'image') assert.deepEqual(h.revoked, ['blob:source']);
  });
}

test('a failed frame search retries the frame instead of the previous uploaded image', async () => {
  const h = harness('image');
  h.change({ frameSearch: { videoId: 2, ts: 6.5, live: true } });
  h.pending[1].reject(new Error('503'));
  await h.settle();
  assert.equal(h.state.searchError.message, '503');
  h.state.searchError.retry();
  await h.settle();
  assert.equal(h.pending.length, 3);
  assert.equal(h.pending[2].url, h.pending[1].url);
  h.pending[2].resolve({ items: [{ id: 'retried-frame' }], total: 1 });
  await h.settle();
  assert.equal(h.state.items[0].id, 'retried-frame');
  assert.equal(h.state.searchError, null);
});

test('changing media during a pending frame search ignores the previous response', async () => {
  const h = harness('image');
  h.change({ frameSearch: { videoId: 2, ts: 6.5, live: true } });
  h.change({ media: 'photo' });
  assert.equal(h.pending.length, 3);
  assert.match(h.pending[2].url, /similar-frame\/2\/6500.*media=photo/);
  h.pending[2].resolve({ items: [{ id: 'photo-frame' }], total: 1 });
  await h.settle();
  h.pending[1].resolve({ items: [{ id: 'old-media' }], total: 1 });
  await h.settle();
  assert.equal(h.state.items[0].id, 'photo-frame');
});

test('restoring the previous image query cancels a pending frame search', async () => {
  const h = harness('image');
  h.change({ frameSearch: { videoId: 2, ts: 6.5, live: true } });
  h.change({ frameSearch: null, frameSource: null, imageQuery: { ...h.image, url: 'blob:restored' } });
  assert.equal(h.pending.length, 3);
  assert.match(h.pending[2].url, /search\/by-image/);
  assert.equal(h.pending[2].options.body, h.image.file, 'reuse the retained original file');
  h.pending[2].resolve({ items: [{ id: 'restored-image' }], total: 1 });
  await h.settle();
  h.pending[1].resolve({ items: [{ id: 'late-frame' }], total: 1 });
  await h.settle();
  assert.equal(h.state.items[0].id, 'restored-image');
});

test('restoring the previous composition resumes its results', async () => {
  const h = harness('composition');
  h.change({ frameSearch: { videoId: 2, ts: 6.5, live: true } });
  h.pending[1].resolve({ items: [{ id: 'frame-result' }], total: 1 });
  await h.settle();
  h.change({ frameSource: null, compActive: true });
  assert.equal(h.pending.length, 3);
  assert.equal(h.pending[2].url, 'composition');
  h.pending[2].resolve({ items: [{ id: 'restored-composition' }], total: 1 });
  await h.settle();
  assert.equal(h.state.items[0].id, 'restored-composition');
});

test('the user can explicitly apply composition again after a frame search finishes', async () => {
  const h = harness('composition');
  h.change({ frameSearch: { videoId: 2, ts: 6.5, live: true } });
  h.pending[1].resolve({ items: [{ id: 'frame-result' }], total: 1 });
  await h.settle();
  h.change({ compActive: true });
  assert.equal(h.pending.length, 3);
  assert.equal(h.pending[2].url, 'composition');
  h.pending[2].resolve({ items: [{ id: 'new-composition' }], total: 1 });
  await h.settle();
  assert.equal(h.state.items[0].id, 'new-composition');
});
