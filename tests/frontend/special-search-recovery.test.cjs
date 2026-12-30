const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFile, sliceBetween, createPendingApi } = require('./_harness.cjs');

const source = readFile('static/app.js');

function harness(kind) {
  const state = { error: null, items: [{ id: 7 }], loading: false, retry: 0, selection: new Set([7]) };
  const { pending, api } = createPendingApi();
  const gen = { current: 0 };
  let effect;
  const file = { type: 'image/jpeg' };
  const context = {
    URLSearchParams, imageQuery: { file }, frameSearch: null, frameSource: null,
    media: 'all', mediaApi: 'all', momentsQs: '', searchRetry: 0,
    compActive: true, compReady: true, compSig: 'sig', queryUsed: '', filters: {}, alpha: 0.7, threshold: 0.35,
    matchMode: 'explore', personIds: [], personCount: null, nudity: { classes: [] }, dateMode: 'any',
    dateFrom: '', dateTo: '', dirIds: [], albumIds: [], poseLikeFilter: null, scopes: {}, ocrReady: false,
    imageScope: '', libraryQueries: () => [], fetchGenRef: gen,
    useEffect(fn) { effect = fn; },
    beginFetch() { state.error = null; state.loading = true; return ++gen.current; },
    endFetch(id) { if (id === gen.current) state.loading = false; },
    setSearchError(value) { state.error = value; },
    setSelection(value) { state.selection = value; },
    setSearchRetry(fn) { state.retry = fn(state.retry); },
    setItems(value) { state.items = value; },
    setTotal() {}, setSearchWarnings() {}, setNbNotes() {}, setSortApplied() {},
    searchLanes() { return { base: new URLSearchParams(), lanes: ['q'] }; },
    toast() { assert.fail('transient error toast'); },
    api,
    window: { compositionSearch(limit, options) { return new Promise((resolve, reject) => pending.push({ limit, options, resolve, reject })); } },
  };
  const anchor = kind === 'image' ? source.indexOf('// Uploaded query images stay in memory only') : source.indexOf('// ---------- Visual similarity (composition search) ranking ----------');
  const code = sliceBetween(source, 'useEffect(() => {', kind === 'image' ? 'const clearImageQuery' : '// Place a reference into a slot', anchor);
  vm.runInNewContext(code, context);
  return { state, pending, file, start: () => effect(), settle: () => new Promise(resolve => setImmediate(resolve)) };
}

for (const kind of ['image', 'composition']) {
  test(`${kind} failure is persistent and retries the same source`, async () => {
    const h = harness(kind), cleanup = h.start();
    h.pending[0].reject(new Error('503')); await h.settle();
    assert.equal(h.state.error.message, '503');
    assert.equal(h.state.selection.size, 0);
    h.state.error.retry();
    assert.equal(h.state.retry, 1);
    cleanup(); h.start();
    if (kind === 'image') assert.equal(h.pending[1].options.body, h.file);
    else assert.equal(h.pending[1].options.media, 'all');
    h.pending[1].resolve({ items: [{ id: 8 }], total: 1 }); await h.settle();
    assert.equal(h.state.error, null);
    assert.equal(h.state.items[0].id, 8);
  });

  test(`${kind} cancelled failure cannot overwrite a newer search`, async () => {
    const h = harness(kind), cleanup = h.start(); cleanup(); h.start();
    h.pending[1].resolve({ items: [{ id: 8 }], total: 1 }); await h.settle();
    h.pending[0].reject(new Error('old failure')); await h.settle();
    assert.equal(h.state.error, null);
    assert.equal(h.state.items[0].id, 8);
    assert.equal(h.state.loading, false);
  });
}
