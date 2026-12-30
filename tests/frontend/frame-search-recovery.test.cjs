const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFile, effectAfter, createPendingApi } = require('./_harness.cjs');

const source = readFile('static/app.js');

function harness(kind) {
  const state = { error: null, items: [{ id: 7 }], retry: 0, handled: 0, loading: false, selection: new Set([7]) };
  const { pending, api } = createPendingApi();
  const gen = { current: 0 };
  let effect;
  const context = {
    frameSearch: kind === 'initial' ? { videoId: 2, ts: 6.5, live: true } : null,
    frameSource: { videoId: 2, ts: 6.5, live: true },
    media: 'all', mediaApi: 'all', momentsQs: '', frameRefreshTick: 0, searchRetry: 0,
    fetchGenRef: gen, encodeURIComponent, Math,
    useEffect(fn) { effect = fn; },
    beginFetch() { state.error = null; state.loading = true; return ++gen.current; },
    endFetch(id) { if (id === gen.current) state.loading = false; },
    setSearchError(value) { state.error = value; },
    setSelection(value) { state.selection = value; },
    setSearchRetry(fn) { state.retry = fn(state.retry); },
    setItems(value) { state.items = value; },
    setFrameSource(value) { state.frameSource = value; },
    setTotal() {}, setSearchWarnings() {},
    setQ() {}, setQueryUsed() {}, setSimilarTo() {}, persistSearch() {},
    clearImageQuery() {}, setCompActive() {},
    setSimilarSpace() {}, setPoseComparison() {}, setSelected() {},
    onFrameSearchHandled() { state.handled++; },
    toast() { assert.fail('transient error toast'); },
    api,
  };
  const anchor = kind === 'initial' ? '  useEffect(() => {\n    if (!frameSearch)' : '  useEffect(() => {\n    if (!frameSource || frameSearch)';
  vm.runInNewContext(effectAfter(source, anchor), context);
  return { state, pending, gen, start: () => effect(), settle: () => new Promise(resolve => setImmediate(resolve)) };
}

for (const kind of ['initial', 'saved']) {
  test(`${kind} frame failure retries the same timestamp and live mode`, async () => {
    const h = harness(kind), cleanup = h.start();
    h.pending[0].reject(new Error('503')); await h.settle();
    assert.equal(h.state.error.message, '503');
    assert.equal(h.state.selection.size, 0);
    assert.equal(h.state.handled, 0);
    assert.equal(h.state.loading, false);
    h.state.error.retry();
    assert.equal(h.state.retry, 1);
    cleanup(); h.start();
    assert.equal(h.pending[1].url, h.pending[0].url);
    assert.match(h.pending[1].url, /2\/6500.*live=true/);
    h.pending[1].resolve({ items: [{ id: 8 }], total: 1, source: { ts: 6.5 } }); await h.settle();
    assert.equal(h.state.error, null);
    assert.equal(h.state.items[0].id, 8);
    assert.equal(h.state.handled, kind === 'initial' ? 1 : 0);
  });

  for (const cancelled of [true, false]) {
    test(`${kind} stale failure is ignored (cleanup=${cancelled})`, async () => {
      const h = harness(kind), cleanup = h.start();
      if (cancelled) cleanup();
      h.gen.current++;
      h.state.items = [{ id: 8 }]; h.state.loading = false;
      h.pending[0].reject(new Error('old failure')); await h.settle();
      assert.equal(h.state.error, null);
      assert.equal(h.state.items[0].id, 8);
      assert.equal(h.state.loading, false);
    });
  }
}
