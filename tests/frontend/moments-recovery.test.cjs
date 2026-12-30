const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFile, sliceBetween, createPendingApi } = require('./_harness.cjs');

const source = readFile('static/v2-moments.js');

function harness() {
  const { pending, api } = createPendingApi();
  const state = { data: { total: 3, items: [{ id: 1 }] }, error: null, loading: false, reported: [] };
  const context = vm.createContext({
    URLSearchParams, PAGE: 200, q: '', sort: 'recent', reqId: { current: 0 },
    useCallback: fn => fn,
    api,
    setData(value) { state.data = value; },
    setLoading(value) { state.loading = value; },
    setLoadError(value) { state.error = value; },
    onTotal(value) { state.reported.push(value); },
    toast() { assert.fail('failure must be persistent rather than a toast'); },
    rememberItems() {}, writeView() {},
  });
  const code = sliceBetween(source, 'const listParams =', 'const loadMore = useCallback');
  vm.runInContext(code + '\nthis.load = loadRange;', context);
  return { state, pending, load: context.load };
}

test('failed load preserves known data and never reports a zero total', async () => {
  const h = harness(), request = h.load(200);
  h.pending[0].reject(new Error('503 temporarily unavailable'));
  await request;
  assert.equal(h.state.error.message, '503 temporarily unavailable');
  assert.equal(h.state.data.total, 3);
  assert.deepEqual(h.state.reported, []);
  assert.equal(h.state.loading, false);
});

test('successful retry clears the error and updates results', async () => {
  const h = harness(), first = h.load(200);
  h.pending[0].reject(new Error('503')); await first;
  const retry = h.load(h.state.error.target);
  assert.equal(h.state.error, null);
  h.pending[1].resolve({ items: [{ id: 2 }], total: 1 }); await retry;
  assert.equal(h.state.data.items[0].id, 2);
  assert.deepEqual(h.state.reported, [1]);
});

test('an old failure cannot replace newer successful results', async () => {
  const h = harness(), old = h.load(200), current = h.load(200);
  h.pending[1].resolve({ items: [{ id: 2 }], total: 1 }); await current;
  h.pending[0].reject(new Error('old failure')); await old;
  assert.equal(h.state.error, null);
  assert.equal(h.state.data.items[0].id, 2);
  assert.equal(h.state.loading, false);
});
