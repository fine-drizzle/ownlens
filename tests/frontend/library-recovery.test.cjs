const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFile, sliceBetween, createPendingApi } = require('./_harness.cjs');

const source = readFile('static/app.js');

function harness() {
  const state = {
    items: [{ id: 7 }], total: 1, selection: new Set(['image:7']),
    error: null, loading: false, loadingPrev: false, loadedStart: 0,
  };
  const { pending, api } = createPendingApi();
  const gen = { current: 0 };
  const globals = {};
  for (const name of ['queryUsed', 'similarTo', 'similarSpace', 'strictness', 'filters', 'alpha', 'threshold', 'matchMode', 'media', 'sort', 'poseLikeFilter', 'personIds', 'personCount', 'nudity', 'dateMode', 'dateFrom', 'dateTo', 'dirIds', 'albumIds', 'scopes', 'ocrReady']) globals[name] = null;
  const scrollRef = { current: { scrollHeight: 400, scrollTop: 0 } };
  const prependAnchorRef = { current: null };
  const lastScrollTopRef = { current: 0 };
  const laneRef = { current: { multi: false, primaryStart: 0, primaryFetched: 1, primaryTotal: 2 } };
  Object.assign(globals, {
    queryUsed: 'query', similarSpace: 'image',
    URLSearchParams, PAGE: 60, useCallback: fn => fn, compActiveRef: { current: false }, fetchGenRef: gen,
    laneRef, scrollRef, prependAnchorRef, lastScrollTopRef,
    beginFetch() {
      prependAnchorRef.current = null;
      lastScrollTopRef.current = 0;
      state.error = null; state.loading = true; state.loadingPrev = false;
      return ++gen.current;
    },
    endFetch(id) { if (id === gen.current) state.loading = false; },
    searchLanes() { return { base: new URLSearchParams(), lanes: ['q'] }; },
    api,
    setSearchError(value) { state.error = value; }, setSelection(value) { state.selection = value; },
    setLoading(value) { state.loading = value; },
    setLoadingPrev(value) { state.loadingPrev = value; },
    setLoadedStart(value) { state.loadedStart = value; },
    setTotal(value) { state.total = value; },
    setItems(value) { state.items = typeof value === 'function' ? value(state.items) : value; },
    setTimelineMonths(value) { state.timeline = value; }, setSearchWarnings() {}, setSortApplied() {}, setPoseComparison() {}, setPoseComparisonMode() {},
    toast() { assert.fail('a failed search needs a persistent error'); },
  });
  const context = vm.createContext(globals);
  const code = sliceBetween(source, 'const runSearch = useCallback', '// Multi-channel merging deduplicates');
  vm.runInContext(code + '\nthis.search=runSearch;', context);
  return { state, pending, laneRef, prependAnchorRef, search: context.search };
}

test('first-page failure invalidates selection and offers a working retry', async () => {
  const h = harness(), first = h.search();
  h.pending[0].reject(new Error('503')); await first;
  assert.equal(h.state.error.offset, 0);
  assert.equal(h.state.selection.size, 0);
  const retry = h.state.error.retry();
  h.pending[1].resolve({ items: [{ id: 8 }], total: 1 }); await retry;
  assert.equal(h.state.error, null);
  assert.equal(h.state.items[0].id, 8);
});

test('failed pagination keeps loaded items and retries the same offset', async () => {
  const h = harness(), more = h.search(1);
  h.pending[0].reject(new Error('503')); await more;
  assert.equal(h.state.items[0].id, 7);
  assert.equal(h.state.selection.size, 1);
  const retry = h.state.error.retry();
  assert.match(h.pending[1].url, /offset=1/);
  h.pending[1].resolve({ items: [{ id: 8 }], total: 2 }); await retry;
  assert.deepEqual(Array.from(h.state.items, i => i.id), [7, 8]);
});

test('stale failure never replaces a newer successful search', async () => {
  const h = harness(), old = h.search(), current = h.search();
  h.pending[1].resolve({ items: [{ id: 8 }], total: 1 }); await current;
  h.pending[0].reject(new Error('old failure')); await old;
  assert.equal(h.state.error, null);
  assert.equal(h.state.items[0].id, 8);
  assert.equal(h.state.loading, false);
});

test('month jump replaces cards and pagination continues from the absolute offset', async () => {
  const h = harness(), request = h.search(120, { replace: true });
  assert.match(h.pending[0].url, /offset=120/);
  h.pending[0].resolve({
    items: [{ id: 88 }], total: 200, next_offset: 180,
    timeline: [{ month: '2020-1', offset: 120 }],
  });
  await request;
  assert.deepEqual(Array.from(h.state.items, i => i.id), [88]);
  assert.equal(h.state.timeline[0].offset, 120);
  assert.equal(h.state.selection.size, 0);
  assert.equal(h.state.loading, false);
  const more = h.search(180);
  assert.match(h.pending[1].url, /offset=180/);
  h.pending[1].resolve({ items: [{ id: 89 }], total: 200, next_offset: 200 });
  await more;
  assert.deepEqual(Array.from(h.state.items, i => i.id), [88, 89]);
});

test('month jump supersedes an in-flight next page', async () => {
  const h = harness(), old = h.search(1), jump = h.search(120, { replace: true });
  h.pending[1].resolve({ items: [{ id: 88 }], total: 200, next_offset: 180 }); await jump;
  h.pending[0].resolve({ items: [{ id: 8 }], total: 200 }); await old;
  assert.deepEqual(Array.from(h.state.items, i => i.id), [88]);
});

test('month jump allows prepending newer pages without clobbering primaryFetched', async () => {
  const h = harness();
  const jump = h.search(120, { replace: true });
  assert.match(h.pending[0].url, /offset=120/);
  h.pending[0].resolve({ items: [{ id: 88 }], total: 200, next_offset: 180 });
  await jump;
  assert.equal(h.state.loadedStart, 120);
  assert.equal(h.laneRef.current.primaryStart, 120);
  assert.equal(h.laneRef.current.primaryFetched, 180);

  const prev = h.search(60, { prepend: true, limit: 60, nudgeUp: true });
  assert.match(h.pending[1].url, /limit=60/);
  assert.match(h.pending[1].url, /offset=60/);
  h.pending[1].resolve({ items: [{ id: 70 }, { id: 88 }], total: 200 });
  await prev;
  assert.deepEqual(Array.from(h.state.items, i => i.id), [70, 88]);
  assert.equal(h.state.loadedStart, 60);
  assert.equal(h.laneRef.current.primaryStart, 60);
  assert.equal(h.laneRef.current.primaryFetched, 180);
  assert.equal(h.state.loadingPrev, false);
  assert.equal(h.prependAnchorRef.current.nudgeUp, true);
});

test('partial prepend reaching offset 0 requests exact limit and reaches start', async () => {
  const h = harness();
  const jump = h.search(24, { replace: true });
  h.pending[0].resolve({ items: [{ id: 25 }], total: 100, next_offset: 84 });
  await jump;

  const prev = h.search(0, { prepend: true, limit: 24 });
  assert.match(h.pending[1].url, /limit=24/);
  assert.match(h.pending[1].url, /offset=0/);
  h.pending[1].resolve({ items: [{ id: 1 }, { id: 2 }], total: 100 });
  await prev;
  assert.deepEqual(Array.from(h.state.items, i => i.id), [1, 2, 25]);
  assert.equal(h.state.loadedStart, 0);
  assert.equal(h.laneRef.current.primaryStart, 0);
});

test('failed prepend to offset 0 keeps loaded items and selection and retries cleanly', async () => {
  const h = harness();
  const jump = h.search(24, { replace: true });
  h.pending[0].resolve({ items: [{ id: 25 }], total: 100, next_offset: 84 });
  await jump;
  h.state.selection = new Set(['image:25']);

  const prev = h.search(0, { prepend: true, limit: 24 });
  h.pending[1].reject(new Error('503'));
  await prev;
  assert.deepEqual(Array.from(h.state.items, i => i.id), [25]);
  assert.equal(h.state.selection.has('image:25'), true);
  assert.equal(h.state.error.replace, false);
  assert.equal(h.state.error.prepend, true);
  assert.equal(h.state.loadingPrev, false);

  const retry = h.state.error.retry();
  assert.match(h.pending[2].url, /limit=24/);
  assert.match(h.pending[2].url, /offset=0/);
  h.pending[2].resolve({ items: [{ id: 1 }], total: 100 });
  await retry;
  assert.equal(h.state.error, null);
  assert.deepEqual(Array.from(h.state.items, i => i.id), [1, 25]);
});
