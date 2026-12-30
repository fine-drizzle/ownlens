const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFile, sliceBetween, createPendingApi } = require('./_harness.cjs');

test('H8: overlapping prepend and append preserve updated primaryStart and primaryFetched', async () => {
  const source = readFile('static/app.js');
  const state = { items: [], total: 200, loading: false, loadingPrev: false, loadedStart: 120, error: null };
  const { pending, api } = createPendingApi();
  const laneRef = { current: { multi: false, extraCount: 0, primaryStart: 120, primaryFetched: 180, primaryTotal: 200 } };
  const gen = { current: 1 };
  const scrollRef = { current: { scrollHeight: 400, scrollTop: 0 } };
  const prependAnchorRef = { current: null };
  const lastScrollTopRef = { current: 0 };

  const globals = {
    queryUsed: '', similarTo: null, similarSpace: 'image',
    strictness: 'normal', filters: {}, alpha: 0.7, threshold: 0.35, matchMode: 'explore',
    media: 'all', sort: 'recent', poseLikeFilter: null, personIds: [], personCount: null,
    nudity: '', dateMode: '', dateFrom: '', dateTo: '', dirIds: [], albumIds: [], scopes: [], ocrReady: false,
    URLSearchParams, PAGE: 60, useCallback: fn => fn, compActiveRef: { current: false }, fetchGenRef: gen,
    laneRef, scrollRef, prependAnchorRef, lastScrollTopRef,
    beginFetch() { return ++gen.current; },
    endFetch() {},
    searchLanes() { return { base: new URLSearchParams(), lanes: ['q'] }; },
    api,
    setSearchError(v) { state.error = v; }, setSelection() {},
    setLoading(v) { state.loading = v; }, setLoadingPrev(v) { state.loadingPrev = v; },
    setLoadedStart(v) { state.loadedStart = v; }, setTotal(v) { state.total = v; },
    setItems(v) { state.items = typeof v === 'function' ? v(state.items) : v; },
    setTimelineMonths() {}, setSearchWarnings() {}, setSortApplied() {}, setPoseComparison() {}, setPoseComparisonMode() {},
    toast() {},
  };
  const context = vm.createContext(globals);
  const code = sliceBetween(source, 'const runSearch = useCallback', '// Multi-channel merging deduplicates');
  vm.runInContext(code + '\nthis.search = runSearch;', context);

  // Start append first (snapshots nothing stale permanently), then prepend finishes first
  const appendReq = context.search(180);
  const prependReq = context.search(60, { prepend: true, limit: 60 });
  pending[1].resolve({ items: [{ id: 61 }], total: 200 });
  await prependReq;
  assert.equal(laneRef.current.primaryStart, 60);

  pending[0].resolve({ items: [{ id: 181 }], total: 200, next_offset: 200 });
  await appendReq;
  assert.equal(laneRef.current.primaryStart, 60);
  assert.equal(laneRef.current.primaryFetched, 200);

  // Also check loadNextPage guards on loadingPrev
  assert.match(source, /if \(!canLoadMore \|\| loading \|\| loadingPrev \|\| searchError \|\| loadingMoreRef\.current \|\| loadingPrevRef\.current \|\| !moreAvailable\) return;/);
});

test('L1 & L5: no passive React onWheel with preventDefault and no undefined --text-secondary', () => {
  const playerJs = readFile('static/v2-player.js');
  const axisMapJs = readFile('static/v2-axis-map.js');
  const compCss = readFile('static/composition.css');

  assert.doesNotMatch(playerJs, /onWheel=\{\([^)]*\)\s*=>\s*\{[\s\S]*?preventDefault\(/);
  assert.doesNotMatch(axisMapJs, /onWheel=\{\s*e\s*=>\s*\{[\s\S]*?preventDefault\(/);
  assert.match(playerJs, /addEventListener\("wheel",\s*h,\s*\{\s*passive:\s*false\s*\}\)/);
  assert.match(axisMapJs, /addEventListener\("wheel",\s*h,\s*\{\s*passive:\s*false\s*\}\)/);
  assert.doesNotMatch(compCss, /var\(--text-secondary\)/);
});

test('M6, M11, L3: hotkey cleanup guard, axis-map media-trashed invalidation, and moments broken/401 fixes', () => {
  const settingsJs = readFile('static/v2-settings.js');
  const axisMapJs = readFile('static/v2-axis-map.js');
  const momentsJs = readFile('static/v2-moments.js');

  assert.match(settingsJs, /if \(!saved\) api\.pause_hotkey\(false\);/);
  assert.match(axisMapJs, /window\.addEventListener\("media-trashed",\s*\(\)\s*=>\s*\{\s*maps\.clear\(\);\s*\}\)/);
  assert.match(axisMapJs, /const key = `\$\{lang\}\|\$\{id\}\|\$\{map\}\|\$\{count\}\|\$\{dedupe\}`;/);
  assert.match(momentsJs, /useEffect\(\(\)\s*=>\s*\{\s*setBroken\(false\);\s*\},\s*\[src\]\);/);
  assert.match(momentsJs, /if \(res\.status === 401\)\s*\{\s*window\.dispatchEvent\(new Event\("unauthorized"\)\);/);
});
