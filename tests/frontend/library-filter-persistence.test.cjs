const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFile, sliceBetween, depsEqual } = require('./_harness.cjs');

const appSource = readFile('static/app.js');
const exploreSource = readFile('static/v2-explore.js');

test('Library persists filter changes (including clearing a tag chip) to sessionStorage', () => {
  const readCode = sliceBetween(appSource, 'function readSavedLibrarySearch()', 'function Library(');
  const persistCode = sliceBetween(appSource, '  const persistSearch =', '  const loadPresets =');
  assert.match(persistCode, /useEffect\(\(\)\s*=>\s*\{\s*persistSearch\(\);/);

  const store = new Map([
    ['lis:last-library-search', JSON.stringify({ filters: { '2': 'and' }, q: '' })],
  ]);
  const sessionStorage = {
    getItem: k => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
  };

  let state = {
    q: '', queryUsed: '', similarTo: null, similarSpace: 'image',
    filters: { '2': 'and' }, alpha: 0.7, threshold: 0.35, matchMode: 'explore',
    media: 'all', poseLikeFilter: null, personIds: [], personCount: null,
    nudity: { classes: [] }, sort: 'taken', dateMode: 'any', dateFrom: '', dateTo: '',
    dirIds: [], albumIds: [], editingAlbum: null,
  };
  let slots = [];

  function render() {
    const registered = [];
    const context = vm.createContext({
      ...state,
      sessionStorage,
      useEffect: (fn, deps) => registered.push({ fn, deps }),
    });
    vm.runInContext(readCode + '\n' + persistCode + '\nthis.readSavedLibrarySearch = readSavedLibrarySearch;', context);
    const changed = registered.map((entry, i) => !slots[i] || !depsEqual(entry.deps, slots[i].deps));
    registered.forEach((entry, i) => {
      if (changed[i]) entry.fn();
    });
    slots = registered;
    return context.readSavedLibrarySearch();
  }

  // Initial mount with tag "2" active.
  assert.deepEqual(JSON.parse(JSON.stringify(render().filters)), { '2': 'and' });

  // User clicks × on tag chip -> filters becomes {}.
  state = { ...state, filters: {} };
  const savedAfterClear = render();
  assert.deepEqual(JSON.parse(JSON.stringify(savedAfterClear.filters)), {});

  // User changes sort -> sort persists across navigation/reload.
  state = { ...state, sort: 'added' };
  const savedAfterSort = render();
  assert.equal(savedAfterSort.sort, 'added');
});

test('ExploreView requests batch tag thumbnails and aborts in-flight requests on unmount', async () => {
  const code = sliceBetween(exploreSource, '    const [tagThumbs, setTagThumbs]', '    // ---------- Recent activity');

  const requests = [];
  let cleanup;
  let tagThumbsState = {};
  const context = vm.createContext({
    topTags: [{ id: 2, name: '絲襪', n_matching: 10 }, { id: 3, name: 'CK', n_matching: 5 }],
    topTagsKey: '2,3',
    tagCoverCache: {},
    AbortController,
    useState: init => [tagThumbsState, fn => { tagThumbsState = typeof fn === 'function' ? fn(tagThumbsState) : fn; }],
    useEffect: fn => { cleanup = fn(); },
    api: (url, opts) => new Promise(() => { requests.push({ url, signal: opts?.signal }); }),
  });

  vm.runInContext(code, context);
  assert.equal(requests.length, 1);
  assert.equal(requests[0].url, '/api/explore/tag-covers?ids=2,3');
  assert.equal(requests[0].signal.aborted, false);

  cleanup();
  assert.equal(requests[0].signal.aborted, true);
});
