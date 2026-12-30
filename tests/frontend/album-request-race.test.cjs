const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFile, sliceBetween, createPendingApi } = require('./_harness.cjs');

const source = readFile('static/app.js');

function harness() {
  const state = { open: null, history: [], errors: [], selected: 7, playing: { video_id: 2 }, selection: new Set([7]) };
  const effects = [];
  const { pending, api } = createPendingApi();
  const ref = { current: { id: null, generation: 0 } };
  const context = {
    albumRequestRef: ref, open: null, recommendationOpen: false, recommendationFilter: 'all',
    useEffect(fn) { effects.push(fn); },
    useRef(value) { return value && typeof value === 'object' ? ref : { current: value }; },
    useState() { return [null, () => {}]; },
    setOpen(value) { state.open = value; context.open = value; },
    itemsUrl: id => `/albums/${id}`,
    api,
    setAlbumThreshold() {}, setUsesGlobalThreshold() {}, setMediaFilter() {}, setRecommendationFilter() {},
    setOpeningId() {}, setCardMenuId() {}, setDetailMenuOpen() {}, setSelectMode() {}, setSelAlbumMenu() {},
    setSelection(value) { state.selection = value; },
    setSelected(value) { state.selected = value; },
    setPlaying(value) { state.playing = value; },
    setRecommendationSelection() {}, setRecommendationOpen() {}, setRecommendation() {},
    loadAlbums: async () => {}, loadRecommendations: async () => {},
    toast: message => state.errors.push(message),
    window: { history: { state: { view: 'albums' }, pushState(value, unused, url) { state.history.push({ value, url }); } } },
  };
  const albumsAt = source.indexOf('function AlbumsView');
  const code = sliceBetween(source, '  const albumRequestRef =', '// Moments overview', albumsAt);
  vm.runInNewContext(code + '\nthis.close=closeAlbum;', context);
  for (const [name, next] of [['openAlbum', 'changeAlbumSort'], ['refreshOpenAlbum', null]]) {
    const start = source.indexOf(`  const ${name} =`, albumsAt);
    const stop = next ? source.indexOf(`  const ${next} =`, start) : source.indexOf('  useEffect(', start);
    vm.runInNewContext(source.slice(start, stop) + `\nthis.${name}=${name};`, context);
  }
  return { state, pending, open: context.openAlbum, refresh: context.refreshOpenAlbum, close: context.close, unmount: effects[0]() };
}

const details = id => ({ id, name: `Album ${id}`, items: [] });

test('the last requested album wins even if the first responds last', async () => {
  const h = harness(), a = h.open(1), b = h.open(2);
  h.pending[1].resolve(details(2)); await b;
  h.pending[0].resolve(details(1)); await a;
  assert.equal(h.state.open.id, 2);
  assert.deepEqual(h.state.history.map(x => x.value.albumId), [2]);
});

test('leaving the album invalidates pending open and history changes', async () => {
  const h = harness(), a = h.open(1); h.close();
  h.pending[0].resolve(details(1)); await a;
  assert.equal(h.state.open, null);
  assert.equal(h.state.history.length, 0);
});

test('a slower refresh cannot restore an older sort response', async () => {
  const h = harness(), a = h.open(1); h.pending[0].resolve(details(1)); await a;
  const first = h.refresh(1), last = h.refresh(1);
  h.pending[2].resolve({ ...details(1), sort: 'latest' }); await last;
  h.pending[1].resolve({ ...details(1), sort: 'old' }); await first;
  assert.equal(h.state.open.sort, 'latest');
});

test('a refresh from the old album cannot reopen it after a switch', async () => {
  const h = harness(), a = h.open(1); h.pending[0].resolve(details(1)); await a;
  const refresh = h.refresh(1), b = h.open(2); h.pending[2].resolve(details(2)); await b;
  h.pending[1].resolve(details(1)); await refresh; await h.refresh(1);
  assert.equal(h.state.open.id, 2);
  assert.equal(h.pending.length, 3);
});

test('unmounted requests cannot write or show stale errors', async () => {
  const h = harness(), a = h.open(1); h.unmount();
  h.pending[0].reject(new Error('old')); await a;
  assert.equal(h.state.open, null);
  assert.equal(h.state.errors.length, 0);
});

test('switching albums closes media and clears selection before the response', async () => {
  const h = harness(), first = h.open(1); h.pending[0].resolve(details(1)); await first;
  h.state.selection = new Set([7]);
  const request = h.open(2);
  assert.equal(h.state.selected, null);
  assert.equal(h.state.playing, null);
  assert.equal(h.state.selection.size, 0);
  h.pending[1].resolve(details(2)); await request;
  assert.equal(h.state.open.id, 2);
});

test('initial album loading preserves a player restored from browser history', async () => {
  const h = harness(), request = h.open(1, false);
  assert.equal(h.state.selected, 7);
  assert.equal(h.state.playing.video_id, 2);
  h.pending[0].resolve(details(1)); await request;
  assert.equal(h.state.playing.video_id, 2);
});

test('returning to the album list clears open media and selection', () => {
  const h = harness(); h.close();
  assert.equal(h.state.selected, null);
  assert.equal(h.state.playing, null);
  assert.equal(h.state.selection.size, 0);
});
