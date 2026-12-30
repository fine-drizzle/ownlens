const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFile, sliceBetween, createPendingApi } = require('./_harness.cjs');

const source = readFile('static/app.js');

function harness() {
  const state = { open: { id: 1 }, recommendation: { items: [] }, errors: [], selection: new Set() };
  const { pending, api } = createPendingApi();
  const context = {
    albumRequestRef: { current: { id: 1, generation: 1 } },
    recommendationRequestRef: { current: 0 },
    useCallback: fn => fn,
    setOpen: update => { state.open = update(state.open); },
    setRecommendation: value => { state.recommendation = value; },
    setRecommendationSelection: value => { state.selection = value; },
    api,
    post: api,
    toast: msg => state.errors.push(msg),
  };
  const code = sliceBetween(
    source,
    '  const loadRecommendations =',
    '  const openAlbum =',
    source.indexOf('function AlbumsView'),
  );
  vm.runInNewContext(code + '\nthis.load=loadRecommendations;', context);
  return { state, pending, context, load: context.load };
}

const result = type => ({ status: { state: 'ready' }, total: 1, items: [{ type, id: 1 }] });

test('latest recommendation filter wins with reversed responses', async () => {
  const h = harness(), photo = h.load(1, 'photo'), video = h.load(1, 'video');
  h.pending[1].resolve(result('video')); await video;
  h.pending[0].resolve(result('image')); await photo;
  assert.equal(h.state.recommendation.items[0].type, 'video');
});

test('old album candidates cannot leak into the next album', async () => {
  const h = harness(), a = h.load(1); h.context.albumRequestRef.current = { id: 2, generation: 2 };
  h.pending[0].resolve(result('image')); await a;
  assert.equal(h.state.recommendation.items.length, 0);
});

test('a new filter clears actionable old candidates while loading', async () => {
  const h = harness(); h.state.recommendation = result('image');
  const request = h.load(1, 'video');
  assert.equal(h.state.recommendation.items.length, 0);
  h.pending[0].resolve(result('video')); await request;
});

test('failed recommendations keep an error and clear stale candidates', async () => {
  const h = harness(); h.state.recommendation = result('image');
  const request = h.load(1); h.pending[0].reject(new Error('offline')); await request;
  assert.equal(h.state.recommendation.items.length, 0);
  assert.equal(h.state.recommendation.error, 'offline');
});

test('a closed drawer ignores pending failures', async () => {
  const h = harness(), request = h.load(1); h.context.recommendationRequestRef.current++;
  h.pending[0].reject(new Error('old')); await request;
  assert.equal(h.state.errors.length, 0);
  assert.equal(h.state.recommendation.error, undefined);
});

test('retry fetches the same album and filter after failure', async () => {
  const h = harness(), first = h.load(1, 'video'); h.pending[0].reject(new Error('offline')); await first;
  const retry = h.load(1, 'video'); assert.equal(h.pending[1].url, h.pending[0].url);
  assert.equal(h.state.recommendation.error, undefined);
  h.pending[1].resolve(result('video')); await retry;
  assert.equal(h.state.recommendation.items[0].type, 'video');
});

test('stale failure cannot erase a successful latest filter', async () => {
  const h = harness(), old = h.load(1, 'photo'), latest = h.load(1, 'video');
  h.pending[1].resolve(result('video')); await latest;
  h.pending[0].reject(new Error('old')); await old;
  assert.equal(h.state.recommendation.items[0].type, 'video');
  assert.equal(h.state.recommendation.error, undefined);
});

test('drawer cleanup invalidates requests and closing resets loading status', () => {
  const h = harness(), effects = [];
  Object.assign(h.context, {
    open: { id: 1 }, recommendationOpen: false,
    recommendationFilter: 'all', loadRecommendations: h.load, useEffect: fn => effects.push(fn),
  });
  const code = sliceBetween(
    source,
    '  useEffect(() => {\n    if (open?.id && recommendationOpen)',
    '  useMediaRestored(() => open ? refreshOpenAlbum',
    source.indexOf('function AlbumsView'),
  );
  vm.runInNewContext(code, h.context);
  h.state.recommendation = { status: { state: 'loading' }, items: [], total: 0 };
  const cleanup = effects[0](); assert.equal(h.state.recommendation.status, null);
  const before = h.context.recommendationRequestRef.current; cleanup();
  assert.equal(h.context.recommendationRequestRef.current, before + 1);
});

test('polling keeps the training state visible and loads the current filter until ready', async () => {
  const h = harness(), timers = new Map();
  let timerId = 0, cleanup;
  Object.assign(h.context, {
    open: { id: 1 }, recommendationOpen: true, recommendationFilter: 'video',
    loadRecommendations: h.load,
    useEffect: effect => { cleanup?.(); cleanup = effect(); },
    setTimeout: fn => { timers.set(++timerId, fn); return timerId; },
    clearTimeout: id => timers.delete(id),
  });
  const code = sliceBetween(source,
    '  useEffect(() => {\n    if (!open?.id || !recommendationOpen) return;',
    '\n  useEffect(() => {\n    if (!openAlbumRequest) return;');
  const render = () => {
    h.context.recommendation = h.state.recommendation;
    vm.runInNewContext(code, h.context);
  };
  const running = () => ({ status: { state: 'running' }, items: [], total: 0 });
  h.state.recommendation = running();
  render();
  const first = timers.get(timerId)();
  assert.equal(h.state.recommendation.status.state, 'running');
  assert.match(h.pending[0].url, /media=video/);
  h.pending[0].resolve(running()); await first;
  render();
  const second = timers.get(timerId)();
  h.pending[1].resolve(result('video')); await second;
  render();
  assert.equal(timers.size, 0);
  assert.equal(h.state.recommendation.items[0].type, 'video');
  assert.equal(h.state.open.recommendation.state, 'ready');

  h.state.recommendation = { status: { state: 'stale' }, items: [], total: 0 };
  render();
  assert.equal(timers.size, 0);
});

test('manual retraining queues the album then reads the selected filter', async () => {
  const h = harness(), request = h.load(1, 'photo', { retrain: true });
  assert.equal(h.pending[0].url, '/api/collections/1/recommendations/retrain');
  h.pending[0].resolve({ state: 'queued' });
  await new Promise(resolve => setImmediate(resolve));
  assert.match(h.pending[1].url, /media=photo/);
  h.pending[1].resolve({ status: { state: 'queued' }, items: [], total: 0 });
  await request;
  assert.equal(h.state.recommendation.status.state, 'queued');
});
