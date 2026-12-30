const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFile, createTimers, createReactRuntime, loadV2Core } = require('./_harness.cjs');

const compositionSource = readFile('static/composition.js');

const frameResolvePayload = (videoId, ts) => ({
  video_id: videoId,
  ts,
  version: `fv-${videoId}-${ts}`,
  name: `clip-${videoId}.mp4`,
  capture: { ts, created: true, reference: true, errors: [] },
  axes: {
    overall: { available: true },
    scene: { available: true },
    clothing: { available: true, subjects: [101] },
    pose: { available: true, subjects: [101] },
    person: { available: true, faces: [201] },
  },
  subjects: [{ subject_id: 101, face_id: 201, person_idx: 0, bbox: [0.1, 0.1, 0.8, 0.9] }],
  faces: [],
});

function createVideoSimHarness() {
  const requests = [];
  const events = [];
  const notices = [];
  const timers = createTimers();
  const runtime = createReactRuntime();

  const context = vm.createContext({
    React: runtime.React,
    htm: { bind: () => () => null },
    tr: (text, args = {}) => text.replace(/\{(\w+)\}/g, (_, key) => args[key]),
    localStorage: { getItem: () => null, setItem() {} },
    sessionStorage: { getItem: () => null, setItem() {} },
    window: { dispatchEvent: event => events.push(event.type) },
    Event: class Event { constructor(type) { this.type = type; } },
    URLSearchParams,
    setTimeout: (fn, delay) => timers.setTimeout(fn, delay),
    clearTimeout: id => timers.clearTimeout(id),
    fetch(url, options = {}) {
      return new Promise((resolve, reject) => {
        requests.push({
          url,
          method: options.method || 'GET',
          body: options.body ? JSON.parse(options.body) : null,
          reject,
          resolve: value => resolve({ ok: true, status: 200, json: async () => value }),
        });
      });
    },
  });
  loadV2Core(context);
  Object.assign(context, {
    imageThumbUrl: id => `/thumb/${id}`,
    videoThumbUrl: (vid, ts) => `/vthumb/${vid}/${Math.round((ts || 0) * 1000)}`,
    fmtTime: String,
  });
  vm.runInContext(compositionSource, context);

  function mount(props) {
    const owner = runtime.createOwner(props);
    const renderFn = (p) => context.window.useVideoViewerSimilar({
      ...p,
      say: msg => notices.push(msg),
    });
    const render = (patch = {}) => runtime.runConverged(owner, renderFn, patch);
    render();
    return {
      render,
      unmount: () => runtime.unmountOwner(owner),
      get value() { return owner.result; },
    };
  }

  return {
    mount,
    settle: async (h) => { await runtime.settle(); h.render(); },
    runTimers: () => timers.runAll(),
    requests,
    events,
    notices,
    snapshot: () => JSON.parse(JSON.stringify(context.window.compositionSnapshot())),
  };
}

test('cross-media stepping wraps seamlessly across mixed photos and videos', () => {
  const mixed = [
    { type: 'image', id: 1, name: 'a.jpg' },
    { type: 'video', video_id: 1, id: 1, name: 'b.mp4' },
    { type: 'image', id: 2, name: 'c.jpg' },
    { type: 'video', video_id: 2, id: 2, name: 'd.mp4' },
  ];
  const step = (currentType, currentId, delta) => {
    const at = mixed.findIndex(x => currentType === 'video'
      ? x.type === 'video' && Number(x.video_id) === Number(currentId)
      : x.type !== 'video' && Number(x.id) === Number(currentId));
    assert.ok(at >= 0);
    return mixed[(at + delta + mixed.length) % mixed.length];
  };

  assert.deepEqual(step('image', 1, 1), mixed[1]);   // photo -> video (even with colliding numeric id)
  assert.deepEqual(step('video', 1, 1), mixed[2]);   // video -> photo
  assert.deepEqual(step('video', 2, 1), mixed[0]);   // wrap video -> first photo
  assert.deepEqual(step('image', 1, -1), mixed[3]);  // wrap photo -> last video
  assert.deepEqual(step('image', 2, -1), mixed[1]);  // photo -> prev video
});

test('useVideoViewerSimilar defaults to whole-frame search without analyzing axes', async () => {
  const h = createVideoSimHarness();
  const sim = h.mount({
    videoId: 7,
    video: { video_id: 7, name: 'demo.mp4', duration: 60 },
    open: true,
    currentTs: 12.4,
    nearFrame: null,
    err: false,
    replayBlocked: false,
  });

  assert.equal(sim.value.mode, 'whole');
  assert.equal(h.requests.length, 1);
  assert.match(h.requests[0].url, /^\/api\/similar-frame\/7\/12400\?/);
  assert.equal(h.requests.some(r => r.url === '/api/composition/frame'), false);

  h.requests[0].resolve({
    total: 2,
    items: [{ type: 'image', id: 10, name: 'match.jpg' }],
    source: { video_id: 7, ts: 12.4, live: true },
  });
  await h.settle(sim);
  assert.equal(sim.value.preview.total, 2);
  assert.equal(sim.value.preview.items[0].id, 10);
});

test('useVideoViewerSimilar ignores stale whole-frame responses after refresh', async () => {
  const h = createVideoSimHarness();
  const sim = h.mount({
    videoId: 7,
    video: { video_id: 7, name: 'demo.mp4', duration: 60 },
    open: true,
    currentTs: 5,
    nearFrame: null,
  });
  const firstReq = h.requests[0];
  sim.value.searchAt(25, true);
  sim.render({ currentTs: 25 });
  const secondReq = h.requests[1];
  assert.match(secondReq.url, /^\/api\/similar-frame\/7\/25000\?/);

  secondReq.resolve({
    total: 1,
    items: [{ type: 'image', id: 99, name: 'fresh.jpg' }],
    source: { video_id: 7, ts: 25, live: true },
  });
  await h.settle(sim);
  firstReq.resolve({
    total: 9,
    items: [{ type: 'image', id: 1, name: 'stale.jpg' }],
    source: { video_id: 7, ts: 5, live: true },
  });
  await h.settle(sim);

  assert.equal(sim.value.preview.total, 1);
  assert.equal(sim.value.preview.items[0].id, 99);
});

test('useVideoViewerSimilar lazily captures frame for axes and releases unused temp ref on unmount', async () => {
  const h = createVideoSimHarness();
  const sim = h.mount({
    videoId: 7,
    video: { video_id: 7, name: 'demo.mp4', duration: 60 },
    open: true,
    currentTs: 15,
    nearFrame: null,
  });
  h.requests[0].resolve({ total: 0, items: [], source: { video_id: 7, ts: 15, live: true } });
  await h.settle(sim);

  const partPromise = sim.value.usePart('scene');
  const frameReq = h.requests.find(r => r.url === '/api/composition/frame');
  assert.ok(frameReq, 'clicking an axis should trigger lazy /api/composition/frame');
  assert.deepEqual(frameReq.body, { video_id: 7, ts: 15 });

  frameReq.resolve(frameResolvePayload(7, 15));
  await partPromise;
  await h.settle(sim);

  assert.equal(sim.value.mode, 'parts');
  assert.equal(sim.value.filledCount, 1);
  h.runTimers();
  const compSearch = h.requests.find(r => r.url === '/api/composition/search');
  assert.ok(compSearch);
  compSearch.resolve({ total: 3, items: [{ type: 'image', id: 55, name: 'scene.jpg' }] });
  await h.settle(sim);
  assert.equal(sim.value.preview.total, 3);

  sim.unmount();
  const releaseReq = h.requests.find(r => r.url === '/api/composition/frame/release');
  assert.ok(releaseReq, 'unmounting should release unused temporary reference frames');
  assert.deepEqual(releaseReq.body, { video_id: 7, ts: 15 });
});
