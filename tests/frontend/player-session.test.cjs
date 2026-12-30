const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const { readFile, sliceBetween, createTimers, createPendingApi } = require('./_harness.cjs');

const source = process.env.STATE_AUDIT_PLAYER
  ? fs.readFileSync(process.env.STATE_AUDIT_PLAYER, 'utf8').replace(/\r\n/g, '\n')
  : readFile('static/v2-player.js');

test('playback identity changes reset a session; metadata and cover updates preserve it', () => {
  const code = sliceBetween(source, '  window.VideoPlayerModal = function VideoPlayerModal(props)', '  function VideoPlayerSession(');
  const context = vm.createContext({
    window: {}, VideoPlayerSession() {},
    html(strings, component, key, props) { return { component, key, props }; },
  });
  vm.runInContext(code, context);
  const base = { video: { video_id: 1, name: 'first' }, startTs: 5 };
  const render = patch => context.window.VideoPlayerModal({ ...base, ...patch });
  const a = render({});
  assert.notEqual(render({ video: { video_id: 2 } }).key, a.key);
  assert.notEqual(render({ startTs: 20 }).key, a.key);
  assert.notEqual(render({ bookmarkId: 7 }).key, a.key);
  assert.notEqual(render({ replayMode: 'loop' }).key, a.key);
  assert.equal(render({ video: { ...base.video, name: 'renamed', cover_ts: 9 } }).key, a.key);
});

function frameHarness() {
  let effect, cleanup, state = { ts: 1 };
  const timers = createTimers();
  const { pending, api } = createPendingApi();
  const generation = { current: 0 };
  const code = sliceBetween(source, '    const frameReq = useRef(0);', '    const setLabel =');
  function render(paused, t = 1) {
    cleanup?.();
    vm.runInNewContext(code, {
      paused, t, vid: 1, alive: { current: true },
      useRef: () => generation,
      useEffect: fn => { effect = fn; },
      setFrame: value => { state = value; },
      setTimeout: (fn, delay) => timers.setTimeout(fn, delay),
      clearTimeout: key => timers.clearTimeout(key),
      api,
    });
    cleanup = effect();
  }
  return {
    render, runTimers: () => timers.runAll(), pending, get frame() { return state; },
    settle: () => new Promise(resolve => setImmediate(resolve)),
  };
}

test('resuming playback clears the paused frame and rejects its late response', async () => {
  const h = frameHarness(); h.render(true); h.runTimers(); h.render(false);
  assert.equal(h.frame, null);
  h.pending[0].resolve([{ ts: 1, labels: { '7': 1 } }]); await h.settle();
  assert.equal(h.frame, null);
});

test('seeking hides old labels until the new paused frame arrives', async () => {
  const h = frameHarness(); h.render(true); h.runTimers();
  h.pending[0].resolve([{ ts: 1, labels: { '7': 1 } }]); await h.settle();
  assert.equal(h.frame.ts, 1);
  h.render(true, 20); assert.equal(h.frame, null); h.runTimers();
  h.pending[1].resolve([{ ts: 20, labels: {} }]); await h.settle();
  assert.equal(h.frame.ts, 20);
});

test('a stale frame failure cannot clear the latest paused frame', async () => {
  const h = frameHarness(); h.render(true); h.runTimers(); h.render(true, 20); h.runTimers();
  h.pending[1].resolve([{ ts: 20 }]); await h.settle();
  h.pending[0].reject(new Error('old')); await h.settle();
  assert.equal(h.frame.ts, 20);
});
