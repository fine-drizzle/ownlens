const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const { readFile, sliceBetween, createPendingApi, createReactRuntime } = require('./_harness.cjs');

const source = process.env.STATE_AUDIT_APP
  ? fs.readFileSync(process.env.STATE_AUDIT_APP, 'utf8').replace(/\r\n/g, '\n')
  : readFile('static/app.js');
const body = sliceBetween(source, '  // initialTagId:', '  // Both thresholds', source.indexOf('function Labeler('));

function harness() {
  const messages = [];
  let value, refreshed = 0;
  const { pending, api, post } = createPendingApi();
  const runtime = createReactRuntime();
  const owner = runtime.createOwner();
  const context = vm.createContext({
    tags: [{ id: 1, name: 'A' }, { id: 2, name: 'B' }],
    initialTagId: 1,
    api,
    post,
    refreshTags() { refreshed++; },
    toast: text => messages.push(text),
    window: { addEventListener() {}, removeEventListener() {} },
    Image: class {},
    imageFileUrl: id => `/api/file/${id}`,
    setTimeout, clearTimeout,
    useState: runtime.React.useState,
    useRef: runtime.React.useRef,
    useCallback: runtime.React.useCallback,
    useEffect: runtime.React.useEffect,
  });
  vm.runInContext('this.renderHook = () => {' + body + `
    return {queue, current, pos, round, training, label, train, loadQueue, setTagId, setPos,
      loading: typeof queueLoading !== 'undefined' && queueLoading,
      error: typeof queueError !== 'undefined' && queueError};
  };`, context);

  function render() {
    value = runtime.runConverged(owner, () => context.renderHook());
    return value;
  }
  async function settle() { await runtime.settle(); render(); }
  function switchTag(id) { value.setTagId(id); render(); }
  function unmount() { runtime.unmountOwner(owner); }
  render();
  return {
    pending, messages, render, settle, switchTag, unmount,
    get value() { return value; },
    get refreshed() { return refreshed; },
  };
}

const queue = (...ids) => ({ items: ids.map(id => ({ id, type: 'image' })), mode: 'recent' });

test('switching tags clears old cards before the next queue arrives', async () => {
  const h = harness(); h.pending[0].resolve(queue(11)); await h.settle();
  h.switchTag(2);
  assert.equal(h.value.current, undefined);
  assert.equal(h.value.queue.length, 0);
  assert.equal(h.value.loading, true);
  h.pending[1].resolve(queue(22)); await h.settle();
  assert.equal(h.value.current.id, 22);
});

test('a late old-tag queue cannot overwrite the new tag', async () => {
  const h = harness(); h.switchTag(2);
  h.pending[1].resolve(queue(22)); await h.settle();
  h.pending[0].resolve(queue(11)); await h.settle();
  assert.equal(h.value.current.id, 22);
});

test('an old label save cannot advance or count against the next tag', async () => {
  const h = harness(); h.pending[0].resolve(queue(11)); await h.settle();
  const save = h.value.label(1); h.switchTag(2);
  h.pending[2].resolve(queue(22, 23)); await h.settle();
  h.pending[1].resolve({}); await save; await h.settle();
  assert.equal(h.value.current.id, 22);
  assert.equal(h.value.pos, 0);
  assert.equal(h.value.round.pos, 0);
  assert.equal(h.messages.length, 0);
  assert.equal(h.pending[1].body.tag_id, 1, 'the original write still targets the original tag');
});

test('a late training result cannot reload the previous tag queue', async () => {
  const h = harness(); h.pending[0].resolve(queue(11)); await h.settle();
  const train = h.value.train(); h.render(); h.switchTag(2);
  h.pending[2].resolve(queue(22)); await h.settle();
  h.pending[1].resolve({ n_pos: 5, n_neg: 5, n_scored: 20 }); await train; await h.settle();
  assert.equal(h.value.current.id, 22);
  assert.equal(h.value.training, false);
  assert.equal(h.pending.length, 3);
  assert.equal(h.messages.length, 0);
});

test('moving to another card during a save does not skip that new card', async () => {
  const h = harness(); h.pending[0].resolve(queue(11, 12, 13)); await h.settle();
  const save = h.value.label(1); h.value.setPos(1); h.render();
  h.pending[1].resolve({}); await save; await h.settle();
  assert.equal(h.value.current.id, 12);
  assert.equal(h.value.round.pos, 1);
});

test('a rapid double label sends only one write', async () => {
  const h = harness(); h.pending[0].resolve(queue(11)); await h.settle();
  const first = h.value.label(1), second = h.value.label(-1);
  assert.equal(h.pending.length, 2);
  h.pending[1].resolve({}); await Promise.all([first, second]); await h.settle();
  assert.equal(h.value.round.pos, 1);
  assert.equal(h.value.round.neg, 0);
});

test('queue failure is retryable, and unmounted failures stay silent', async () => {
  const h = harness(); h.pending[0].reject(new Error('503')); await h.settle();
  assert.equal(h.value.error, '503'); assert.equal(h.value.loading, false);
  const retry = h.value.loadQueue(1); h.pending[1].resolve(queue(11)); await retry; await h.settle();
  assert.equal(h.value.current.id, 11); assert.equal(h.value.error, null);
  const save = h.value.label(1); h.unmount(); h.pending[2].reject(new Error('old failure')); await save;
  assert.equal(h.messages.length, 0);
});
