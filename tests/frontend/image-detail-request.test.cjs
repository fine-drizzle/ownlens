const assert = require('node:assert/strict');
const test = require('node:test');
const vm = require('node:vm');
const { readFile, sliceBetween, createPendingApi, createReactRuntime } = require('./_harness.cjs');

// Exercise the production hook with controllable promises, including responses
// arriving after a new render but before its effects have committed.
const source = readFile('static/app.js');
const hook = sliceBetween(source, 'function useImageDetail(', 'function DetailModal(');

function harness() {
  const { pending, api } = createPendingApi();
  const runtime = createReactRuntime();
  const owner = runtime.createOwner();
  const context = vm.createContext({
    api,
    useState: runtime.React.useState,
    useRef: runtime.React.useRef,
    useCallback: runtime.React.useCallback,
    useEffect: runtime.React.useEffect,
  });
  vm.runInContext(hook, context);
  return {
    pending,
    render(id, commit = true) {
      return runtime.runOnce(owner, () => context.useImageDetail(id), commit);
    },
    unmount() { runtime.unmountOwner(owner); },
    async settle() { await Promise.resolve(); await Promise.resolve(); },
  };
}

test('a slow previous item cannot replace the current detail', async () => {
  const h = harness();
  h.render(1);
  h.render(2);
  h.pending[1].resolve({ id: 2, path: 'second.png' });
  await h.settle();
  assert.equal(h.render(2).detail.id, 2);
  h.pending[0].resolve({ id: 1, path: 'first.png' });
  await h.settle();
  assert.equal(h.render(2).detail.id, 2);
});

test('switching items hides old metadata immediately, before effects', async () => {
  const h = harness();
  h.render(1);
  h.pending[0].resolve({ id: 1 });
  await h.settle();
  assert.equal(h.render(1).detail.id, 1);
  assert.equal(h.render(2, false).detail, null);
});

test('a response between render and cleanup cannot attach to the next item', async () => {
  const h = harness();
  h.render(1);
  h.render(2, false);
  h.pending[0].resolve({ id: 1 });
  await h.settle();
  assert.equal(h.render(2).detail, null);
  h.pending[1].resolve({ id: 2 });
  await h.settle();
  assert.equal(h.render(2).detail.id, 2);
});

test('current errors are visible and retry can recover', async () => {
  const h = harness();
  h.render(1);
  h.pending[0].reject(new Error('source unavailable'));
  await h.settle();
  const failed = h.render(1);
  assert.equal(failed.detail, null);
  assert.equal(failed.error, 'source unavailable');
  const retry = failed.load();
  h.pending[1].resolve({ id: 1 });
  await retry;
  assert.equal(h.render(1).detail.id, 1);
  assert.equal(h.render(1).error, null);
});

test('a stale failure cannot replace a successful newer reload', async () => {
  const h = harness();
  const first = h.render(1);
  const reload = first.load();
  h.pending[1].resolve({ id: 1 });
  await reload;
  h.pending[0].reject(new Error('old failure'));
  await h.settle();
  assert.equal(h.render(1).detail.id, 1);
  assert.equal(h.render(1).error, null);
});

test('unmounted requests do not write a result', async () => {
  const h = harness();
  h.render(1);
  h.unmount();
  h.pending[0].resolve({ id: 1 });
  await h.settle();
  assert.equal(h.render(1, false).detail, null);
});
