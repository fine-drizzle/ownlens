const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const { readFile, sliceBetween, createPendingApi } = require('./_harness.cjs');

const source = process.env.STATE_AUDIT_APP
  ? fs.readFileSync(process.env.STATE_AUDIT_APP, 'utf8').replace(/\r\n/g, '\n')
  : readFile('static/app.js');

test('a new first page clears selection, range origin and its action menu', () => {
  const state = { selection: new Set(['image:7']), last: 40, menu: 'album', loading: false };
  const generation = { current: 1 }, scroller = { scrollTop: 1500 };
  const context = vm.createContext({
    fetchGenRef: generation, scrollRef: { current: scroller },
    setSearchError() {}, setSelection: value => { state.selection = value; },
    setLastSelected: value => { state.last = value; },
    setSelMenu: value => { state.menu = value; },
    setLoading: value => { state.loading = value; }, setRefreshing() {},
  });
  const code = sliceBetween(source, '  const beginFetch =', '  const endFetch');
  vm.runInContext(code + '\nthis.begin = beginFetch;', context);
  assert.equal(context.begin(), 2);
  assert.equal(state.selection.size, 0);
  assert.equal(state.last, null);
  assert.equal(state.menu, null);
  assert.equal(scroller.scrollTop, 0);
});

function harness() {
  const generation = { current: 0 }, state = { collections: [{ id: 'previous' }] };
  const { pending, post } = createPendingApi();
  let cleanup;
  const code = sliceBetween(source, '  const batchMembershipRequest =', '  const addSelectedToCollection');
  function select(id) {
    cleanup?.();
    vm.runInNewContext(code, {
      items: [{ id, type: 'image' }],
      selection: new Set([`image:${id}`]),
      useRef: () => generation,
      useCallback: fn => fn,
      useEffect: fn => { cleanup = fn(); },
      setBatchCollections: value => { state.collections = value; },
      post,
    });
  }
  return {
    select, pending, state, unmount: () => cleanup?.(),
    settle: () => new Promise(resolve => setImmediate(resolve)),
  };
}

test('changing the selection clears stale membership and the latest response wins', async () => {
  const h = harness(); h.select(7);
  assert.equal(h.state.collections.length, 0);
  h.select(8); h.pending[1].resolve({ collections: [{ id: 'new-selection' }] }); await h.settle();
  h.pending[0].resolve({ collections: [{ id: 'old-selection' }] }); await h.settle();
  assert.equal(h.state.collections[0].id, 'new-selection');
});

test('unmount invalidates pending membership responses', async () => {
  const h = harness(); h.select(7); h.unmount();
  h.pending[0].resolve({ collections: [{ id: 'old' }] }); await h.settle();
  assert.equal(h.state.collections.length, 0);
});
