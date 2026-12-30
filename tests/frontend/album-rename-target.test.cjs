const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFile, sliceBetween } = require('./_harness.cjs');

const source = readFile('static/app.js');

function harness(name = ' Renamed A ') {
  const state = { open: { id: 1, name: 'A', items: [] }, requests: [], messages: [], reloads: 0 };
  let resolve, reject, markStarted;
  const started = new Promise(r => { markStarted = r; });
  const context = {
    React: { useMemo: fn => fn() },
    open: state.open, mediaFilter: 'all', albumSort: 'default',
    window: { v2Prompt: async () => name }, albumRequestRef: { current: { id: 1, generation: 1 } },
    patch: (url, body) => {
      state.requests.push({ url, body });
      return new Promise((a, b) => { resolve = a; reject = b; markStarted(); });
    },
    toast: msg => state.messages.push(msg),
    setOpen: fn => { state.open = fn(state.open); context.open = state.open; },
    setCardMenuId() {}, setDetailMenuOpen() {},
    loadAlbums: () => { state.reloads++; },
  };
  const code = sliceBetween(
    source,
    '  const renameAlbum =',
    '  const toggleItemSelection =',
    source.indexOf('function AlbumsView'),
  );
  vm.runInNewContext(code + '\nthis.rename=renameAlbum;', context);
  return { state, context, rename: context.rename, started, resolve: () => resolve(), reject: () => reject(new Error('offline')) };
}

test('late rename of A cannot rename the visible B', async () => {
  const h = harness(), request = h.rename(); await h.started;
  h.state.open = { id: 2, name: 'B' }; h.context.albumRequestRef.current.id = 2;
  h.resolve(); await request;
  assert.equal(h.state.open.name, 'B'); assert.equal(h.state.reloads, 1);
  assert.equal(h.state.requests[0].url, '/api/collections/1/rename');
});

test('rename updates the matching current album with trimmed text', async () => {
  const h = harness(), request = h.rename(); await h.started; h.resolve(); await request;
  assert.equal(h.state.open.name, 'Renamed A'); assert.equal(h.state.requests[0].body.name, 'Renamed A');
});

test('leaving during rename cannot restore a closed album', async () => {
  const h = harness(), request = h.rename(); await h.started;
  h.state.open = null; h.context.albumRequestRef.current.id = null;
  h.resolve(); await request; assert.equal(h.state.open, null);
});

test('cancel, whitespace, and unchanged names do not send requests', async () => {
  for (const name of [null, '   ', ' A ']) {
    const h = harness(name);
    await h.rename();
    assert.equal(h.state.requests.length, 0);
  }
});

test('failed rename preserves current name', async () => {
  const h = harness(), request = h.rename(); await h.started; h.reject(); await request;
  assert.equal(h.state.open.name, 'A'); assert.deepEqual(h.state.messages, ['offline']);
});
