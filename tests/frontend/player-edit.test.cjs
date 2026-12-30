const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFile, sliceBetween } = require('./_harness.cjs');

const source = readFile('static/v2-player.js');

test('name save gates edits and carries the returned version to the next edit', async () => {
  let bookmarks = [{ id: 3, label: 'old', revision: 4 }], busy = false, resolve;
  const context = vm.createContext({
    drafts: { 3: 'new' }, vid: 2, alive: { current: true },
    setDrafts() {}, setBookmarkBusy(value) { busy = value; },
    setBookmarks(fn) { bookmarks = fn(bookmarks); },
    patch(url, body) {
      assert.equal(body.revision, 4);
      return new Promise(done => { resolve = done; });
    },
    bookmarkCache: new Map(), say() { assert.fail('unexpected failure'); }, loadBookmarks() {},
  });
  const code = sliceBetween(source, 'const commitLabel = async', '// Delete immediately without confirmation');
  vm.runInContext(code + '\nthis.commit = commitLabel;', context);
  const pending = context.commit(bookmarks[0]);
  assert.equal(busy, true);
  resolve({ id: 3, label: 'new', revision: 5 });
  await pending;
  assert.equal(busy, false);
  assert.equal(bookmarks[0].revision, 5);
  assert.equal(bookmarks[0].label, 'new');
});

test('Escape in a bookmark name reaches the field without blur or global action', () => {
  let blurred = false, stopped = false;
  const context = vm.createContext({
    keyRef: {}, menu: null, panel: 'bm',
    setMenu() { assert.fail(); }, setPanel() { assert.fail(); }, onClose() { assert.fail(); },
  });
  const code = sliceBetween(source, 'keyRef.current = (e) =>', 'window.addEventListener("keydown", h, true)');
  // Stop before the effect that registers the handler; execute its real body.
  vm.runInContext(code.slice(0, code.indexOf('useEffect(')), context);
  context.keyRef.current({
    key: 'Escape',
    target: { tagName: 'INPUT', hasAttribute(name) { return name === 'data-bm'; }, blur() { blurred = true; } },
    stopPropagation() { stopped = true; },
  });
  assert.equal(blurred, false);
  assert.equal(stopped, false);
});
