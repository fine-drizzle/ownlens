const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFile, sliceBetween } = require('./_harness.cjs');

const source = readFile('static/app.js');

test('similar photos support back and forward, and closing skips to the library', () => {
  const entries = [
    { view: 'library', librarySearch: { selected: null } },
    { view: 'library', librarySearch: { selected: 10 }, modal: true },
  ];
  let index = 1, listener;
  const history = {
    get state() { return entries[index]; },
    replaceState(state) { entries[index] = state; },
    pushState(state) { entries.splice(++index); entries.push(state); },
    go(offset) { index += offset; listener(); },
  };
  const context = vm.createContext({
    window: {
      history, location: { href: '#library' },
      addEventListener(_, fn) { listener = fn; }, removeEventListener() {},
    },
    imageIdProp: 10, imageId: 10, innerId: null, originName: '', fileName: 'A.jpg',
    useEffect(fn) { fn(); },
    setInnerId(id) { context.innerId = id; context.imageId = id ?? 10; },
    setOriginName(name) { context.originName = name; },
    clearSlide() {},
    clearTimeout() {},
    swipeSettleTimerRef: { current: null },
    setSwipe() {},
  });
  vm.runInContext(sliceBetween(source, '  useEffect(() => {\n    const restoreViewer', '  const imageId ='), context);
  vm.runInContext(sliceBetween(source, '  const openSimItem = (it) =>', '  const downloadHref') + '\nthis.open = openSimItem;', context);
  context.open({ id: 20 });
  context.open({ id: 30 });
  context.open({ id: 30 });
  assert.equal(entries.length, 4);
  assert.equal(history.state.librarySearch.selected, 10);
  --index; listener(); assert.equal(context.imageId, 20);
  --index; listener(); assert.equal(context.imageId, 10);
  ++index; listener(); assert.equal(context.imageId, 20);
  ++index; listener(); assert.equal(context.imageId, 30);
  assert.equal(context.originName, 'A.jpg');

  Object.assign(context, {
    currentSnapRef: { current: { selected: null } },
    historyPushRef: { current: { mounted: true } },
    frameSearchRef: { current: null },
    searchHistoryKey: () => 'same-search',
    modalHistoryKey: snap => snap.selected,
  });
  const syncStart = source.indexOf('  const syncHistory = () =>');
  vm.runInContext(source.slice(syncStart, source.indexOf('  useEffect(', syncStart)) + '\nsyncHistory();', context);
  assert.equal(index, 0);
  assert.equal(history.state.librarySearch.selected, null);
});
