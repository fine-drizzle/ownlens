const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const htm = require('../../static/vendor/htm.js');
const { readFile, createPendingApi, createReactRuntime } = require('./_harness.cjs');

const source = readFile('static/v2-axis-map.js');

// Render the shipped component with controllable network responses. Geometry,
// native input behavior and focus are verified separately in a rendered browser.
function harness(initialCenter) {
  const notices = [];
  let lateWrites = 0, tree;
  const { pending, api, request } = createPendingApi();
  const runtime = createReactRuntime({ onLateWrite: () => { lateWrites++; } });
  const owner = runtime.createOwner({ initialCenter });
  const ctx = vm.createContext({
    React: runtime.React, htm, window: {}, innerWidth: 1440, innerHeight: 900,
    document: { documentElement: {} },
    getComputedStyle: () => ({ getPropertyValue: () => '1' }),
    addEventListener() {}, removeEventListener() {},
    setTimeout: () => 1, clearTimeout() {},
    Image: class { set src(value) { this.onload(); } },
    imageThumbUrl: id => `/thumb/${id}`,
    tr: (s, params = {}) => s.replace(/\{(\w+)\}/g, (_, k) => params[k] ?? `{${k}}`),
    api,
  });
  vm.runInContext(source, ctx);

  function nodes(node = tree) {
    if (!node || typeof node !== 'object') return [];
    if (Array.isArray(node)) return node.flatMap(n => nodes(n));
    return [node, ...(node.children || []).flatMap(n => nodes(n))];
  }
  const text = n => typeof n === 'string' || typeof n === 'number' ? String(n) : (n?.children || []).map(text).join('');

  return {
    pending, notices,
    get lateWrites() { return lateWrites; },
    render() {
      tree = runtime.runOnce(
        owner,
        (p) => ctx.window.AxisMap({ initialCenter: p.initialCenter, toast: msg => notices.push(msg) }),
      );
      return tree;
    },
    find: predicate => nodes().find(predicate),
    button(label) {
      const n = nodes().find(n => n.type === 'button' && text(n) === label);
      assert.ok(n, `Missing button: ${label}`);
      return n;
    },
    click(label) { this.button(label).props.onClick(); this.render(); },
    request,
    async settle() { for (let i = 0; i < 12; i++) await Promise.resolve(); },
    unmount() { runtime.unmountOwner(owner); },
  };
}

function map(center = 1, key = 'light') {
  const layers = [0, 1, 2, 3, 4].map(i => ({ anchor: center, tiles: [[center, 0, 0], [100 + i, 1, 0]] }));
  return {
    center, map: key, layered: key === 'light', home: 2, histo: [10, 20, 30, 20, 10],
    view: { span: 5, left: -2.5, top: 2.5 }, layers,
  };
}

async function ready(h) {
  h.render();
  h.request('/api/axis-map/1?').resolve(map());
  await h.settle(); h.render();
}

test('retry after a failed starting point actually requests a new starting point', async () => {
  const h = harness(); h.render();
  h.request('/start').reject(new Error('offline'));
  await h.settle(); h.render();
  h.click('重試');
  assert.equal(h.pending.filter(p => p.url === '/api/axis-map/start').length, 2);
  h.request('/start').resolve({ center: { id: 1 } });
  await h.settle(); h.render();
  h.request('/api/axis-map/1?').resolve(map());
  await h.settle(); h.render();
  assert.ok(h.find(n => n.type?.name === 'Stage'));
  assert.equal(h.find(n => n.props.role === 'alert'), undefined);
});

test('switching map type during bootstrap does not discard the starting point', async () => {
  const h = harness(); h.render();
  h.click('朝向與景別');
  h.request('/start').resolve({ center: { id: 1 } });
  await h.settle(); h.render();
  assert.match(h.request('/api/axis-map/1?').url, /map=facing/);
});

test('shuffle can recover an empty starting point without leaving a busy control', async () => {
  const h = harness(); h.render();
  h.request('/start').resolve({ center: null, message: 'No available photos' });
  await h.settle(); h.render();
  h.click('換一張');
  h.request('/start?lucky=1').resolve({ center: { id: 1 } });
  await h.settle(); h.render();
  h.request('/api/axis-map/1?').resolve(map());
  await h.settle(); h.render();
  assert.equal(h.button('換一張').props.disabled, false);
  assert.ok(h.find(n => n.type?.name === 'Stage'));
});

test('a failed replacement keeps the previous plane, blocks stale navigation, and can retry', async () => {
  const h = harness(1); await ready(h);
  h.click('朝向與景別');
  h.request('map=facing').reject(new Error('temporarily unavailable'));
  await h.settle(); h.render();
  assert.ok(h.find(n => n.props.role === 'alert'));
  const old = h.find(n => n.type?.name === 'Stage');
  assert.equal(old.props.planeKey, 'light|1|2');
  assert.equal(old.props.locked, true);
  old.props.onKey({ key: 'c', preventDefault() {} });
  h.render();
  assert.equal(h.pending.filter(p => p.url.includes('/api/axis-map/102?')).length, 0);
  h.click('重試');
  assert.equal(h.pending.filter(p => p.url.includes('map=facing')).length, 2);
  h.request('map=facing').resolve(map(1, 'facing'));
  await h.settle(); h.render();
  assert.equal(h.find(n => n.type?.name === 'Stage').props.locked, false);
  assert.equal(h.find(n => n.props.role === 'alert'), undefined);
});

test('late reroll success cannot replace a map after navigation', async () => {
  const h = harness(1); await ready(h);
  h.click('換一張'); const reroll = h.request('/start?lucky=1');
  h.click('朝向與景別');
  reroll.resolve({ center: { id: 99 } });
  await h.settle(); h.render();
  assert.equal(h.pending.some(p => p.url.includes('/api/axis-map/99?')), false);
  assert.equal(h.notices.length, 0);
});

test('late reroll failure after unmount cannot update state or show a notification', async () => {
  const h = harness(1); await ready(h);
  h.click('換一張'); const reroll = h.request('/start?lucky=1');
  h.unmount(); reroll.reject(new Error('old failure'));
  await h.settle();
  assert.equal(h.lateWrites, 0);
  assert.equal(h.notices.length, 0);
});

test('supports coverage preset, density selector, diversity toggle, and pinning', async () => {
  const h = harness(1); await ready(h);

  h.click('景別與穿著');
  h.request('map=coverage').resolve(map(1, 'coverage'));
  await h.settle(); h.render();
  assert.equal(h.find(n => n.type?.name === 'Stage').props.planeKey, 'coverage|1|0');

  h.click('48');
  assert.match(h.request('count=48').url, /map=coverage&count=48$/);
  h.request('count=48').resolve({ ...map(1, 'coverage'), count: 48 });
  await h.settle(); h.render();

  h.click('多樣探索');
  assert.match(h.request('dedupe=0.9').url, /count=48&dedupe=0\.9/);
  h.request('dedupe=0.9').resolve({ ...map(1, 'coverage'), count: 48, dedupe: 0.9 });
  await h.settle(); h.render();

  // Pin and unpin current target via keyboard P and the Clear button
  h.find(n => n.type?.name === 'Stage').props.onKey({ key: 'p', preventDefault() {} });
  h.render();
  assert.ok(h.find(n => n.type === 'button' && (n.children || []).join('') === '清空'));
  h.click('清空');
  assert.equal(h.find(n => n.type === 'button' && (n.children || []).join('') === '清空'), undefined);
});
