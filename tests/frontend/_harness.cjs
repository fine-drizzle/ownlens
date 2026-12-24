const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const ROOT = path.join(__dirname, '../..');

function readFile(relPath) {
  return fs.readFileSync(path.join(ROOT, relPath), 'utf8').replace(/\r\n/g, '\n');
}

function sliceBetween(source, startAnchor, endAnchor, fromIndex = 0) {
  const start = source.indexOf(startAnchor, fromIndex);
  assert.ok(start >= 0, `Missing start anchor: ${startAnchor}`);
  const end = source.indexOf(endAnchor, start);
  assert.ok(end > start, `Missing end anchor: ${endAnchor} after ${startAnchor}`);
  return source.slice(start, end);
}

function effectAfter(source, anchor) {
  const at = source.indexOf(anchor);
  assert.ok(at >= 0, `Missing anchor: ${anchor}`);
  const start = source.indexOf('  useEffect(() => {', at);
  const end = source.indexOf('// eslint-disable-line', start);
  assert.ok(start >= at && end > start, `Missing useEffect/eslint anchor after: ${anchor}`);
  return source.slice(start, end);
}

function depsEqual(a, b) {
  return Boolean(a && b && a.length === b.length && a.every((x, i) => Object.is(x, b[i])));
}

function createTimers() {
  let id = 0;
  let now = 0;
  const timers = new Map();
  return {
    timers,
    get pending() { return timers.size; },
    setTimeout(fn, delay = 0) {
      const key = ++id;
      timers.set(key, { fn, at: now + delay });
      return key;
    },
    clearTimeout(key) {
      timers.delete(key);
    },
    runAll() {
      const callbacks = [...timers.values()].map(t => t.fn);
      timers.clear();
      callbacks.forEach(fn => fn());
    },
    advance(ms) {
      now += ms;
      for (const [key, timer] of [...timers]) {
        if (timer.at <= now) {
          timers.delete(key);
          timer.fn();
        }
      }
    },
  };
}

function createPendingApi() {
  const pending = [];
  const request = (url, optionsOrBody) => new Promise((resolve, reject) => {
    pending.push({
      url,
      options: optionsOrBody,
      body: optionsOrBody && typeof optionsOrBody === 'object' && !('method' in optionsOrBody)
        ? optionsOrBody
        : undefined,
      resolve,
      reject,
    });
  });
  return {
    pending,
    api: request,
    post: (url, body) => request(url, body),
    patch: (url, body) => request(url, body),
    put: (url, body) => request(url, body),
    del: (url) => request(url),
    request: fragment => pending.filter(p => p.url && p.url.includes(fragment)).at(-1),
  };
}

function createReactRuntime({ onLateWrite } = {}) {
  let current = null;

  function createOwner(props = {}) {
    return { props, slots: [], mounted: true, dirty: true, cursor: 0, effects: [], result: undefined };
  }

  const React = {
    createElement: (type, props, ...children) => ({
      type,
      props: props || {},
      children: children.flat(Infinity),
    }),
    useState(initial) {
      const owner = current;
      const i = owner.cursor++;
      if (!owner.slots[i]) {
        owner.slots[i] = { value: typeof initial === 'function' ? initial() : initial };
      }
      return [
        owner.slots[i].value,
        (next) => {
          if (!owner.mounted) {
            if (onLateWrite) onLateWrite();
            return;
          }
          const value = typeof next === 'function' ? next(owner.slots[i].value) : next;
          if (!Object.is(value, owner.slots[i].value)) {
            owner.slots[i].value = value;
            owner.dirty = true;
          }
        },
      ];
    },
    useRef(initial) {
      const owner = current;
      const i = owner.cursor++;
      if (!owner.slots[i]) owner.slots[i] = { current: initial };
      return owner.slots[i];
    },
    useCallback(fn, deps) {
      const owner = current;
      const i = owner.cursor++;
      if (!owner.slots[i] || (deps && !depsEqual(owner.slots[i].deps, deps))) {
        owner.slots[i] = { fn, deps };
      }
      return owner.slots[i].fn;
    },
    useEffect(fn, deps) {
      const owner = current;
      const i = owner.cursor++;
      if (!owner.slots[i] || !depsEqual(owner.slots[i].deps, deps)) {
        owner.effects.push({ i, fn, deps });
      }
    },
    useLayoutEffect(fn, deps) {
      return React.useEffect(fn, deps);
    },
    useId() {
      current.cursor++;
      return 'test-id';
    },
  };

  function runOnce(owner, renderFn, commit = true) {
    owner.dirty = false;
    owner.cursor = 0;
    owner.effects = [];
    current = owner;
    owner.result = renderFn(owner.props);
    if (commit) {
      owner.effects.forEach(({ i }) => owner.slots[i]?.cleanup?.());
      owner.effects.forEach(({ i, fn, deps }) => {
        owner.slots[i] = { deps, cleanup: fn() };
      });
    }
    return owner.result;
  }

  function runConverged(owner, renderFn, patch = {}) {
    Object.assign(owner.props, patch);
    owner.dirty = true;
    let passes = 0;
    while (owner.dirty) {
      assert.ok(++passes < 20, 'effects converge');
      runOnce(owner, renderFn, true);
    }
    return owner.result;
  }

  function unmountOwner(owner) {
    owner.mounted = false;
    owner.slots.forEach(slot => slot?.cleanup?.());
  }

  async function settle() {
    await new Promise(resolve => setImmediate(resolve));
  }

  return { React, createOwner, runOnce, runConverged, unmountOwner, settle };
}

function loadV2Core(context) {
  const coreSource = readFile('static/v2-core.js');
  vm.runInContext(coreSource, context);
  return context;
}

module.exports = {
  ROOT,
  readFile,
  sliceBetween,
  effectAfter,
  depsEqual,
  createTimers,
  createPendingApi,
  createReactRuntime,
  loadV2Core,
};
