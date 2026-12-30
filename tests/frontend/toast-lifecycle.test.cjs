const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFile, sliceBetween, createTimers } = require('./_harness.cjs');

const source = readFile('static/app.js');

function harness() {
  let message = null, cleanup;
  const timers = createTimers();
  const context = vm.createContext({
    useState: () => [message, value => { message = value; }],
    useRef: value => ({ current: value }),
    useCallback: fn => fn,
    useEffect: fn => { cleanup = fn(); },
    setTimeout: (fn, delay) => timers.setTimeout(fn, delay),
    clearTimeout: id => timers.clearTimeout(id),
  });
  vm.runInContext(
    sliceBetween(source, 'function useToast()', '// Tag filters are binary:') + '\nthis.show = useToast()[1];',
    context,
  );
  return {
    show: context.show,
    get message() { return message; },
    get pending() { return timers.pending; },
    unmount: () => cleanup(),
    advance: ms => timers.advance(ms),
  };
}

test('a newer notification keeps its full reading time', () => {
  const h = harness();
  h.show('First save');
  h.advance(4000);
  h.show('Second save');
  h.advance(1000);
  assert.equal(h.message, 'Second save');
  h.advance(3500);
  assert.equal(h.message, null);
});

test('long messages have more reading time and can be dismissed', () => {
  const h = harness();
  h.show('A long recoverable error. '.repeat(8));
  h.advance(5000);
  assert.ok(h.message);
  h.show(null);
  assert.equal(h.message, null);
  assert.equal(h.pending, 0);
});

test('unmount cancels pending notifications', () => {
  const h = harness();
  h.show('Saved');
  h.unmount();
  assert.equal(h.pending, 0);
});
