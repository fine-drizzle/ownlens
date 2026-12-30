const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFile, sliceBetween, createReactRuntime, loadV2Core } = require('./_harness.cjs');

function makeTr(overrides = {}) {
  return (s, params) => {
    const tmpl = overrides[s] ?? s;
    if (!params) return tmpl;
    return tmpl.replace(/\{(\w+)\}/g, (m, k) => (Object.prototype.hasOwnProperty.call(params, k) && params[k] != null ? String(params[k]) : m));
  };
}

// ---------- BUG-13: V2Core.api 401 handling ----------
test('BUG-13: api("/api/auth/login") on 401 throws server detail without dispatching unauthorized', async () => {
  const dispatched = [];
  class FakeEvent {
    constructor(type) { this.type = type; }
  }
  const ctx = vm.createContext({
    window: {
      dispatchEvent(ev) { dispatched.push(ev.type); },
    },
    Event: FakeEvent,
    CustomEvent: FakeEvent,
    tr: makeTr(),
    fetch: async (path) => {
      if (path.startsWith('/api/auth/login')) {
        return {
          status: 401,
          ok: false,
          statusText: 'Unauthorized',
          async json() { return { detail: '密碼錯誤。' }; },
        };
      }
      return {
        status: 401,
        ok: false,
        statusText: 'Unauthorized',
        async json() { return { detail: 'session expired' }; },
      };
    },
  });
  loadV2Core(ctx);

  await assert.rejects(
    () => ctx.window.V2Core.api('/api/auth/login', { method: 'POST', body: '{}' }),
    (err) => {
      assert.equal(err.message, '密碼錯誤。');
      assert.equal(err.status, 401);
      return true;
    },
  );
  assert.deepEqual(dispatched, []);

  // Query string on login path also preserves detail without firing unauthorized
  await assert.rejects(
    () => ctx.window.V2Core.api('/api/auth/login?from=ui', { method: 'POST', body: '{}' }),
    (err) => err.message === '密碼錯誤。' && err.status === 401,
  );
  assert.deepEqual(dispatched, []);

  // Other paths preserve existing unauthorized event + "unauthenticated" error
  await assert.rejects(
    () => ctx.window.V2Core.api('/api/library'),
    (err) => {
      assert.equal(err.message, 'unauthenticated');
      assert.equal(err.status, 401);
      assert.equal(err.code, 'unauthorized');
      return true;
    },
  );
  assert.deepEqual(dispatched, ['unauthorized']);
});

test('BUG-13: api("/api/auth/login") falls back to "unauthenticated" when 401 body is not JSON string detail', async () => {
  const dispatched = [];
  class FakeEvent {
    constructor(type) { this.type = type; }
  }
  const ctx = vm.createContext({
    window: { dispatchEvent(ev) { dispatched.push(ev.type); } },
    Event: FakeEvent,
    tr: makeTr(),
    fetch: async () => ({
      status: 401,
      ok: false,
      async json() { throw new Error('bad json'); },
    }),
  });
  loadV2Core(ctx);

  await assert.rejects(
    () => ctx.window.V2Core.api('/api/auth/login', { method: 'POST' }),
    (err) => err.message === 'unauthenticated' && err.status === 401,
  );
  assert.deepEqual(dispatched, []);
});

// ---------- BUG-14: imageFileError & searchByImage content-type ----------
test('BUG-14: imageFileError accepts extension fallback when MIME is empty/octet-stream and localizes errors', () => {
  const source = readFile('static/app.js');
  const code = sliceBetween(source, 'const IMAGE_QUERY_EXTS =', '// Coalesce rapid updates');
  const ctx = vm.createContext({
    tr: makeTr({
      '{name} 不是圖片。以圖搜圖只吃單一張圖片檔。': '{name} is not an image.',
      '這個檔案': 'this file',
      '圖片是空的。': 'Image is empty.',
      '圖片超過 25MB 上限。': 'Image exceeds 25MB.',
    }),
  });
  vm.runInContext(code + '\nthis.imageFileError = imageFileError;', ctx);

  for (const name of ['photo.webp', 'shot.AVIF', 'live.heic', 'pic.jxl', 'a.jfif', 'b.tiff']) {
    assert.equal(ctx.imageFileError({ name, type: '', size: 128 }), null, `${name} with empty MIME`);
    assert.equal(ctx.imageFileError({ name, type: 'application/octet-stream', size: 128 }), null, `${name} with octet-stream`);
  }
  assert.equal(ctx.imageFileError({ name: 'blob', type: 'IMAGE/PNG', size: 64 }), null);
  assert.equal(ctx.imageFileError({ name: 'notes.txt', type: 'text/plain', size: 10 }), 'notes.txt is not an image.');
  assert.equal(ctx.imageFileError({ name: '', type: '', size: 10 }), 'this file is not an image.');
  assert.equal(ctx.imageFileError({ name: 'empty.webp', type: '', size: 0 }), 'Image is empty.');
  assert.equal(ctx.imageFileError({ name: 'huge.png', type: 'image/png', size: 26 * 1024 * 1024 }), 'Image exceeds 25MB.');
});

test('BUG-14: searchByImage normalizes non-image MIME header to image/png', async () => {
  const source = readFile('static/app.js');
  const effectBlock = sliceBetween(
    source,
    '// Uploaded query images stay in memory only:',
    'const clearImageQuery = useCallback',
  );
  const calls = [];
  const runtime = createReactRuntime();

  function runWithFile(file) {
    const owner = runtime.createOwner();
    const ctx = vm.createContext({
      React: runtime.React,
      useEffect: runtime.React.useEffect,
      imageQuery: { file, name: file.name, url: 'blob:1' },
      frameSearch: null,
      frameSource: null,
      mediaApi: 'all',
      momentsQs: '',
      imageScope: '',
      media: 'all',
      searchRetry: 0,
      fetchGenRef: { current: 1 },
      beginFetch: () => 1,
      endFetch: () => {},
      setItems: () => {},
      setTotal: () => {},
      setSearchWarnings: () => {},
      setSelection: () => {},
      setSearchError: () => {},
      toast: () => {},
      encodeURIComponent,
      api: (url, opts) => {
        calls.push({ url, opts });
        return Promise.resolve({ items: [], total: 0 });
      },
    });
    vm.runInContext(`this.render = () => {\n${effectBlock}\n};`, ctx);
    runtime.runOnce(owner, ctx.render, true);
  }

  runWithFile({ name: 'photo.webp', type: '', size: 128 });
  runWithFile({ name: 'photo.avif', type: 'application/octet-stream', size: 128 });
  runWithFile({ name: 'photo.webp', type: 'image/webp', size: 128 });

  await runtime.settle();
  assert.equal(calls.length, 3);
  assert.equal(calls[0].opts.headers['content-type'], 'image/png');
  assert.equal(calls[1].opts.headers['content-type'], 'image/png');
  assert.equal(calls[2].opts.headers['content-type'], 'image/webp');
});

// ---------- BUG-15: Upload builtin directory flag ----------
test('BUG-15: enqueue preserves useBuiltin and buildUploadUrl emits use_builtin=true when requested', () => {
  const source = readFile('static/v2-upload.js');
  const ctx = vm.createContext({
    window: {},
    tr: makeTr(),
    URLSearchParams,
    console,
  });
  vm.runInContext(source, ctx, { filename: 'static/v2-upload.js' });
  const U = ctx.window.V2UploadUtils;

  const transported = [];
  const ctrl = U.createQueueController({
    transport(item, cb) {
      transported.push(item);
      cb.onDone({ status: 'uploaded' });
      return () => {};
    },
  });

  const addedBuiltin = ctrl.enqueue([{ name: 'a.png', size: 10 }], { directoryId: null, useBuiltin: true });
  assert.equal(addedBuiltin[0].useBuiltin, true);
  const builtinUrl = U.buildUploadUrl(transported[0]);
  assert.equal(new URLSearchParams(builtinUrl.split('?')[1]).get('use_builtin'), 'true');
  assert.equal(new URLSearchParams(builtinUrl.split('?')[1]).get('directory_id'), null);

  const addedCustom = ctrl.enqueue([{ name: 'b.png', size: 10 }], { directoryId: 5 });
  assert.equal(addedCustom[0].useBuiltin, false);
  const customUrl = U.buildUploadUrl(transported[1]);
  assert.equal(new URLSearchParams(customUrl.split('?')[1]).get('use_builtin'), null);
  assert.equal(new URLSearchParams(customUrl.split('?')[1]).get('directory_id'), '5');

  // Also verify UploadModal.pickOptions logic when dirId === "" and builtin_dir_id == null
  const modalSlice = sliceBetween(source, 'function UploadModal(', 'function UploadDrawer(');
  const enqueuedOpts = [];
  const runtime = createReactRuntime();
  const htm = () => () => null;
  htm.bind = () => (strings, ...vals) => {
    // Capture handleFiles / onChange props indirectly via pickOptions inspection; also check rendered tree
    return { strings, vals };
  };
  assert.match(modalSlice, /useBuiltin:\s*!dirId\s*&&\s*builtinId\s*==\s*null/);
  // Simulate UploadModal pickOptions directly from the exact expression in UploadModal
  const pickCode = sliceBetween(modalSlice, 'const pickOptions = () =>', 'const handleFiles =');
  const pickCtx = vm.createContext({ dirId: '', builtinId: null, albumId: '', organizeByDate: true, skipDuplicates: true });
  vm.runInContext(pickCode + '\nthis.pick = pickOptions;', pickCtx);
  assert.deepEqual({ ...pickCtx.pick() }, {
    directoryId: null,
    useBuiltin: true,
    collectionId: null,
    organizeByDate: true,
    skipDuplicates: true,
  });
  pickCtx.dirId = '9';
  assert.deepEqual({ ...pickCtx.pick() }, {
    directoryId: 9,
    useBuiltin: false,
    collectionId: null,
    organizeByDate: true,
    skipDuplicates: true,
  });
  pickCtx.dirId = '';
  pickCtx.builtinId = 2;
  assert.deepEqual({ ...pickCtx.pick() }, {
    directoryId: 2,
    useBuiltin: false,
    collectionId: null,
    organizeByDate: true,
    skipDuplicates: true,
  });
  void runtime;
  void htm;
  void enqueuedOpts;
});

// ---------- BUG-16: add-to-album toast reads added_count ----------
test('BUG-16: v2-explore.js and app.js read r.added_count before fallback', async () => {
  const exploreSrc = readFile('static/v2-explore.js');
  const appSrc = readFile('static/app.js');

  const exploreFn = sliceBetween(exploreSrc, 'const addSelectedToAlbum =', 'const createAlbumFromSelection =');
  const appFn = sliceBetween(appSrc, 'const addSelectedToOtherAlbum =', 'const createAlbumFromSelection =');

  async function runAdd(fnCode, fnName, response) {
    const toasts = [];
    const ctx = vm.createContext({
      selectedPayload: () => ({ imageIds: [1, 2], videoIds: [3] }),
      setSelAlbumMenu: () => {},
      post: async () => response,
      tr: makeTr(),
      toast: (m) => toasts.push(m),
      onAlbumsChanged: () => {},
      loadAlbums: () => {},
    });
    vm.runInContext(fnCode + `\nthis.fn = ${fnName};`, ctx);
    await ctx.fn(10, 'Travel');
    return toasts[0];
  }

  assert.equal(await runAdd(exploreFn, 'addSelectedToAlbum', { added_count: 1 }), '已加入 1 個項目到「Travel」');
  assert.equal(await runAdd(appFn, 'addSelectedToOtherAlbum', { added_count: 1 }), '已加入 1 個項目到「Travel」');
  assert.equal(await runAdd(exploreFn, 'addSelectedToAlbum', { added_count: 0 }), '已加入 0 個項目到「Travel」');
  assert.equal(await runAdd(appFn, 'addSelectedToOtherAlbum', { added_count: 0 }), '已加入 0 個項目到「Travel」');
  assert.equal(await runAdd(exploreFn, 'addSelectedToAlbum', { added: 2 }), '已加入 2 個項目到「Travel」');
  assert.equal(await runAdd(appFn, 'addSelectedToOtherAlbum', {}), '已加入 3 個項目到「Travel」');
});

// ---------- BUG-20: downloadSelected single vs zip ----------
test('BUG-20: downloadSelected uses ?download=1 for 1 item and POST /api/media/download-zip + blob for >= 2 items', async () => {
  const source = readFile('static/app.js');
  const fnCode = sliceBetween(source, 'const downloadSelected =', 'const trashSelected =');

  function makeHarness({ selectedMedia, fetchImpl }) {
    const clicks = [];
    const toasts = [];
    const createdUrls = [];
    const revokedUrls = [];
    const events = [];
    class FakeEvent {
      constructor(type) { this.type = type; }
    }
    const ctx = vm.createContext({
      selectedMedia,
      selectedImages: selectedMedia.filter(it => it.type !== 'video'),
      selectedVideos: selectedMedia.filter(it => it.type === 'video'),
      tr: makeTr(),
      toast: (m) => toasts.push(m),
      fetch: fetchImpl,
      window: { dispatchEvent: (e) => events.push(e.type) },
      Event: FakeEvent,
      URL: {
        createObjectURL(blob) {
          const u = `blob:mock/${createdUrls.length + 1}`;
          createdUrls.push({ u, blob });
          return u;
        },
        revokeObjectURL(u) {
          revokedUrls.push(u);
        },
      },
      document: {
        body: { appendChild() {} },
        createElement(tag) {
          assert.equal(tag, 'a');
          const el = {
            href: '',
            download: '',
            clicked: false,
            removed: false,
            click() { el.clicked = true; clicks.push({ href: el.href, download: el.download }); },
            remove() { el.removed = true; },
          };
          return el;
        },
      },
    });
    vm.runInContext(fnCode + '\nthis.downloadSelected = downloadSelected;', ctx);
    return { downloadSelected: ctx.downloadSelected, clicks, toasts, createdUrls, revokedUrls, events };
  }

  // 1 photo
  let fetchCalled = false;
  const singlePhoto = makeHarness({
    selectedMedia: [{ id: 42, type: 'image', name: 'cat.jpg' }],
    fetchImpl: async () => { fetchCalled = true; },
  });
  await singlePhoto.downloadSelected();
  assert.equal(fetchCalled, false);
  assert.deepEqual(singlePhoto.clicks, [{ href: '/api/file/42?download=1', download: 'cat.jpg' }]);
  assert.deepEqual(singlePhoto.toasts, ['開始下載 1 個檔案']);

  // 1 video
  const singleVideo = makeHarness({
    selectedMedia: [{ video_id: 9, type: 'video', name: 'clip.mp4' }],
    fetchImpl: async () => { fetchCalled = true; },
  });
  await singleVideo.downloadSelected();
  assert.deepEqual(singleVideo.clicks, [{ href: '/api/video-file/9?download=1', download: 'clip.mp4' }]);

  // Multi-item zip download
  const fetchCalls = [];
  const multi = makeHarness({
    selectedMedia: [
      { id: 1, type: 'image', name: 'a.jpg' },
      { video_id: 5, type: 'video', name: 'b.mp4' },
    ],
    fetchImpl: async (url, opts) => {
      fetchCalls.push({ url, opts });
      return {
        ok: true,
        status: 200,
        headers: { get: (k) => (k === 'Content-Disposition' ? 'attachment; filename="bundle.zip"' : null) },
        async blob() { return { size: 123, type: 'application/zip' }; },
      };
    },
  });
  await multi.downloadSelected();
  assert.equal(fetchCalls.length, 1);
  assert.equal(fetchCalls[0].url, '/api/media/download-zip');
  assert.equal(fetchCalls[0].opts.method, 'POST');
  assert.deepEqual(JSON.parse(fetchCalls[0].opts.body), { image_ids: [1], video_ids: [5] });
  assert.equal(multi.createdUrls.length, 1);
  assert.deepEqual(multi.clicks, [{ href: 'blob:mock/1', download: 'bundle.zip' }]);
  assert.deepEqual(multi.revokedUrls, ['blob:mock/1']);
  assert.deepEqual(multi.toasts, ['開始下載 2 個檔案']);

  // Non-OK HTTP response shows toast and does not create object URL
  const failing = makeHarness({
    selectedMedia: [
      { id: 1, type: 'image', name: 'a.jpg' },
      { id: 2, type: 'image', name: 'b.jpg' },
    ],
    fetchImpl: async () => ({
      ok: false,
      status: 400,
      statusText: 'Bad Request',
      async json() { return { detail: '沒有可下載的檔案。' }; },
    }),
  });
  await failing.downloadSelected();
  assert.equal(failing.createdUrls.length, 0);
  assert.deepEqual(failing.toasts, ['沒有可下載的檔案。']);
});

// ---------- BUG-21: moments point chip filter ----------
test('BUG-21: moments effectiveFilter checks pointCount for kindFilter === "point"', () => {
  const source = readFile('static/v2-moments.js');
  const slice = sliceBetween(source, 'const clipCount =', 'const visibleItems =');

  function evalEffective({ kindFilter, items }) {
    const ctx = vm.createContext({
      kindFilter,
      items,
      isClip: (it) => it.end_ms != null,
    });
    vm.runInContext(slice + '\nthis.effectiveFilter = effectiveFilter;', ctx);
    return ctx.effectiveFilter;
  }

  // point items absent while clips present -> resets to "all"
  assert.equal(
    evalEffective({ kindFilter: 'point', items: [{ id: 1, end_ms: 1000 }] }),
    'all',
  );
  // point items present while clips absent -> preserves "point"
  assert.equal(
    evalEffective({ kindFilter: 'point', items: [{ id: 2, end_ms: null }] }),
    'point',
  );
  // clip items absent while points present -> resets to "all"
  assert.equal(
    evalEffective({ kindFilter: 'clip', items: [{ id: 2, end_ms: null }] }),
    'all',
  );
});
