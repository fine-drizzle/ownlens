const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFile } = require('./_harness.cjs');

function loadUploadUtils() {
  const source = readFile('static/v2-upload.js');
  const context = {
    window: {},
    tr: (s, params) => {
      if (!params) return s;
      return s.replace(/\{(\w+)\}/g, (_, k) => String(params[k] ?? `{${k}}`));
    },
    URLSearchParams,
    console,
  };
  vm.runInNewContext(source, context, { filename: 'static/v2-upload.js' });
  return context.window.V2UploadUtils;
}

test('filterCandidateFiles drops OS junk and unsupported extensions', () => {
  const U = loadUploadUtils();
  const cfg = {
    videos_enabled: false,
    image_exts: ['.jpg', '.png'],
    video_exts: [],
  };
  const files = [
    { name: 'photo.JPG', size: 100 },
    { name: 'Thumbs.db', size: 12 },
    { name: '.DS_Store', size: 12 },
    { name: 'clip.mp4', size: 200 },
    { name: 'note.txt', size: 10 },
    { name: 'pic.png', size: 50 },
  ];
  const res = U.filterCandidateFiles(files, cfg);
  assert.deepEqual([...res.accepted.map(f => f.name)], ['photo.JPG', 'pic.png']);
  assert.equal(res.ignored, 2);
  assert.equal(res.unsupported, 2);
});

test('queue controller tracks progress, duplicates, failure, retry, and completion', () => {
  const U = loadUploadUtils();
  const calls = [];
  const completes = [];
  let latest = [];

  const ctrl = U.createQueueController({
    maxConcurrent: 1,
    transport(item, cb) {
      const entry = { item, cb, aborted: false };
      calls.push(entry);
      return () => { entry.aborted = true; cb.onError({ aborted: true }); };
    },
    onChange(next) { latest = next; },
    onComplete(info) { completes.push(info); },
  });

  ctrl.enqueue([
    { name: 'a.jpg', size: 100, lastModified: 1000 },
    { name: 'b.jpg', size: 100, lastModified: 2000 },
    { name: 'c.jpg', size: 100, lastModified: 3000 },
  ], { directoryId: 7, collectionId: 3, organizeByDate: true, skipDuplicates: true });

  assert.equal(calls.length, 1);
  assert.equal(latest[0].status, 'uploading');
  assert.equal(latest[1].status, 'queued');

  calls[0].cb.onProgress(50, 100);
  assert.equal(latest[0].progress, 50);
  assert.equal(U.summarizeQueue(latest).pct, 17);

  calls[0].cb.onDone({ status: 'uploaded' });
  assert.equal(latest[0].status, 'uploaded');
  assert.equal(calls.length, 2);

  calls[1].cb.onDone({ status: 'duplicate', added_to_collection: true });
  assert.equal(latest[1].status, 'duplicate');
  assert.equal(calls.length, 3);

  calls[2].cb.onError({ message: 'disk error', status: 500 });
  assert.equal(latest[2].status, 'failed');
  assert.equal(completes.length, 1);
  assert.deepEqual({ ...completes[0] }, { needsScan: true, needsRefresh: true });

  const sum = U.summarizeQueue(latest);
  assert.equal(sum.uploaded, 1);
  assert.equal(sum.duplicate, 1);
  assert.equal(sum.failed, 1);
  assert.equal(sum.done, 2);

  // Retry failed item
  ctrl.retry(latest[2].id);
  assert.equal(calls.length, 4);
  assert.equal(latest[2].status, 'uploading');
  calls[3].cb.onDone({ status: 'uploaded' });
  assert.equal(latest[2].status, 'uploaded');
  assert.equal(completes.length, 2);
  assert.deepEqual({ ...completes[1] }, { needsScan: true, needsRefresh: false });
});

test('buildUploadUrl encodes target directory, album, and flags', () => {
  const U = loadUploadUtils();
  const url = U.buildUploadUrl({
    name: 'my photo.jpg',
    directoryId: 4,
    collectionId: 9,
    organizeByDate: false,
    skipDuplicates: true,
    lastModified: 1700000000000,
  });
  assert.ok(url.startsWith('/api/uploads/file?'));
  const params = new URLSearchParams(url.split('?')[1]);
  assert.equal(params.get('filename'), 'my photo.jpg');
  assert.equal(params.get('directory_id'), '4');
  assert.equal(params.get('collection_id'), '9');
  assert.equal(params.get('organize_by_date'), 'false');
  assert.equal(params.get('skip_duplicates'), 'true');
  assert.equal(params.get('last_modified_ms'), '1700000000000');
});
