// Run with the app's Python environment and Playwright on NODE_PATH:
// node --test tests/browser/ux-state.cjs
const { before, after, test } = require('node:test');
const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const { once } = require('node:events');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const readline = require('node:readline');
const { chromium } = require('playwright');

let server, stopped, fixtureDir, base, browser;
before(async () => {
  const root = path.resolve(__dirname, '../..');
  const venv = path.join(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  fixtureDir = fs.mkdtempSync(path.join(os.tmpdir(), 'lis-browser-'));
  server = spawn(process.env.PYTHON || (fs.existsSync(venv) ? venv : 'python'),
    [path.join(__dirname, 'ux_fixture.py'), fixtureDir], { stdio: ['pipe', 'pipe', 'inherit'], windowsHide: true });
  stopped = once(server, 'exit');
  const lines = readline.createInterface({ input: server.stdout });
  for await (const line of lines) {
    if (line.startsWith('UX_FIXTURE_PORT=')) {
      base = 'http://127.0.0.1:' + Number(line.split('=')[1]);
      break;
    }
  }
  assert.ok(base, 'fixture server failed to start');
  browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL || 'chrome', headless: true });
});
after(async () => {
  await browser?.close();
  if (server) {
    server.stdin.end('stop\n');
    await stopped;
  }
  if (fixtureDir) fs.rmSync(fixtureDir, { recursive: true, force: true });
});
async function pageFor(t, mobile = false) {
  const page = await browser.newPage({ locale: 'zh-TW',
    viewport: mobile ? { width: 390, height: 844 } : { width: 1365, height: 900 } });
  page.setDefaultTimeout(5000);
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  t.after(async () => { await page.close(); assert.deepEqual(errors, []); });
  return page;
}
function gate() {
  let release;
  const promise = new Promise(resolve => { release = resolve; });
  return { promise, release };
}
async function paint(page) {
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
}

test('photo viewer contains keyboard focus through loading, retry and navigation', async t => {
  const p = await pageFor(t);
  const held = gate();
  await p.route('**/api/images/4', async r => {
    await held.promise;
    await r.fulfill({ status: 503, json: { detail: 'Photo temporarily offline' } });
  }, { times: 1 });
  t.after(held.release);
  await p.goto(base + '/#library');
  const opener = p.getByRole('button', { name: '開啟 qa-4.jpg', exact: true });
  const dialog = p.getByRole('dialog', { name: '詳細檢視' });
  const close = dialog.getByRole('button', { name: '關閉（Esc）' });
  const focused = locator => locator.evaluate(el => el === document.activeElement);
  await opener.press('Enter');
  await close.waitFor();
  assert.equal(await focused(close), true);
  await p.keyboard.press('Tab');
  assert.equal(await focused(close), true);
  held.release();
  await dialog.getByRole('alert').waitFor();
  await p.keyboard.press('Control+k');
  assert.equal(await focused(close), true);
  await p.keyboard.press('Tab');
  assert.equal(await focused(dialog.getByRole('button', { name: '重試' })), true);
  await p.keyboard.press('Tab');
  assert.equal(await focused(close), true);
  await p.keyboard.press('Shift+Tab');
  assert.equal(await focused(dialog.getByRole('button', { name: '重試' })), true);
  await p.keyboard.press('Enter');
  await dialog.locator('.vw-fname').waitFor();
  assert.equal(await focused(close), true);
  await p.keyboard.press('Shift+Tab');
  assert.equal(await dialog.evaluate(el => el.contains(document.activeElement)), true);
  await p.keyboard.press('Tab');
  assert.equal(await focused(close), true);
  await p.keyboard.press('Control+k');
  assert.equal(await focused(close), true);
  await p.keyboard.press('ArrowRight');
  await dialog.getByText('qa-3.jpg', { exact: true }).waitFor();
  assert.equal(await dialog.evaluate(el => el.contains(document.activeElement)), true);
  await dialog.getByRole('button', { name: '加到相簿' }).click();
  await p.keyboard.press('Escape');
  await dialog.getByRole('menu').waitFor({ state: 'hidden' });
  await dialog.getByRole('complementary', { name: '資訊' }).waitFor();
  await p.keyboard.press('Escape');
  await dialog.getByRole('complementary', { name: '資訊' }).waitFor({ state: 'hidden' });
  await p.keyboard.press('Escape');
  await dialog.waitFor({ state: 'hidden' });
  assert.equal(await focused(opener), true);
  assert.equal(await p.locator('.v2-tile.sel').count(), 0);
  await p.keyboard.press('Control+k');
  assert.equal(await focused(p.getByRole('searchbox')), true);
});

test('photo viewer closes during loading and failure and restores its opener', async t => {
  const p = await pageFor(t);
  const held = gate();
  t.after(held.release);
  await p.route('**/api/images/4', async route => {
    await held.promise;
    await route.fulfill({ status: 503, json: { detail: 'Photo temporarily offline' } });
  });
  await p.goto(base + '/#library');
  const opener = p.getByRole('button', { name: '開啟 qa-4.jpg', exact: true });
  const dialog = p.getByRole('dialog', { name: '詳細檢視' });
  await opener.press('Enter');
  await dialog.getByRole('status').waitFor();
  await p.keyboard.press('Escape');
  await dialog.waitFor({ state: 'hidden' });
  assert.equal(await opener.evaluate(el => el === document.activeElement), true);
  held.release();
  await opener.press('Enter');
  await dialog.getByRole('alert').waitFor();
  await p.keyboard.press('Escape');
  await dialog.waitFor({ state: 'hidden' });
  assert.equal(await opener.evaluate(el => el === document.activeElement), true);
});

test('photo viewer restores the clicked album thumbnail in the phone layout', async t => {
  const p = await pageFor(t, true);
  await p.goto(base + '/#albums/1');
  const opener = p.getByRole('button', { name: '開啟 qa-1.jpg', exact: true });
  await opener.click();
  const dialog = p.getByRole('dialog', { name: '詳細檢視' });
  await dialog.locator('.vw-fname').waitFor();
  assert.equal(await dialog.getByRole('complementary', { name: '資訊' }).count(), 0);
  const bounds = await dialog.boundingBox();
  assert.equal(Math.round(bounds.width), p.viewportSize().width);
  assert.equal(Math.round(bounds.height), p.viewportSize().height);
  await dialog.getByRole('button', { name: '關閉（Esc）' }).click();
  await dialog.waitFor({ state: 'hidden' });
  assert.equal(await opener.evaluate(el => document.activeElement === el), true);
});

test('review keeps the latest filter when the previous request finishes late', async t => {
  const p = await pageFor(t);
  await p.addInitScript(() => localStorage.setItem('lis.guide.seen.review', '1'));
  const slow = gate(), requested = gate();
  await p.route('**/api/review-queue?tag_id=1&*', async route => {
    requested.release();
    const result = await route.fetch();
    await slow.promise;
    await route.fulfill({ response: result });
  });
  await p.goto(base + '/#review');
  const filter = p.locator('.strip-bar select');
  await p.locator('.review-row').first().waitFor();
  await filter.selectOption('1');
  await requested.promise;
  await filter.selectOption('2');
  await p.getByText('qa-2.jpg', { exact: true }).waitFor();
  const arrived = p.waitForResponse(r => r.url().includes('review-queue?tag_id=1'));
  slow.release();
  await arrived;
  await paint(p);
  assert.deepEqual(await p.locator('.rname').allTextContents(), ['qa-2.jpg']);
});

test('review blocks stale decisions on failure and recovers in the selected filter', async t => {
  const p = await pageFor(t);
  await p.addInitScript(() => localStorage.setItem('lis.guide.seen.review', '1'));
  await p.goto(base + '/#review');
  await p.locator('.review-row').first().waitFor();
  await p.route('**/api/review-queue?tag_id=2&*', route =>
    route.fulfill({ status: 503, json: { detail: 'Queue offline' } }), { times: 1 });
  await p.locator('.strip-bar select').selectOption('2');
  await p.getByRole('alert').filter({ hasText: 'Queue offline' }).waitFor();
  assert.equal(await p.locator('.review-row').count(), 0);
  assert.equal(await p.getByRole('button', { name: '全部接受' }).isDisabled(), true);
  await p.getByRole('button', { name: '重試', exact: true }).click();
  await p.getByText('qa-2.jpg', { exact: true }).waitFor();
});

test('one review decision in flight ignores repeated and conflicting shortcuts', async t => {
  const p = await pageFor(t);
  await p.addInitScript(() => localStorage.setItem('lis.guide.seen.review', '1'));
  const held = gate(), received = gate(), decisions = [];
  await p.route('**/api/review-queue/batch', async route => {
    decisions.push(route.request().postDataJSON());
    received.release();
    await held.promise;
    await route.fulfill({ json: { ok: true, count: 1 } });
  });
  await p.goto(base + '/#review');
  await p.locator('.review-row').first().waitFor();
  await p.getByRole('button', { name: '逐張', exact: true }).click();
  await p.keyboard.press('1');
  await received.promise;
  await p.keyboard.press('2');
  await p.keyboard.press('1');
  await paint(p);
  held.release();
  await paint(p);
  assert.deepEqual(decisions.map(d => d.action), ['approve']);
});

test('onboarding guide auto-opens once per page and replays via help button', async t => {
  const p = await pageFor(t);
  await p.goto(base + '/#label');
  const labelGuide = p.getByRole('dialog', { name: '標記教學示意' });
  await labelGuide.waitFor();
  await labelGuide.getByRole('button', { name: '下一步' }).click();
  await labelGuide.getByRole('button', { name: '下一步' }).click();
  await labelGuide.getByRole('button', { name: '開始使用' }).click();
  await labelGuide.waitFor({ state: 'hidden' });

  await p.reload();
  await p.locator('.labeler-head').waitFor();
  assert.equal(await labelGuide.count(), 0);

  await p.getByRole('button', { name: '教學示意' }).click();
  await labelGuide.waitFor();
  await labelGuide.getByRole('button', { name: '跳過' }).click();
  await labelGuide.waitFor({ state: 'hidden' });

  await p.goto(base + '/#review');
  const reviewGuide = p.getByRole('dialog', { name: '覆核教學示意' });
  await reviewGuide.waitFor();
  await reviewGuide.getByRole('button', { name: '跳過' }).click();
  await reviewGuide.waitFor({ state: 'hidden' });

  await p.reload();
  await p.locator('.review-bar').waitFor();
  assert.equal(await reviewGuide.count(), 0);

  await p.getByRole('button', { name: '教學示意' }).click();
  await reviewGuide.waitFor();
  await p.keyboard.press('Escape');
  await reviewGuide.waitFor({ state: 'hidden' });
});

const people = [1, 2, 3].map(id => ({ id, name: 'Person ' + id, source_count: 4, image_count: 4, cover_image_id: id }));
async function personsPage(t) {
  const p = await pageFor(t);
  await p.route('**/api/face/status', r => r.fulfill({ json: { enabled: true, persons: 3, faces: 12 } }));
  await p.route('**/api/persons', r => r.fulfill({ json: people }));
  await p.goto(base + '/#people');
  await p.locator('.person-card').first().waitFor();
  return p;
}
test('merge target must still be one of the checked people', async t => {
  const p = await personsPage(t);
  const cards = p.locator('.person-select');
  await cards.nth(0).click();
  await cards.nth(1).click();
  await p.locator('.merge-suggestion select').selectOption('1');
  await cards.nth(0).click();
  await cards.nth(2).click();
  let merges = 0;
  await p.route('**/api/persons/merge', r => { merges++; return r.fulfill({ json: {} }); });
  const merge = p.getByRole('button', { name: '合併', exact: true });
  if (await merge.isEnabled()) await merge.click();
  await paint(p);
  assert.equal(merges, 0, 'sent a merge for an unchecked person');
  await p.locator('.merge-suggestion select').selectOption('2');
  await merge.click();
  await p.locator('.toast').getByText('人物已合併。', { exact: true }).waitFor();
  assert.equal(merges, 1);
});

test('late face request cannot replace a newer split dialog', async t => {
  const p = await personsPage(t);
  const slow = gate(), requested = gate();
  await p.route('**/api/persons/*/faces', async r => {
    if (r.request().url().includes('/1/')) { requested.release(); await slow.promise; }
    await r.fulfill({ json: [{ id: 8, thumb_url: '/api/thumb/1' }] });
  });
  const split = p.getByRole('button', { name: '拆分', exact: true });
  await split.nth(0).click();
  await requested.promise;
  const close = p.getByRole('button', { name: '關閉', exact: true });
  if (await close.isVisible()) await close.click();
  await split.nth(1).click();
  await p.getByRole('heading', { name: 'Person 2 的人臉' }).waitFor();
  const arrived = p.waitForResponse(r => r.url().endsWith('/persons/1/faces'));
  slow.release();
  await arrived;
  await paint(p);
  assert.equal(await p.locator('.modal h3').innerText(), 'Person 2 的人臉');
  await close.focus();
  await p.keyboard.press('Tab');
  assert.equal(await p.locator('.modal input').evaluate(el => document.activeElement === el), true);
  await p.keyboard.press('Escape');
  await p.locator('.face-pick-grid').waitFor({ state: 'hidden' });
  assert.equal(await split.nth(1).evaluate(el => document.activeElement === el), true);
});

async function explorePage(t) {
  const p = await pageFor(t);
  const photo = id => ({ type: 'image', id, name: 'qa-' + id + '.jpg' });
  await p.route('**/api/lucky?*', r => r.fulfill({ json: { items: r.request().url().includes('exclude=') ?
    [photo(3)] : [photo(1), photo(2)] } }));
  await p.route('**/api/homepage?*', r => r.fulfill({ json: { recent_added: [photo(1)] } }));
  await p.goto(base + '/#explore');
  await p.locator('.v2e-recent-tile').waitFor();
  return p;
}
test('a single photo in two explore sections can be used for similar search', async t => {
  const p = await explorePage(t);
  await p.locator('.v2e-lucky-grid .select-check').first().click({ force: true });
  const button = p.getByRole('button', { name: '找相似', exact: true });
  assert.equal(await button.isEnabled(), true);
  await button.click();
  await p.waitForURL('**/#library');
  assert.equal(await p.evaluate(() => JSON.parse(sessionStorage.getItem('lis:last-library-search')).similarTo), 1);
});
test('reroll drops selections which disappeared and keeps visible photos selected', async t => {
  const p = await explorePage(t);
  const tiles = p.locator('.v2e-lucky-grid .select-check');
  await tiles.nth(0).click({ force: true });
  await tiles.nth(1).click({ force: true });
  await p.getByRole('button', { name: '再抽一次' }).click();
  await p.locator('.v2e-lucky-grid img[alt="qa-3.jpg"]').waitFor();
  assert.match(await p.locator('.v2-selbar').innerText(), /已選 1/);
  await p.keyboard.press('Escape');
  await p.locator('.v2-selbar').waitFor({ state: 'hidden' });
});

for (const [tab, endpoint, empty] of [['dups', 'duplicate-review', '沒有找到重複的項目'], ['trash', 'trash', '回收桶是空的']]) {
  test(tab + ' distinguishes an unavailable list from an empty list and supports retry', async t => {
    const p = await pageFor(t);
    let offline = true;
    await p.route('**/api/' + endpoint, r => offline ? r.fulfill({ status: 503, json: { detail: 'List offline' } }) : r.continue());
    await p.goto(base + '/#organize/' + tab);
    await p.getByRole('alert').filter({ hasText: 'List offline' }).waitFor();
    assert.equal(await p.getByRole('heading', { name: empty }).count(), 0);
    offline = false;
    await p.getByRole('button', { name: '重試', exact: true }).click();
    await p.getByRole('heading', { name: empty }).waitFor();
  });
}

for (const mobile of [false, true]) {
  test(`organize navigation switches sections ${mobile ? 'on mobile' : 'on desktop'}`, async t => {
    const p = await pageFor(t, mobile);
    await p.goto(base + '/#organize/tags');
    const nav = p.getByRole('navigation', { name: '整理' });
    for (const [label, tab] of [['重複', 'dups'], ['回收桶', 'trash'], ['標籤', 'tags']]) {
      const button = nav.getByRole('button', { name: new RegExp(label) });
      await button.focus();
      await p.keyboard.press('Enter');
      await p.waitForURL(`**/#organize/${tab}`);
      assert.equal(await button.getAttribute('aria-current'), 'page');
      await p.locator('#organize-panel').getByRole('heading', { name: label, exact: true }).waitFor();
    }
    assert.equal(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  });
}

test('Explore sections expose a failed read and recover independently', async t => {
  const p = await pageFor(t);
  for (const pattern of ['**/api/lucky?*', '**/api/persons', '**/api/homepage?*']) {
    await p.route(pattern, r => r.fulfill({ status: 503, json: { detail: 'Temporarily offline' } }), { times: 1 });
  }
  await p.goto(base + '/#explore');
  const lucky = p.getByRole('region', { name: '好手氣' });
  const people = p.getByRole('region', { name: '人物', exact: true });
  const recent = p.getByRole('region', { name: '最近加入' });
  for (const section of [lucky, people, recent]) await section.getByRole('alert').waitFor();
  await lucky.getByRole('button', { name: '再抽一次' }).click();
  await lucky.locator('.card').first().waitFor();
  await people.getByRole('button', { name: '重試' }).click();
  await people.getByText(/尚未偵測到人物/).waitFor();
  await recent.getByRole('button', { name: '重試' }).click();
  await recent.locator('.card').first().waitFor();
});
test('rerunning setup on a phone reads current settings and continues to folders', async t => {
  const p = await pageFor(t, true);
  await p.goto(base + '/#settings/general');
  const restart = p.getByRole('button', { name: '重跑設定精靈' });
  await restart.waitFor();
  const status = await (await p.request.get(base + '/api/onboarding/status')).json();
  const original = status.defaults.video_preset;
  const changed = status.video_presets.find(preset => preset !== original);
  const presetUrl = base + '/api/videos/preset';
  // Change the preset after opening Settings to exercise the refresh on rerun.
  await p.request.post(presetUrl, { data: { preset: changed } });
  const saves = [];
  p.on('request', req => {
    if (req.url().endsWith('/api/onboarding/complete')) saves.push(req.postDataJSON());
  });
  try {
    for (const width of [320, 390]) {
      await p.setViewportSize({ width, height: 844 });
      await restart.click();
      const wizard = p.locator('.setup-wizard');
      assert.equal(await wizard.getByRole('checkbox', { name: /影片抽幀/ }).isChecked(), true);
      assert.equal(await wizard.getByRole('checkbox', { name: /Caption/ }).count(), 0);
      const preset = wizard.getByRole('combobox');
      assert.equal(await preset.inputValue(), changed);
      if (width === 390) await preset.selectOption(original);

      const next = wizard.getByRole('button', { name: '下一步：加入資料夾' });
      await next.scrollIntoViewIfNeeded();
      const bounds = await next.boundingBox();
      assert.ok(bounds.x >= 0 && bounds.x + bounds.width <= width);
      assert.equal(await wizard.locator('.wizard-body').evaluate(el => el.scrollWidth <= el.clientWidth), true);
      await next.click();
      await p.waitForURL('**/#settings/folders');
      await p.getByRole('button', { name: '加入資料夾…' }).waitFor();
      if (width === 320) {
        assert.deepEqual(saves, []);
        await p.getByRole('navigation', { name: '設定', exact: true })
          .getByRole('button', { name: '一般', exact: true }).click();
      }
    }
    assert.deepEqual(saves, [{ video_preset: original }]);
    const defaults = (await (await p.request.get(base + '/api/onboarding/status')).json()).defaults;
    assert.deepEqual(defaults, status.defaults);
  } finally {
    await p.request.post(presetUrl, { data: { preset: original } });
  }
});

test('keyboard skip link preserves the settings route and history', async t => {
  const p = await pageFor(t);
  await p.goto(base + '/#settings/general');
  const link = p.locator('.skip-link');
  await link.focus();
  const entries = await p.evaluate(() => history.length);
  await p.keyboard.press('Enter');
  await paint(p);
  assert.equal(new URL(p.url()).hash, '#settings/general');
  assert.equal(await p.evaluate(() => document.activeElement.id), 'main-content');
  assert.equal(await p.evaluate(() => history.length), entries);
});
test('opening an album URL in a new tab loads the requested album', async t => {
  const p = await pageFor(t);
  await p.goto(base + '/#albums/1');
  await p.locator('.album-detail-main').waitFor();
  assert.match(await p.locator('#main-content').innerText(), /QA photos/);
  await p.getByRole('button', { name: '回相簿列表' }).click();
  await p.waitForURL('**/#albums');
  await p.getByRole('button', { name: '打開相簿 QA photos' }).click();
  await p.locator('.album-detail-main').waitFor();
  await p.goBack();
  await p.getByRole('button', { name: '打開相簿 QA photos' }).waitFor();
  await p.goForward();
  await p.locator('.album-detail-main').waitFor();
});

test('visiting model settings preserves the disabled face preference', async t => {
  const p = await pageFor(t);
  let writes = 0;
  await p.route('**/api/face/enabled', r => { writes++; return r.continue(); });
  const response = p.waitForResponse(r => r.url().endsWith('/api/face/status'));
  await p.goto(base + '/#settings/models');
  await response;
  await paint(p);
  assert.equal(writes, 0, 'opening settings enabled face indexing');
  const toggle = p.getByRole('switch', { name: '啟用人臉辨識' });
  assert.equal(await toggle.getAttribute('aria-checked'), 'false');
  await toggle.click();
  await p.locator('[role="switch"][aria-label="啟用人臉辨識"][aria-checked="true"]').waitFor();
  assert.equal(writes, 1);
  await toggle.click();
  await p.locator('[role="switch"][aria-label="啟用人臉辨識"][aria-checked="false"]').waitFor();
});
test('DINO can be switched off in settings and stays off on reload', async t => {
  const p = await pageFor(t);
  await p.goto(base + '/#settings/models');
  const choice = p.getByRole('radiogroup', { name: 'DINOv2 模型' });
  const off = choice.getByRole('radio', { name: '關閉', exact: true });
  await off.click();
  await p.waitForFunction(() => document.querySelector('.v2s-seg [aria-checked="true"]')?.innerText === '關閉');
  await p.reload();
  await off.waitFor();
  assert.equal(await off.getAttribute('aria-checked'), 'true');
  await choice.getByRole('radio', { name: 'base', exact: true }).click();
});
test('leaving a pending tag creation keeps the newly selected tag open', async t => {
  const p = await pageFor(t);
  const slow = gate(), created = gate();
  await p.route('**/api/tags', async r => {
    if (r.request().method() !== 'POST') return r.continue();
    const result = await r.fetch();
    created.release();
    await slow.promise;
    await r.fulfill({ response: result });
  });
  await p.goto(base + '/#organize/tags');
  await p.getByRole('button', { name: '新增標籤', exact: true }).click();
  await p.getByPlaceholder('例如：旗袍').fill('New QA tag');
  await p.getByRole('button', { name: '建立標籤' }).click();
  await created.promise;
  await p.locator('.v2t-row[data-id="2"]').click();
  slow.release();
  await p.locator('.v2t-row-name').filter({ hasText: 'New QA tag' }).waitFor();
  await paint(p);
  assert.match(await p.locator('.v2t-name').innerText(), /Tag 2/);
});
test('browser Back restores the video player after a frame search from Explore', async t => {
  const p = await pageFor(t);
  await p.route('**/api/lucky?*', r => r.fulfill({ json: { items: [
    { type: 'video', video_id: 1, name: 'qa-clip.mp4', duration: 3, rep_ts: 1, play_status: 'direct' }
  ] } }));
  await p.goto(base + '/#explore');
  await p.locator('.v2e-lucky-grid .card').click();
  await p.locator('.vp-card video').waitFor();
  await p.locator('.vp-card .vw-sim-btn').click();
  await p.locator('.vp-card .vw-apply').click();
  await p.waitForURL('**/#library');
  await p.goBack();
  await p.waitForURL('**/#explore');
  await p.locator('.vp-card video').waitFor();
  assert.match(await p.locator('.vp-card').innerText(), /qa-clip/);
});
test('video viewer opens its shared info panel above the mobile library', async t => {
  const p = await pageFor(t, true);
  await p.setViewportSize({ width: 320, height: 720 });
  await p.goto(base + '/#library');
  await p.getByRole('button', { name: '播放 qa-clip.mp4', exact: true }).click();
  const viewer = p.getByRole('dialog', { name: 'qa-clip.mp4' });
  const info = viewer.getByRole('button', { name: '資訊', exact: true });
  const panel = viewer.getByRole('complementary', { name: '資訊', exact: true });
  await viewer.waitFor();
  assert.equal(await panel.count(), 0);
  await info.click();
  await panel.locator('.vw-path-box').filter({ hasText: 'qa-clip.mp4' }).waitFor();
  assert.match(await panel.locator('.vw-stat-card').first().innerText(), /160 × 120/);
  await p.keyboard.press('Escape');
  await panel.waitFor({ state: 'hidden' });
  assert.equal(await info.evaluate(el => el === document.activeElement), true);
  await viewer.getByRole('button', { name: '更多', exact: true }).click();
  await viewer.getByRole('menuitem', { name: '下載影片', exact: true }).waitFor();
});
test('mobile bottom navigation, Back and Forward preserve the destination', async t => {
  const p = await pageFor(t, true);
  await p.goto(base + '/#library');
  const nav = p.locator('.mobile-nav');
  for (const [label, hash] of [['探索', 'explore'], ['相簿', 'albums'], ['時刻收藏', 'moments'], ['更多', 'settings/general']]) {
    await nav.getByRole('button', { name: label, exact: true }).click();
    await p.waitForURL('**/#' + hash);
    assert.equal(await nav.getByRole('button', { name: label, exact: true }).getAttribute('aria-current'), 'page');
    assert.equal(await p.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), true);
  }
  await p.goBack();
  await p.waitForURL('**/#moments');
  await p.goForward();
  await p.waitForURL('**/#settings/general');
});

test('mobile shows everyday filters before the collapsed image references', async t => {
  const p = await pageFor(t, true);
  await p.goto(base + '/#library');
  await p.getByRole('button', { name: '更多條件' }).click();
  const panel = p.getByRole('complementary', { name: '更多條件' });
  const album = panel.getByRole('checkbox', { name: /QA photos/ });
  const disclosure = panel.locator('summary', { hasText: '圖片相似' });
  await album.check();
  assert.equal(await panel.getByRole('switch', { name: '套用圖片相似' }).isVisible(), false);
  assert.ok((await album.boundingBox()).y < (await disclosure.boundingBox()).y);
  await disclosure.focus();
  await p.keyboard.press('Enter');
  await panel.getByRole('switch', { name: '套用圖片相似' }).waitFor();
  assert.equal(await panel.locator('.sim-slot:visible').count(), 5);
  await p.setViewportSize({ width: 1365, height: 900 });
  await disclosure.waitFor({ state: 'detached' });
  assert.equal(await album.isChecked(), true);
  assert.equal(await panel.locator('.sim-slot:visible').count(), 5);
});

test('ranked image results display relevance and retain the preferred browsing sort', async t => {
  const p = await pageFor(t);
  await p.goto(base + '/#library');
  const sort = p.getByRole('combobox', { name: '排序' });
  await sort.selectOption('added');
  await p.locator('.v2-tl-title', { hasText: /^\d{4} 年 \d{1,2} 月 \d{1,2} 日$/ }).first().waitFor();
  assert.equal(await p.locator('.v2-tl-title', { hasText: '依加入時間' }).count(), 0);
  await p.locator('.v2-search input[type=file]').setInputFiles(path.join(fixtureDir, 'qa-1.jpg'));
  await p.locator('.v2-tl-title', { hasText: '依相關度排序' }).waitFor();
  assert.equal(await sort.isDisabled(), true);
  assert.equal(await sort.locator('option:checked').innerText(), '依相關度排序');
  await p.getByRole('button', { name: '回到一般結果' }).click();
  await p.locator('.v2-tl-title', { hasText: /^\d{4} 年 \d{1,2} 月 \d{1,2} 日$/ }).first().waitFor();
  assert.equal(await sort.isEnabled(), true);
  assert.equal(await sort.inputValue(), 'added');
});

test('idle jobs report pending indexes and open their filtered list', async t => {
  const p = await pageFor(t);
  let offline = true;
  await p.route('**/api/jobs?limit=60', r => r.fulfill(offline ? { status: 503, json: {} } : { json: [] }));
  await p.goto(base + '/#settings/jobs');
  const strip = p.locator('.v2s-strip').first();
  await strip.getByText('無法取得工作狀態').waitFor();
  offline = false;
  await strip.getByRole('button', { name: '重試' }).click();
  await strip.getByText('目前沒有工作執行').waitFor();
  await strip.getByRole('button', { name: /項索引待處理/ }).click({ timeout: 30000 });
  const indexes = p.getByRole('region', { name: '索引', exact: true });
  assert.equal(await indexes.getByRole('radio', { name: /需要處理/ }).getAttribute('aria-checked'), 'true');
  assert.equal(await indexes.evaluate(el => el === document.activeElement), true);
  assert.equal(await indexes.getByText('完成', { exact: true }).count(), 0);
});

test('global filename search discards the scope of a previous album search', async t => {
  const p = await pageFor(t);
  await p.addInitScript(() => {
    localStorage.setItem('lis.searchScopes', JSON.stringify({ name: true, semantic: false, ocr: false }));
    sessionStorage.setItem('lis:last-library-search', JSON.stringify({ albumIds: [1], media: 'video' }));
  });
  await p.goto(base + '/#explore');
  await p.locator('#q').fill('qa-3.jpg');
  await p.locator('#q').press('Enter');
  await p.getByRole('button', { name: '開啟 qa-3.jpg' }).waitFor();
  assert.equal(await p.locator('.v2-tile').count(), 1);
});

test('uploaded image stays active when narrowing by filename, including an album scope', async t => {
  const p = await pageFor(t);
  await p.addInitScript(() => localStorage.setItem('lis.searchScopes', JSON.stringify({ name: true, semantic: false, ocr: false })));
  await p.goto(base + '/#albums/1');
  await p.locator('.album-detail-main').waitFor();
  const input = p.locator('.v2-search input[type="file"]');
  await input.setInputFiles({ name: 'invalid.txt', mimeType: 'text/plain', buffer: Buffer.from('text') });
  await p.locator('.toast').filter({ hasText: '不是圖片' }).waitFor();
  assert.equal(new URL(p.url()).hash, '#albums/1');
  const result = p.waitForResponse(r => r.url().includes('/api/search/by-image?'));
  await input.setInputFiles(path.join(fixtureDir, 'qa-1.jpg'));
  assert.equal((await result).status(), 200);
  await p.getByRole('button', { name: '開啟 qa-1.jpg' }).waitFor();
  assert.equal(await p.locator('.v2-tile').count(), 1);
  const search = p.locator('#q');
  await search.fill('qa-2');
  const filtered = p.waitForResponse(r => r.url().includes('/api/search/by-image?'));
  await search.press('Enter');
  const response = await filtered;
  const lane = new URLSearchParams(new URL(response.url()).searchParams.get('library'));
  assert.equal(lane.get('collections'), '1');
  assert.equal(lane.get('name'), 'qa-2');
  assert.equal(response.status(), 200);
  await p.getByRole('heading', { name: '查無結果' }).waitFor();
  assert.equal(await p.locator('.v2-tile').count(), 0);
  await p.getByRole('button', { name: '移除查詢圖' }).waitFor();
});

test('clearing a selection also clears the previous Shift-click range', async t => {
  const p = await pageFor(t);
  await p.goto(base + '/#library');
  const tiles = p.locator('.v2-tile');
  await tiles.first().locator('[role="checkbox"]').click({ force: true });
  await p.getByRole('button', { name: '加到相簿', exact: true }).click();
  await p.getByRole('menu', { name: '加到相簿' }).waitFor();
  await p.keyboard.press('Escape');
  await p.locator('.v2-selbar').waitFor({ state: 'hidden' });
  await tiles.last().locator('.v2-tile-open').click({ modifiers: ['Shift'] });
  assert.equal(await p.locator('.v2-tile.sel').count(), 0);
  assert.equal(await p.getByRole('menu', { name: '加到相簿' }).count(), 0);
});

test('partial trash keeps the failed photo selected and leaves other photos untouched', async t => {
  const p = await pageFor(t);
  await p.route('**/api/trash', r => r.request().method() === 'POST'
    ? r.fulfill({ json: { trashed: [1], trashed_videos: [], failed: [{ id: 2, error: 'File busy' }] } })
    : r.continue());
  await p.goto(base + '/#library');
  const pick = id => p.getByRole('checkbox', { name: '選取 qa-' + id + '.jpg', exact: true });
  await pick(1).click({ force: true });
  await pick(2).click({ force: true });
  await p.locator('.v2-selbar').getByRole('button', { name: '移到回收桶' }).click();
  await p.locator('.toast').filter({ hasText: 'File busy' }).waitFor();
  assert.equal(await p.getByRole('button', { name: '開啟 qa-1.jpg' }).count(), 0);
  assert.equal(await p.getByRole('checkbox', { name: '取消選取 qa-2.jpg', exact: true }).getAttribute('aria-checked'), 'true');
  assert.equal(await pick(3).getAttribute('aria-checked'), 'false');
});

test('trash and restore a synthetic photo through the library and organize pages', async t => {
  const p = await pageFor(t);
  let draws = 0;
  const finishDraw = gate();
  t.after(() => finishDraw.release());
  await p.route('**/api/lucky?*', async r => {
    draws++;
    await finishDraw.promise;
    await r.fulfill({ json: { items: [1, 4].map(id => ({ type: 'image', id, name: 'qa-' + id + '.jpg' })) } });
  });
  await p.goto(base + '/#library');
  const pick = p.getByRole('checkbox', { name: '選取 qa-4.jpg', exact: true });
  await pick.click({ force: true });
  await p.locator('.v2-selbar').getByRole('button', { name: '移到回收桶' }).click();
  await pick.waitFor({ state: 'hidden' });
  assert.equal(draws, 1);
  finishDraw.release();
  await p.locator('.app-nav [data-view="explore"]').click();
  const lucky = p.locator('.v2e-lucky-grid');
  await lucky.getByAltText('qa-1.jpg').waitFor();
  assert.equal(await lucky.getByAltText('qa-4.jpg').count(), 0);
  assert.equal(draws, 1, 'returning to Explore must preserve the current draw');
  await p.locator('.app-nav [data-view="organize"]').click();
  await p.getByRole('navigation', { name: '整理' }).getByRole('button', { name: /回收桶/ }).click();
  const card = p.locator('.v2o-trashcard').filter({ hasText: 'qa-4.jpg' });
  await card.getByRole('button', { name: '還原', exact: true }).click();
  await p.getByRole('heading', { name: '回收桶是空的' }).waitFor();
  await p.getByRole('button', { name: '回圖庫', exact: true }).click();
  await pick.waitFor();
  assert.equal(await pick.getAttribute('aria-checked'), 'false');
});

test('trash undo retries after failure and immediately restores the library item', async t => {
  const p = await pageFor(t);
  t.after(async () => { await p.request.post(base + '/api/trash/restore-all').catch(() => {}); });
  const restoreBodies = [];
  let restoreAttempts = 0;
  await p.route('**/api/trash/restore', async route => {
    restoreBodies.push(route.request().postDataJSON());
    restoreAttempts++;
    if (restoreAttempts === 1) {
      await route.fulfill({ status: 503, json: { detail: 'Restore temporarily unavailable' } });
    } else {
      await route.continue();
    }
  });
  await p.goto(base + '/#library');
  const pick = p.getByRole('checkbox', { name: '選取 qa-4.jpg', exact: true });
  await pick.click({ force: true });
  const trashed = p.waitForResponse(r => r.url().endsWith('/api/trash') && r.request().method() === 'POST');
  await p.locator('.v2-selbar').getByRole('button', { name: '移到回收桶' }).click();
  const trashResponse = await trashed;
  const trashRequest = trashResponse.request().postDataJSON();
  const trashResult = await trashResponse.json();
  assert.equal(trashRequest.include_undo, true);
  assert.equal(trashResult.undo_items.length, 1);
  await pick.waitFor({ state: 'hidden' });

  const toast = p.locator('.toast');
  await toast.getByRole('button', { name: '復原', exact: true }).click();
  await toast.getByText('Restore temporarily unavailable', { exact: false }).waitFor();
  assert.equal(await pick.count(), 0);
  assert.deepEqual(restoreBodies[0], {
    ids: [trashResult.undo_items[0].id],
    expected_names: { [trashResult.undo_items[0].id]: trashResult.undo_items[0].stored_name },
  });

  const restored = p.waitForResponse(r => r.url().endsWith('/api/trash/restore') && r.status() === 200);
  await toast.getByRole('button', { name: '重試', exact: true }).click();
  assert.equal((await restored).status(), 200);
  await toast.getByText('已還原 1 個項目', { exact: false }).waitFor();
  await pick.waitFor();
  assert.equal(new URL(p.url()).hash, '#library');
  assert.equal(await pick.getAttribute('aria-checked'), 'false');
  assert.deepEqual(restoreBodies[1], restoreBodies[0]);
});

test('phone More opens trash and restores a deleted photo', async t => {
  const p = await pageFor(t, true);
  t.after(async () => { await p.request.post(base + '/api/trash/restore-all').catch(() => {}); });
  await p.goto(base + '/#library');
  const pick = p.getByRole('checkbox', { name: '選取 qa-4.jpg', exact: true });
  await pick.click({ force: true });
  await p.locator('.v2-selbar').getByRole('button', { name: '移到回收桶' }).click();
  await pick.waitFor({ state: 'hidden' });

  await p.getByRole('navigation', { name: 'Mobile navigation' })
    .getByRole('button', { name: '更多', exact: true }).click();
  await p.getByRole('button', { name: /回收桶/ }).click();
  await p.waitForURL('**/#organize/trash');
  const card = p.locator('.v2o-trashcard').filter({ hasText: 'qa-4.jpg' });
  await card.getByRole('button', { name: '還原', exact: true }).click();
  await p.getByRole('heading', { name: '回收桶是空的' }).waitFor();
  await p.getByRole('button', { name: '回圖庫', exact: true }).click();
  await p.waitForURL('**/#library');
  await pick.waitFor();
  assert.equal(await pick.getAttribute('aria-checked'), 'false');
});
