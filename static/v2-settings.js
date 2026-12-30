/* Settings page v3.
   window.SettingsV2({ toast, tab, onTab, onGo, onRestartWizard })
   Left sub-navigation with five tabs + cross-tab quick search; one place per task:
     Background — summary bar (pause/resume all), active jobs (one row each; pause stops
                  its lane, cancel keeps completed work), recently finished (shows failure
                  count), index table (all indexes grouped by category, single state-based
                  action per row: Build / Backfill / Pause / Resume), auto-processing for
                  new files (immediate / nightly schedule / manual, /api/jobs/schedule mode).
     Folders    — directories and scanning only; pose indexing lives under Background.
     Models     — model selection (primary CLIP, DINOv2, face toggle), memory residency,
                  download source.
     General    — appearance & display (theme/language/UI scale), album suggestion
                  threshold, setup wizard, sign out, desktop privacy.
     Advanced   — search score, video sampling density, nudity rules, system diagnostics,
                  developer tools.
   Legacy #settings/dev maps to Advanced. Helpers from app.js (Icon / api / post / put /
   del / patch / NudenetPanel / LoadFailure / readUiScale / writeUiScale / UI_SCALES) are
   resolved at render time because this script loads before app.js (same as v2-shell.js). */
(() => {
  const { useState, useEffect, useCallback, useRef } = React;
  const html = htm.bind(React.createElement);

  const fmtN = (n) => Math.floor(Number(n) || 0).toLocaleString();
  const eta = (s) => !(s > 0) || !isFinite(s) ? ""
    : s < 60 ? tr("剩不到 1 分") : s < 3600 ? tr("剩約 {n} 分", { n: Math.round(s / 60) })
    : tr("剩約 {n} 小時", { n: (s / 3600).toFixed(1) });
  const pad2 = (n) => String(n).padStart(2, "0");
  const when = (iso) => {
    if (!iso) return "";
    const d = new Date(iso);
    if (isNaN(d)) return "";
    const today = new Date(); today.setHours(0, 0, 0, 0);
    const day = new Date(d); day.setHours(0, 0, 0, 0);
    const hm = `${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
    const diff = Math.round((today - day) / 86400000);
    if (diff === 0) return tr("今天 {t}", { t: hm });
    if (diff === 1) return tr("昨天 {t}", { t: hm });
    return `${d.getMonth() + 1}/${d.getDate()} ${hm}`;
  };

  // ---------- Icons (Phosphor-style inline 24x24 strokes; no external requests) ----------
  const PATHS = {
    jobs: "M4.5 9A8 8 0 0118.4 6.6L20 8M20 4v4h-4M19.5 15A8 8 0 015.6 17.4L4 16M4 20v-4h4",
    folders: "M3 8h6l2 2h10v9H3zM6 5h5l1.5 1.5",
    cpu: "M7 7h10v10H7zM10 10h4v4h-4zM9.5 4v3M14.5 4v3M9.5 17v3M14.5 17v3M4 9.5h3M4 14.5h3M17 9.5h3M17 14.5h3",
    gear: "M12 9a3 3 0 100 6 3 3 0 000-6zM12 3v2.5M12 18.5V21M4.2 7.5l2.2 1.3M17.6 15.2l2.2 1.3M4.2 16.5l2.2-1.3M17.6 8.8l2.2-1.3",
    wrench: "M14.5 5.5a4 4 0 00-5 5L4 16l4 4 5.5-5.5a4 4 0 005-5l-2.5 2.5-3-1-1-3z",
    pause: "M8 5.5v13M16 5.5v13",
    play: "M8 5.2v13.6L19 12z",
    x: "M6.5 6.5l11 11M17.5 6.5l-11 11",
    clock: "M12 3.5a8.5 8.5 0 100 17 8.5 8.5 0 000-17zM12 7.5V12l3 2",
    check: "M5 12.5l4.5 4.5L19 7.5",
    caretRight: "M9.5 6.5L15 12l-5.5 5.5",
    caretDown: "M6.5 9.5L12 15l5.5-5.5",
    info: "M12 3.5a8.5 8.5 0 100 17 8.5 8.5 0 000-17zM12 11v5.2M12 7.9v.1",
    queue: "M4 6h16M4 12h16M4 18h10",
    dashed: "M12 3.5v2M12 18.5v2M3.5 12h2M18.5 12h2M6 6l1.4 1.4M16.6 16.6L18 18M6 18l1.4-1.4M16.6 7.4L18 6",
    dot: "M12 10.5a1.5 1.5 0 100 3 1.5 1.5 0 000-3z",
    spin: "M4.5 9A8 8 0 0118.4 6.6L20 8M20 4v4h-4M19.5 15A8 8 0 015.6 17.4L4 16M4 20v-4h4",
    folder: "M3 7a2 2 0 012-2h4l2 2h8a2 2 0 012 2v8a2 2 0 01-2 2H5a2 2 0 01-2-2z",
    folderPlus: "M3 7a2 2 0 012-2h4l2 2h8a2 2 0 012 2v8a2 2 0 01-2 2H5a2 2 0 01-2-2zM12 10.5v5M9.5 13h5",
    arrowUpRight: "M7 17L17 7M9 7h8v8",
    sliders: "M4 7h9M17 7h3M15 4.5v5M4 17h3M11 17h9M9 14.5v5",
    users: "M9 11a3 3 0 100-6 3 3 0 000 6zM2.5 20c1.4-3.2 3.8-4.8 6.5-4.8s5.1 1.6 6.5 4.8M16 6.2a3 3 0 010 5.6M18 15.4c2 .8 3.2 2.3 3.6 4.6",
    list: "M9 6h11M9 12h11M9 18h11M4 6l1 1 2-2M4 12l1 1 2-2M4 18l1 1 2-2",
    undo: "M4 9h10a5 5 0 010 10H8M4 9l4-4M4 9l4 4",
    pose: "M12 5.5a1.5 1.5 0 100 3 1.5 1.5 0 000-3M12 9v5M12 11l-3.5 2M12 11l3.5 2M12 14l-2 5M12 14l2 5",
    shirt: "M9.5 4l2.5 1.8L14.5 4 19 6.6 17 10l-1.4-.8V20H8.4V9.2L7 10 5 6.6z",
    sort: "M4 6h10M4 12h7M4 18h4M17 5v14M14 16l3 3 3-3",
    box: "M5 5h14v14H5zM5 9h14M9 5v14",
    notebook: "M6 4h12v16H6zM9 4v16M12 8h4M12 12h4",
    search: "M11 4.5a6.5 6.5 0 100 13 6.5 6.5 0 000-13zM16 16l4 4",
    moon: "M19 14.5A7.5 7.5 0 019.5 5a7.5 7.5 0 109.5 9.5z",
    sun: "M12 8a4 4 0 100 8 4 4 0 000-8zM12 2.8v2M12 19.2v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2.8 12h2M19.2 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4",
    phone: "M8 3.5h8a1.5 1.5 0 011.5 1.5v14a1.5 1.5 0 01-1.5 1.5H8A1.5 1.5 0 016.5 19V5A1.5 1.5 0 018 3.5zM11 17.5h2",
    wifi: "M5 10.5a10 10 0 0114 0M8.2 13.8a5.5 5.5 0 017.6 0M11.6 17.2h.8",
    copy: "M9 9h10v10H9zM5 15H4a1 1 0 01-1-1V4a1 1 0 011-1h10a1 1 0 011 1v1",
    refresh: "M4.5 9A8 8 0 0118.4 6.6L20 8M20 4v4h-4M19.5 15A8 8 0 015.6 17.4L4 16M4 20v-4h4",
    upload: "M12 16V4m-4 4 4-4 4 4M4 16v2a2 2 0 002 2h12a2 2 0 002-2v-2",
  };
  function Ico({ name, size = 15, style, fill = false, className }) {
    const d = PATHS[name];
    if (!d) return null;
    return html`<svg class=${className || undefined} width=${size} height=${size} viewBox="0 0 24 24" fill=${fill ? "currentColor" : "none"}
      stroke=${fill ? "none" : "currentColor"} stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"
      aria-hidden="true" style=${style}><path d=${d} /></svg>`;
  }

  // Segmented control: [[key, label, icon?], ...]
  function Seg({ opts, value, onPick, label, disabled }) {
    return html`
      <div class="v2s-seg" role="radiogroup" aria-label=${label}>
        ${opts.map(([k, l, icon]) => html`
          <button key=${String(k)} type="button" role="radio" aria-checked=${k === value} disabled=${disabled}
                  class=${k === value ? "on" : ""} onClick=${() => k !== value && onPick(k)}>
            ${icon ? html`<${Ico} name=${icon} size=${13} />` : null}${l}
          </button>`)}
      </div>`;
  }
  function Switch({ on, onClick, label, disabled }) {
    return html`<button type="button" role="switch" class="v2s-switch" aria-checked=${on} aria-label=${label}
                        disabled=${disabled} onClick=${onClick}><span></span></button>`;
  }
  // Large radio option card (auto-processing, sampling density)
  function Choice({ on, title, body, meta, onPick }) {
    return html`
      <button type="button" class=${"v2s-choice" + (on ? " on" : "")} role="radio" aria-checked=${on} onClick=${onPick}>
        <span class="t"><span class="dot"></span>${title}</span>
        <span class="b">${body}</span>
        ${meta ? html`<span class="m">${meta}</span>` : null}
      </button>`;
  }
  const PageHead = ({ title, desc }) => html`
    <header class="v2s-head">
      <h1>${title}</h1>
      ${desc ? html`<p>${desc}</p>` : null}
    </header>`;
  const SecHead = ({ title, sub, children }) => html`
    <div class="v2s-sec-head">
      <h2>${title}</h2>
      ${sub ? html`<span class="sub">${sub}</span>` : null}
      ${children ? html`<span class="grow"></span>${children}` : null}
    </div>`;
  const SkeletonStack = ({ count = 4 }) => html`
    <div class="v2s-stack" aria-busy="true" aria-label=${tr("載入中…")}>
      ${Array.from({ length: count }).map((_, i) => html`
        <div class="v2s-skel-row" key=${i}>
          <div class="v2s-skel" style=${{ width: `${30 + (i % 3) * 12}%` }}></div>
          <span style=${{ flex: 1 }}></span>
          <div class="v2s-skel" style=${{ width: "120px" }}></div>
          <div class="v2s-skel" style=${{ width: "64px" }}></div>
        </div>`)}
    </div>`;

  // ================= Background Processing =================

  const JOB_LABELS = {
    scan_index: () => tr("掃描資料夾"), backfill_model: () => tr("補建 CLIP 向量"),
    backfill_visual: () => tr("相似影像"), pose_index: () => tr("姿態"),
    video_index: () => tr("影片取樣"), video_remux: () => tr("影片換殼"),
    video_transcode: () => tr("影片轉檔"), retrain: () => tr("重訓標籤分類器"),
    rescore_all: () => tr("重算標籤分數"), switch_primary: () => tr("切換主要模型"),
    auto_organize_scan: () => tr("自動整理掃描"), face_index: () => tr("人臉辨識"),
    collection_retrain: () => tr("相簿推薦重訓"), ocr_index: () => tr("圖中文字"),
    nudenet_index: () => tr("裸露判定"), backfill_regions: () => tr("視覺軸"),
    backfill_video_axes: () => tr("影片幀的視覺軸"), backfill_chapters: () => tr("章節"),
    retrain_all_gates: () => tr("重訓全部標籤門檻"), moment_sync: () => tr("收藏幀"),
  };
  const jobName = (j) => {
    const name = JOB_LABELS[j.kind] ? JOB_LABELS[j.kind]() : j.kind;
    const axes = j.payload && j.payload.axes;
    if ((j.kind === "backfill_regions" || j.kind === "backfill_video_axes") && Array.isArray(axes) && axes.length) {
      return name + " · " + axes.map(key => {
        const base = key.replace(/_sam2$/, "");
        if (base === "interaction") return;
        return AXIS_NAMES[base] ? AXIS_NAMES[base]() : key;
      }).join(tr("、"));
    }
    return name;
  };
  const jobPct = (j) => {
    const p = j.progress || {};
    if (p.pct != null) return Math.max(0, Math.min(100, p.pct));
    if (p.download && p.download.pct != null) return Math.max(0, Math.min(100, p.download.pct));
    if (p.total) return Math.min(100, 100 * (p.done || 0) / p.total);
    if (p.segments_total) return 100 * (p.segments_done || 0) / p.segments_total;
    return 0;
  };
  // Subtitle for an active job row describing its current work.
  const jobPhase = (j) => {
    const p = j.progress || {};
    const bits = [];
    if (p.step) bits.push(tr("步驟 {n}/{m}", { n: p.step, m: p.steps_total || "?" }));
    if (p.name) bits.push(tr("正在處理 {name}", { name: p.name }));
    else if (p.current) bits.push(String(p.current).split(/[\\/]/).pop());
    if (p.faces_found) bits.push(tr("已找到 {n} 張臉", { n: fmtN(p.faces_found) }));
    if (p.people_found) bits.push(tr("找到 {n} 個人", { n: fmtN(p.people_found) }));
    if (p.download && p.download.pct != null) bits.push(tr("下載模型 {pct}%", { pct: p.download.pct }));
    return bits.join(" · ") || (j.state === "queued" ? tr("排隊中") : tr("處理中"));
  };
  const jobMeta = (j) => {
    const p = j.progress || {};
    const pct = Math.floor(jobPct(j));
    const parts = [];
    if (p.total) parts.push(`${fmtN(p.done)} / ${fmtN(p.total)} (${pct}%)`);
    else if (p.segments_total) parts.push(`${tr("區段 {n}/{m}", { n: p.segments_done || 0, m: p.segments_total })} (${pct}%)`);
    else if (p.pct != null) parts.push(`${pct}%`);
    if (j.state === "running" && !j.paused && p.eta_s) parts.push(eta(p.eta_s));
    return parts.join(" · ");
  };

  // Index table rows: query each source's actual state independently; any unreachable API
  // (disabled feature or unmigrated DB) should not break the whole table, so try each individually.
  // lane = queue lane controlled by the pause button; kinds = job kinds counted as running for this row.
  const AXIS_NAMES = {
    scene: () => tr("場景"), clothing: () => tr("衣著"), interaction: () => tr("互動"), exposure: () => tr("穿著程度"),
  };
  const AXIS_TEXT = {
    scene: [() => tr("比對背景"), () => tr("排除人物後比對背景。特寫可能沒有足夠的背景可供比較。")],
    clothing: [() => tr("比對衣著花色與款式"), () => tr("排除皮膚與背景後，比對衣著花色與款式。處理較耗時。")],
    interaction: [() => tr("兩人之間的距離與接觸。"), () => tr("比對畫面裡兩個人之間的距離與接觸方式。還在實驗中，結果可能不穩定。")],
    exposure: [() => tr("「穿著程度」篩選與找相似。"), () => tr("依裸露判定的遮／露框與手腳膚色比例算出穿著程度，不需要另外的模型。")],
  };
  const RECIPE_TEXT = {
    scene: {
      sam2: () => tr("新版：依 SAM2 人物輪廓排除人物，再產生背景 DINO 向量。"),
    },
    clothing: {
      sam2: () => tr("新版：整個人物去背，不分上下身，產生 DINO、語意與顏色向量。保留皮膚、頭髮與衣物，不是純衣物分割。"),
    },
    exposure: {
      sam2: () => tr("新版：NudeNet 搭配 SAM2 人物輪廓，只評軀幹與臀腿，膚色只在輪廓內取樣。"),
    },
  };
  const matchesRow = (j, r) => r.kinds.includes(j.kind) &&
    (!r.axes || !j.payload || !Array.isArray(j.payload.axes) || r.axes.some(a => j.payload.axes.includes(a)));
  async function loadIndexRows() {
    const rows = [];
    const get = async (url) => { try { return await api(url); } catch (e) { return null; } };
    const [stats, visual, face, pose, ocr, nude, regions, videos, vaxes, chap, moments] = await Promise.all([
      get("/api/stats"), get("/api/visual/status"), get("/api/face/status"), get("/api/pose/status"),
      get("/api/ocr/status"), get("/api/nudenet/status"), get("/api/regions/status"), get("/api/videos"),
      get("/api/videos/axes/status"), get("/api/videos/chapters/status"), get("/api/moments/sync/status")]);
    if (stats) rows.push({
      key: "clip", g: "base", name: tr("語意索引"), tech: stats.primary_model || "CLIP", unit: tr("張"),
      done: stats.indexed || 0, total: stats.images || 0, lane: "library", kinds: ["scan_index", "backfill_model", "switch_primary"],
      desc: tr("文字搜尋與語意比對，與 SAM2 共用。"),
      long: tr("為照片和影片取樣幀建立語意向量，掃描新檔時自動建立。"),
      build: () => post("/api/index/start"),
    });
    if (visual && visual.enabled) {
      const act = (visual.models || []).find(m => m.active) || {};
      rows.push({
        key: "dino", g: "base", name: tr("相似影像"), tech: act.key || "DINOv2", unit: tr("張"),
        done: act.indexed || 0, total: visual.total || 0, lane: "visual", kinds: ["backfill_visual"],
        desc: tr("以 DINOv2 比對構圖與質感。"),
        long: tr("找相似時比對構圖、光線與質感。換模型（模型 › 相似影像）後要重新補齊。"),
        links: [["cpu", tr("換模型"), "models"]],
        build: () => post("/api/visual/backfill"),
      });
    }
    if (face && face.enabled) rows.push({
      key: "face", g: "people", name: tr("人臉辨識"), tech: "InsightFace", unit: tr("項"),
      done: face.indexed || 0, total: face.total || 0, lane: "recognition", kinds: ["face_index"],
      desc: tr("人物分群與「人物」篩選。"),
      long: tr("偵測每張臉並分群成人物。分群結果在人物頁命名、合併或拆開。"),
      links: [["users", tr("開啟人物頁"), "@people"]],
      build: () => post("/api/face/index"),
    });
    if (pose) {
      const done = pose.images.done + pose.frames.done, pending = pose.images.pending + pose.frames.pending;
      rows.push({
        key: "pose", g: "people", name: tr("姿態"), tech: "RTMPose", unit: tr("項"),
        done, total: done + pending, lane: "recognition", kinds: ["pose_index"],
        desc: tr("姿勢搜尋、人數篩選。"),
        long: tr("找出畫面裡的每個人和骨架關鍵點。姿勢搜尋、人數篩選、裸露判定都以它為基礎。偵測參數在 config/pose_config.yaml。"),
        build: () => post("/api/pose/index"),
      });
    }
    if (ocr) {
      const im = ocr.images || {}, fr = ocr.frames || {};
      rows.push({
        key: "ocr", g: "content", name: tr("圖中文字"), tech: "OCR", unit: tr("項"),
        done: (im.done || 0) + (fr.done || 0), total: (im.eligible || 0) + (fr.eligible || 0),
        failed: (im.errors || 0) + (fr.errors || 0), lane: "ocr", kinds: ["ocr_index"],
        est: !ocr.downloaded && ocr.model && ocr.model.approx_download_mb ? tr("首次下載約 {n} MB", { n: ocr.model.approx_download_mb }) : "",
        desc: tr("搜得到截圖、看板、字幕上的字。"),
        long: tr("辨識照片與影片幀裡的文字，搜尋時選「圖中文字」範圍就會比對這裡。建立後，新檔案依「自動處理」的設定一起處理。"),
        build: () => post("/api/ocr/index", { frames: true }),
      });
    }
    if (nude) {
      const im = nude.images || {}, fr = nude.frames || {}, sc = nude.scenes || {};
      rows.push({
        key: "nudenet", g: "content", name: tr("裸露判定"), tech: "NudeNet", unit: tr("項"),
        done: (im.done || 0) + (fr.done || 0) + (sc.done || 0),
        total: (im.eligible || 0) + (fr.eligible || 0) + (sc.eligible || 0),
        failed: (nude.persons && nude.persons.errors) || 0, lane: "nudenet", kinds: ["nudenet_index"],
        est: !nude.downloaded && nude.model && nude.model.approx_download_mb ? tr("首次下載約 {n} MB", { n: nude.model.approx_download_mb }) : "",
        desc: tr("「裸露程度」與部位篩選。"),
        long: tr("對姿態找到的每個人跑一次偵測，篩選的「裸露程度」與部位條件讀這裡。分級規則改了只重算等級，不重跑模型。"),
        links: [["sliders", tr("分級規則"), "advanced"]],
        build: () => post("/api/nudenet/index", { frames: true }),
      });
    }
    if (regions) {
      Object.entries(regions.spaces || {}).forEach(([key, row]) => {
        const base = key.replace(/_sam2$/, "");
        const sam2 = base !== key;
        const switchable = !!RECIPE_TEXT[base];
        if (switchable && !sam2) return;
        const text = AXIS_TEXT[base];
        const detail = switchable ? RECIPE_TEXT[base].sam2() : (text ? text[1]() : (row.label || ""));
        rows.push({
          key: `axis:${key}`, g: switchable ? "axes-new" : "axes", name: AXIS_NAMES[base] ? AXIS_NAMES[base]() : (row.label || key),
          tech: switchable ? "SAM2" : "",
          unavailable: row.optional && !row.available,
          est: row.optional && !row.available ? tr("需先準備 SAM2 模型") : "",
          exp: base === "interaction", unit: tr("張"),
          done: row.indexed || 0, total: row.eligible || 0,
          failed: (row.outcomes && row.outcomes.failed) || 0, lane: "general", kinds: ["backfill_regions"],
          axes: [key], desc: detail, long: detail,
          links: null,
          build: () => post("/api/regions/backfill", { axes: [key] }),
        });
      });
    }
    if (videos && videos.enabled) {
      const list = videos.videos || [];
      rows.push({
        key: "vsample", g: "video", name: tr("影片取樣"), unit: tr("支"),
        done: list.filter(v => v.indexed_at).length, total: list.length, lane: "video", kinds: ["video_index"],
        desc: tr("從每支影片抽出畫面；其他影片索引都以這些畫面為準。"),
        long: tr("從每支影片抽出畫面並建立語意向量。章節、影片幀的視覺軸都以這些畫面為準。抽多密在 進階 › 影片取樣密度。"),
        links: [["sliders", tr("取樣密度"), "advanced"]],
        build: () => post("/api/videos/index-all", {}),
        rebuild: () => post("/api/videos/rebuild-all", {}),
      });
      if (vaxes && vaxes.enabled) {
        for (const recipe of ["sam2"]) {
          const keys = Object.entries(vaxes.spaces || {})
            .filter(([k]) => k.endsWith("_sam2") === (recipe === "sam2"));
          if (keys.length) {
            const done = keys.reduce((s, [, r]) => s + (r.indexed || 0), 0);
            const total = keys.reduce((s, [, r]) => s + (r.eligible || 0), 0);
            const pendingAxes = keys.filter(([, r]) => (r.pending != null ? r.pending : (r.eligible || 0) - (r.indexed || 0)) > 0).map(([k]) => k);
            rows.push({
              key: `vaxes:${recipe}`, g: "video", name: tr("影片幀的視覺軸"), tech: "SAM2", unit: tr("項"),
              axes: keys.map(([k]) => k),
              unavailable: keys.some(([, r]) => r.optional && !r.available),
              done, total, lane: "video", kinds: ["backfill_video_axes"],
              desc: tr("新版：影片幀使用 SAM2 輪廓，與照片新版相同。"),
              long: tr("替影片抽樣幀建立 SAM2 版的場景、衣著與穿著程度向量（每一幀每一軸算一項）。"),
              links: null,
              build: () => post("/api/videos/axes/backfill", { axes: pendingAxes }),
            });
          }
        }
      }
      if (chap) rows.push({
        key: "chapters", g: "video", name: tr("章節"), unit: tr("支"),
        done: chap.done || 0, total: (chap.done || 0) + (chap.pending || 0), lane: "general", kinds: ["backfill_chapters"],
        desc: tr("依取樣畫面劃分章節。"),
        long: tr("影片取樣完成後，自動依畫面劃分章節。"),
        build: () => post("/api/videos/chapters/backfill"),
      });
      if (moments) rows.push({
        key: "moments", g: "video", name: tr("收藏幀"), unit: tr("幀"),
        done: Math.max(0, (moments.total || 0) - (moments.pending || 0)), total: moments.total || 0,
        lane: "video", kinds: ["moment_sync"],
        desc: tr("替收藏的那一幀存原尺寸副本，讓它搜得到。"),
        long: tr("收藏一幀之後，替那一刻存一張原尺寸副本並補成正式畫面，讓它也能被搜尋到。收藏增減時自動處理。"),
        build: () => post("/api/moments/sync"),
      });
    }
    return rows;
  }
  const GROUPS = [
    ["base", () => tr("基礎")],
    ["people", () => tr("人物")],
    ["content", () => tr("畫面內容")],
    ["axes-new", () => tr("視覺軸")],
    ["axes", () => tr("視覺軸 · 實驗性")],
    ["video", () => tr("影片")],
  ];

  function JobsPage({ toast, onGo, goPage }) {
    const [jobs, setJobs] = useState(null);
    const [jobsError, setJobsError] = useState(false);
    const [control, setControl] = useState(null);
    const [rows, setRows] = useState(null);
    const [filter, setFilter] = useState("all");
    const [open, setOpen] = useState(null);
    const [recentOpen, setRecentOpen] = useState(false);
    const [showAllRecent, setShowAllRecent] = useState(false);
    const [busy, setBusy] = useState(null);
    const indexSection = useRef(null);
    const jobsRequest = useRef(0);
    const alive = useRef(true);
    useEffect(() => () => { alive.current = false; }, []);

    const loadJobs = useCallback(async () => {
      const request = ++jobsRequest.current;
      try {
        const result = await api("/api/jobs?limit=60");
        if (alive.current && request === jobsRequest.current) { setJobs(result); setJobsError(false); }
        return result;
      } catch (e) {
        if (alive.current && request === jobsRequest.current) setJobsError(true);
        return null;
      }
    }, []);
    const loadControl = useCallback(async () => {
      try { const c = await api("/api/jobs/control"); if (alive.current) setControl(c); } catch (e) {}
    }, []);
    const loadRows = useCallback(async () => {
      const r = await loadIndexRows();
      if (alive.current) setRows(r);
    }, []);
    const refreshAll = useCallback(() => { loadJobs(); loadControl(); loadRows(); }, [loadJobs, loadControl, loadRows]);
    useEffect(() => { refreshAll(); }, [refreshAll]);

    // Poll while jobs are running; refresh the index table and queue state when the job count changes.
    const activeCount = (jobs || []).filter(isActiveJob).length;
    const allParked = (jobs || []).filter(isActiveJob).every(j => j.paused);
    useEffect(() => {
      if (!activeCount) return;
      const t = setInterval(loadJobs, allParked ? 5000 : 1500);
      return () => clearInterval(t);
    }, [activeCount, allParked, loadJobs]);
    const prevActive = useRef(activeCount);
    useEffect(() => {
      if (prevActive.current !== activeCount) { loadRows(); loadControl(); }
      prevActive.current = activeCount;
    }, [activeCount, loadRows, loadControl]);
    useEffect(() => {
      if (!activeCount) return;
      const t = setInterval(loadRows, 6000);
      return () => clearInterval(t);
    }, [activeCount, loadRows]);

    const laneLabel = (lane) => {
      const l = control && control.lanes.find(x => x.lane === lane);
      return l ? l.label : lane;
    };
    const active = (jobs || []).filter(isActiveJob)
      .sort((a, b) => (a.state === "running" ? 0 : 1) - (b.state === "running" ? 0 : 1) || a.id - b.id);
    const activeLanes = [...new Set(active.map(j => j.lane))];
    const lanePaused = (lane) => Boolean(control && (control.lanes.find(l => l.lane === lane) || {}).paused);

    const setLanes = async (lanes, pause) => {
      try {
        await post(pause ? "/api/jobs/pause" : "/api/jobs/resume", { lanes });
        await Promise.all([loadJobs(), loadControl()]);
      } catch (e) { toast(e.message); }
    };
    const toggleLane = async (lane) => {
      const was = lanePaused(lane);
      const names = active.filter(j => j.lane === lane).map(jobName);
      await setLanes([lane], !was);
      if (was) toast(tr("已繼續：{list}", { list: names.join(tr("、")) || laneLabel(lane) }));
      else toast(names.length > 1
        ? tr("已暫停「{lane}」佇列：{list}。已完成的部分保留。", { lane: laneLabel(lane), list: names.join(tr("、")) })
        : tr("已暫停「{name}」。已完成的部分保留。", { name: names[0] || laneLabel(lane) }));
    };
    const cancelJob = async (j) => {
      try {
        await post(`/api/jobs/${j.id}/cancel`);
        toast(tr("已取消「{name}」。已完成的部分保留，下次從這裡接著做。", { name: jobName(j) }));
        loadJobs();
      } catch (e) { toast(e.message); }
    };
    const retryJob = async (j) => {
      try { await post(`/api/jobs/${j.id}/retry`); toast(tr("已重新排入「{name}」", { name: jobName(j) })); loadJobs(); }
      catch (e) { toast(e.message); }
    };

    // ---- Summary bar ----
    const running = active.filter(j => j.state === "running" && !j.paused);
    const parked = active.filter(j => j.paused);
    const anyRunning = activeLanes.some(l => !lanePaused(l));
    const mode = control ? control.mode : null;
    const schedSum = !control ? "" : mode === "nightly" ? tr("每晚 {t} 自動補齊", { t: control.nightly.start })
      : mode === "instant" ? tr("新檔進來就處理") : tr("只在手動時處理");
    let stripTitle, tone;
    if (jobsError) { stripTitle = tr("無法取得工作狀態"); tone = "warn"; }
    else if (!jobs) { stripTitle = tr("載入中…"); tone = ""; }
    else if (running.length) { stripTitle = tr("正在處理 {n} 項", { n: running.length }); tone = "run"; }
    else if (parked.length) { stripTitle = tr("全部暫停中"); tone = "warn"; }
    else if (active.length) { stripTitle = tr("{n} 項排隊中", { n: active.length }); tone = "run"; }
    else { stripTitle = tr("目前沒有工作執行"); tone = rows && rows.length && rows.every(r => !(r.total > 0) || r.done >= r.total) ? "ok" : ""; }
    const subParts = [];
    if (running.length) {
      const names = running.map(jobName);
      subParts.push(names.slice(0, 2).join(tr("、")) + (names.length > 2 ? tr(" 等 {n} 項", { n: names.length }) : ""));
      if (parked.length) subParts.push(tr("另有 {n} 項暫停", { n: parked.length }));
    } else if (parked.length) subParts.push(tr("繼續時從上次進度開始"));
    if (schedSum) subParts.push(schedSum);
    const toggleAll = async () => {
      await setLanes(activeLanes, anyRunning);
      toast(anyRunning ? tr("全部暫停；已完成的部分保留") : tr("全部繼續"));
    };

    // ---- Recently completed (including failures with retry) ----
    const recent = (jobs || []).filter(j => j.state === "done" || j.state === "failed")
      .sort((a, b) => String(b.updated_at).localeCompare(String(a.updated_at)));
    const recentFailed = recent.filter(j => j.state === "failed").length;
    const recentVisible = showAllRecent ? recent : recent.slice(0, 8);

    // ---- Index table ----
    const statusOf = (r) => {
      const js = active.filter(j => matchesRow(j, r));
      if (js.length) {
        if (js.some(j => j.paused)) return "paused";
        return js.some(j => j.state === "running") ? "running" : "queued";
      }
      if (!(r.total > 0) || r.done >= r.total) return "done";
      return r.done === 0 ? "new" : "pending";
    };
    const build = async (r) => {
      setBusy(r.key);
      try {
        await r.build();
        toast(r.done ? tr("已排入「{name}」的 {n} 個待處理項目", { name: r.name, n: fmtN(r.total - r.done) })
          : tr("開始建立「{name}」", { name: r.name }));
        await loadJobs();
        loadControl();
      } catch (e) { toast(e.message); }
      finally { if (alive.current) setBusy(null); }
    };
    const rebuild = async (r) => {
      if (!await window.v2Confirm({ title: tr("從頭重建索引"), message: tr("會清掉「{name}」已建立的 {n} {unit}，從頭重新跑。確定？", { name: r.name, n: fmtN(r.done), unit: r.unit }), confirmLabel: tr("從頭重建"), danger: true })) return;
      try { await r.rebuild(); toast(tr("已排入：從頭重建「{name}」", { name: r.name })); loadJobs(); }
      catch (e) { toast(e.message); }
    };
    const follow = (to) => {
      if (!to) return;
      if (to[0] === "@") onGo(to.slice(1)); else goPage(to);
    };
    const all = rows || [];
    const counts = { all: all.length, todo: all.filter(r => statusOf(r) !== "done").length };
    counts.done = counts.all - counts.todo;
    const visible = all.filter(r => filter === "all" || (filter === "todo") === (statusOf(r) !== "done"));
    const STATE = {
      done: [tr("完成"), "check", "ok"], new: [tr("尚未建立"), "dashed", "muted"],
      running: null, queued: [tr("排隊中"), "clock", "muted"], paused: [tr("已暫停"), "pause", "warn"],
    };

    return html`
      <${PageHead} title=${tr("背景處理")}
                   desc=${tr("掃描、建立索引和其他背景工作都在這裡。全部在本機執行；隨時可以暫停，已完成的部分會保留。")} />

      <div class=${"v2s-strip" + (tone ? " is-" + tone : "")}>
        <span class=${"v2s-strip-dot " + tone}></span>
        <div class="v2s-strip-text">
          <span class="t">${stripTitle}</span>
          <span class="s">${subParts.join(" · ")}</span>
        </div>
        <div class="v2s-strip-acts">
          ${jobsError ? html`<button type="button" class="v2s-btn" onClick=${loadJobs}>${tr("重試")}</button>` : null}
          ${jobs && !jobsError && !active.length && counts.todo > 0 ? html`
            <button type="button" class="v2s-btn accent" onClick=${() => {
              setFilter("todo");
              setOpen(null);
              indexSection.current.focus({ preventScroll: true });
              indexSection.current.scrollIntoView({ block: "start", behavior: "smooth" });
            }}>${tr("{n} 項索引待處理", { n: counts.todo })}</button>` : null}
          ${activeLanes.length ? html`
            <button type="button" class="v2s-btn" onClick=${toggleAll}>
              <${Ico} name=${anyRunning ? "pause" : "play"} fill=${!anyRunning} />${anyRunning ? tr("全部暫停") : tr("全部繼續")}</button>` : null}
        </div>
      </div>

      <section class="v2s-section" id="v2s-jobs-active">
        <${SecHead} title=${tr("進行中")} sub=${tr("一條佇列一次跑一項，其餘排隊")} />
        ${jobs && !active.length ? html`
          <div class="v2s-emptybox">
            <${Ico} name="check" size=${15} />
            <span>${tr("沒有進行中的工作")}</span>
          </div>` : null}
        ${active.length ? html`
          <div class="v2s-stack">
            ${active.map(j => {
              const p = j.paused, q = !p && j.state === "queued";
              const blocker = q && active.find(y => y.lane === j.lane && y.state === "running");
              const mates = active.filter(y => y.lane === j.lane && y.id !== j.id).map(jobName);
              return html`
                <div class="v2s-act" key=${j.id}>
                  <div class="v2s-act-top">
                    <span class=${"v2s-act-ico" + (p ? " warn" : q ? " muted" : " run")}>
                      ${p ? html`<${Ico} name="pause" size=${15} />` : q ? html`<${Ico} name="clock" size=${16} />` : html`<span class="pulse"></span>`}
                    </span>
                    <div class="v2s-act-text">
                      <span class="n">${jobName(j)}</span>
                      <span class="s">${p ? tr("已暫停 · 已完成的部分保留")
                        : q ? tr("排隊中 · 等「{name}」完成", { name: blocker ? jobName(blocker) : tr("前一項") }) : jobPhase(j)}</span>
                    </div>
                    <span class="v2s-act-meta">${jobMeta(j)}</span>
                    <div class="v2s-act-btns">
                      <button type="button" class="v2s-ib" onClick=${() => toggleLane(j.lane)}
                              title=${p ? tr("繼續") : tr("暫停")} aria-label=${p ? tr("繼續") : tr("暫停")}>
                        <${Ico} name=${p ? "play" : "pause"} fill=${p} /></button>
                      <button type="button" class="v2s-ib dim" onClick=${() => cancelJob(j)}
                              title=${tr("取消（已完成的部分保留）")} aria-label=${tr("取消")}><${Ico} name="x" /></button>
                    </div>
                  </div>
                  <div class="v2s-bar"><div class=${p ? "warn" : q ? "muted" : "run"} style=${{ width: `${jobPct(j).toFixed(2)}%` }}></div></div>
                  ${p && mates.length ? html`<span class="v2s-act-note"><${Ico} name="info" size=${13} />${tr("同一條佇列的「{list}」也一起暫停", { list: mates.join(tr("、")) })}</span>` : null}
                  ${j.progress && j.progress.errors && j.progress.errors.length ? html`
                    <span class="v2s-act-note bad"><${Ico} name="info" size=${13} />${tr("{n} 個檔案處理失敗", { n: j.progress.errors.length })}</span>` : null}
                </div>`;
            })}
          </div>` : null}
        ${recent.length ? html`
          <button type="button" class="v2s-disclose" aria-expanded=${recentOpen} onClick=${() => setRecentOpen(v => !v)}>
            <${Ico} name=${recentOpen ? "caretDown" : "caretRight"} size=${13} />
            ${tr("最近完成 {n}", { n: recent.length })}
            ${recentFailed ? html`<span class="v2s-pill bad plain">${tr("{n} 失敗", { n: recentFailed })}</span>` : null}
          </button>` : null}
        ${recentOpen ? html`
          <div class="v2s-recent">
            ${recentVisible.map(j => html`
              <div class="v2s-recent-row" key=${j.id}>
                ${j.state === "failed" ? html`<span class="bad"><${Ico} name="x" size=${14} /></span>` : html`<span class="ok"><${Ico} name="check" size=${14} /></span>`}
                <span class="n">${jobName(j)} <span class="d">· ${j.state === "failed"
                  ? (j.error || tr("失敗"))
                  : (j.progress && j.progress.total ? tr("{n} 項", { n: fmtN(j.progress.total) }) : tr("完成"))}</span></span>
                ${j.state === "failed" ? html`<button type="button" class="v2s-link" onClick=${() => retryJob(j)}>${tr("重試")}</button>` : html`<span></span>`}
                <span class="w">${when(j.updated_at)}</span>
              </div>`)}
            ${recent.length > 8 ? html`
              <button type="button" class="v2s-link v2s-recent-more" onClick=${() => setShowAllRecent(v => !v)}>
                ${showAllRecent ? tr("只看最近 8 筆") : tr("顯示全部 {n} 筆", { n: recent.length })}
              </button>` : null}
          </div>` : null}
      </section>

      <section class="v2s-section" id="v2s-jobs-index" ref=${indexSection} tabindex="-1" aria-label=${tr("索引")}>
        <${SecHead} title=${tr("索引")} sub=${tr("建立之後才搜得到；點一列看細節")}>
          <${Seg} label=${tr("篩選索引")} value=${filter} onPick=${(k) => { setFilter(k); setOpen(null); }}
                  opts=${[["all", tr("全部 {n}", { n: counts.all })], ["todo", tr("需要處理 {n}", { n: counts.todo })], ["done", tr("已完成 {n}", { n: counts.done })]]} />
        <//>
        ${rows === null ? html`<${SkeletonStack} count=${5} />` : null}
        ${rows && !visible.length ? html`
          <div class="v2s-emptybox">
            <${Ico} name="check" size=${15} />
            <span>${filter === "todo" ? tr("所有索引都已處理完。") : tr("沒有符合的索引。")}</span>
          </div>` : null}
        ${GROUPS.map(([gk, glabel, ghint]) => {
          const list = visible.filter(r => r.g === gk);
          if (!list.length) return null;
          return html`
            <div class="v2s-group" key=${gk}>
              <div class="v2s-group-head">
                <span class="v2s-group-label">${glabel()}</span>
                ${ghint ? html`<span class="v2s-group-hint">· ${ghint()}</span>` : null}
              </div>
              <div class="v2s-stack">
                ${list.map(r => {
                  const st = statusOf(r);
                  const left = Math.max(0, r.total - r.done);
                  const pct = r.total > 0 ? Math.min(100, 100 * r.done / r.total) : 100;
                  const job = active.find(j => matchesRow(j, r));
                  const runPct = job ? Math.floor(jobPct(job)) : Math.floor(pct);
                  const map = r.unavailable ? [tr("需準備模型"), "info", "muted"]
                    : st === "running" ? [tr("處理中 {pct}%", { pct: runPct }), "spin", "accent"]
                    : st === "pending" ? [tr("待處理 {n}", { n: fmtN(left) }), "dot", "plain"] : STATE[st];
                  const act = r.unavailable ? null : { new: [tr("建立"), "primary", () => build(r)], pending: [tr("補齊"), "sec", () => build(r)],
                                paused: [tr("繼續"), "sec", () => toggleLane(r.lane)], running: [tr("暫停"), "ghost", () => toggleLane(r.lane)] }[st];
                  const isOpen = open === r.key;
                  return html`
                    <div class=${"v2s-idx" + (isOpen ? " open" : "")} key=${r.key}>
                      <div class="v2s-idx-row" role="button" tabindex="0" aria-expanded=${isOpen}
                           onClick=${() => setOpen(isOpen ? null : r.key)}
                           onKeyDown=${(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setOpen(isOpen ? null : r.key); } }}>
                        <span class="car"><${Ico} name="caretRight" size=${12} /></span>
                        <div class="mid">
                          <span class="line">
                            <span class="n">${r.name}</span>
                            ${r.tech ? html`<span class="tech">${r.tech}</span>` : null}
                            ${r.exp ? html`<span class="exp">${tr("實驗性")}</span>` : null}
                            ${r.usage ? html`<span class="v2s-recipe-use">${r.usage}</span>` : null}
                          </span>
                        </div>
                        <div class="prog">
                          <div class="v2s-bar"><div class=${st === "done" ? "ok" : st === "paused" ? "warn" : st === "running" ? "run" : "muted"} style=${{ width: `${pct.toFixed(2)}%` }}></div></div>
                          <span class="cnt">${fmtN(r.done)} / ${fmtN(r.total)} ${r.unit}</span>
                        </div>
                        <span class=${"state " + map[2]}><${Ico} name=${map[1]} size=${13} />${map[0]}</span>
                        <div class="act">
                          ${act ? html`<button type="button" class=${"v2s-rowbtn " + act[1]} disabled=${busy === r.key}
                                              onClick=${(e) => { e.stopPropagation(); act[2](); }}>${act[0]}</button>` : null}
                        </div>
                      </div>
                      ${isOpen ? html`
                        <div class="v2s-idx-detail">
                          <div class="kv">
                            <div><span class="k">${tr("已完成")}</span><span class="v">${fmtN(r.done)} ${r.unit}</span></div>
                            <div><span class="k">${tr("待處理")}</span><span class="v">${fmtN(left)} ${r.unit}</span></div>
                            ${r.failed ? html`<div><span class="k">${tr("失敗")}</span><span class="v bad">${fmtN(r.failed)} ${r.unit}</span></div>` : null}
                            ${(st === "new" || r.unavailable) && r.est ? html`<div><span class="k">${tr("預估")}</span><span class="v">${r.est}</span></div>` : null}
                          </div>
                          ${r.failed ? html`<span class="note">${tr("處理失敗，可能是檔案無法解碼。")}</span>` : null}
                          ${(r.links && r.links.length) || (r.rebuild && r.done > 0 && st !== "running") ? html`
                            <div class="links">
                              ${(r.links || []).map(([icon, label, to]) => html`
                                <button type="button" key=${label} class="v2s-chipbtn" onClick=${(e) => { e.stopPropagation(); follow(to); }}>
                                  <${Ico} name=${icon} size=${13} />${label}</button>`)}
                              ${r.rebuild && r.done > 0 && st !== "running" ? html`
                                <button type="button" class="v2s-chipbtn" onClick=${(e) => { e.stopPropagation(); rebuild(r); }}>
                                  <${Ico} name="undo" size=${13} />${tr("從頭重建…")}</button>` : null}
                            </div>` : null}
                        </div>` : null}
                    </div>`;
                })}
              </div>
            </div>`;
        })}
      </section>

      ${control ? html`<${AutoProcess} control=${control} toast=${toast} onChange=${(c) => { setControl(c); loadJobs(); }} />` : null}`;
  }

  // When to process newly added files: 3 modes. Nightly schedule adds start time and pre-scan options.
  function AutoProcess({ control, toast, onChange }) {
    const n = control.nightly;
    const mode = control.mode || (n.enabled ? "nightly" : "manual");
    const save = async (body) => {
      try { onChange(await put("/api/jobs/schedule", body)); toast(tr("已儲存自動處理設定")); }
      catch (e) { toast(e.message); }
    };
    const runNow = async () => {
      try {
        const r = await post("/api/jobs/nightly/run");
        const started = r.queued.filter(q => q.job_id != null).map(q => q.pending ? `${q.label} ${fmtN(q.pending)}` : q.label);
        toast(started.length ? tr("已排入：{list}", { list: started.join(tr("、")) }) : tr("沒有需要補的工作"));
        onChange(await api("/api/jobs/control"));
      } catch (e) { toast(e.message); }
    };
    const opts = [
      ["instant", tr("新檔進來就處理"), tr("掃描到新檔時，建立已開啟的索引。")],
      ["nightly", tr("每晚定時"), tr("白天不打擾；固定時間掃描並補齊。")],
      ["manual", tr("手動"), tr("按「建立」「補齊」或「立即掃描」開始。")],
    ];
    return html`
      <section class="v2s-section" id="v2s-jobs-auto">
        <${SecHead} title=${tr("自動處理")} sub=${tr("新檔案進來之後什麼時候處理")} />
        <div class="v2s-card">
          <div class="v2s-choices" role="radiogroup" aria-label=${tr("自動處理")}>
            ${opts.map(([k, title, body]) => html`
              <${Choice} key=${k} on=${mode === k} title=${title} body=${body} onPick=${() => mode !== k && save({ mode: k })} />`)}
          </div>
          ${mode === "nightly" ? html`
            <div class="v2s-inline">
              <label>${tr("開始時間")}
                <input type="time" value=${n.start} onChange=${(e) => e.target.value && save({ nightly: { start: e.target.value, scan: n.scan, missing: n.missing } })} />
              </label>
              <label class="v2s-check"><input type="checkbox" checked=${n.scan}
                onChange=${() => save({ nightly: { start: n.start, scan: !n.scan, missing: n.missing } })} />${tr("先掃描資料夾找新檔")}</label>
              <span class="grow"></span>
              ${control.next_run ? html`<span class="v2s-muted">${tr("下次 {t}", { t: when(control.next_run) })}</span>` : null}
              <button type="button" class="v2s-btn sm" onClick=${runNow}>${tr("現在跑一次")}</button>
            </div>` : null}
        </div>
      </section>`;
  }

  // ================= Folders =================

  function FoldersPage({ toast, goPage }) {
    const [dirs, setDirs] = useState(null);
    const [path, setPath] = useState("");
    const [stats, setStats] = useState(null);
    const [uploadCfg, setUploadCfg] = useState(null);
    const [picking, setPicking] = useState(false);
    const [adding, setAdding] = useState(false);
    const refresh = useCallback(async () => {
      try { setDirs(await api("/api/dirs")); } catch (e) { setDirs([]); }
      try { setStats(await api("/api/stats")); } catch (e) {}
      try { setUploadCfg(await api("/api/uploads/config")); } catch (e) {}
    }, []);
    useEffect(() => { refresh(); }, [refresh]);
    const scanJob = stats && stats.scan_job;
    const scanning = isActiveJob(scanJob);
    useEffect(() => {
      if (!scanning) return;
      const t = setInterval(refresh, 1500);
      return () => clearInterval(t);
    }, [scanning, refresh]);

    const addDir = async (e) => {
      e && e.preventDefault();
      if (!path.trim() || adding) return;
      setAdding(true);
      try { await post("/api/dirs", { path: path.trim() }); setPath(""); refresh(); toast(tr("已加入資料夾")); }
      catch (err) { toast(err.message); }
      finally { setAdding(false); }
    };
    const browse = async () => {
      if (picking) return;
      setPicking(true);
      try {
        const r = await post("/api/dirs/pick");
        if (!r.path) return;
        await post("/api/dirs", { path: r.path });
        refresh();
        toast(tr("已加入資料夾"));
      } catch (err) { toast(err.message); }
      finally { setPicking(false); }
    };
    const removeDir = async (d) => {
      if (!await window.v2Confirm({ title: tr("移除資料夾"), message: tr("移除資料夾「{path}」？只會清掉索引，不會刪除你的檔案。", { path: d.path }), confirmLabel: tr("移除"), danger: true })) return;
      try { await del(`/api/dirs/${d.id}`); refresh(); toast(tr("已移除資料夾")); }
      catch (err) { toast(err.message); }
    };
    const scanNow = async () => {
      try { await post("/api/index/start"); toast(tr("已開始掃描；進度在「背景處理」")); refresh(); }
      catch (err) { toast(err.message); }
    };
    const saveUploadDir = async (val) => {
      try {
        const next = await put("/api/uploads/config", {
          directory_id: val ? Number(val) : null,
          set_directory: true,
        });
        setUploadCfg(next);
        toast(tr("已更新預設上傳資料夾"));
      } catch (err) { toast(err.message); }
    };
    const defaultUploadId = uploadCfg
      ? (uploadCfg.default_directory_id != null ? uploadCfg.default_directory_id : uploadCfg.builtin_dir_id)
      : null;
    const totalImages = (dirs || []).reduce((sum, d) => sum + (Number(d.image_count) || 0), 0);
    const sp = (scanJob && scanJob.progress) || {};
    const scanPct = scanning && sp.total ? Math.min(100, 100 * (sp.done || 0) / sp.total) : null;
    const scanSub = scanning
      ? tr("掃描中 · {done} / {total}", { done: fmtN(sp.done), total: sp.total ? fmtN(sp.total) : "?" })
      : scanJob ? [tr("上次 {t}", { t: when(scanJob.updated_at) }),
                   tr("新增 {a} 張、移除 {b} 張", { a: fmtN(sp.new_images), b: fmtN(sp.removed) }),
                   tr("依「自動處理」設定也會定時掃描")].join(" · ")
      : tr("依「自動處理」設定也會定時掃描");
    return html`
      <${PageHead} title=${tr("資料夾")} desc=${tr("只讀取這些目錄。移除資料夾只清掉索引，不會刪掉你的檔案。")} />

      <section class="v2s-section" id="v2s-folders-list">
        <${SecHead} title=${tr("已加入的資料夾")}
                    sub=${dirs && dirs.length ? tr("{n} 個資料夾 · 共 {m} 張", { n: dirs.length, m: fmtN(totalImages) }) : null} />
        ${dirs === null ? html`<${SkeletonStack} count=${2} />`
          : !dirs.length ? html`
            <div class="v2s-stack">
              <div class="v2s-empty-hero">
                <span class="v2s-empty-ico"><${Ico} name="folderPlus" size=${20} /></span>
                <strong>${tr("還沒有加入任何資料夾")}</strong>
                <p>${tr("加入存放照片或影片的本機目錄，所有索引都在這台電腦上建立。")}</p>
                <button type="button" class="v2s-btn accent" disabled=${picking} onClick=${browse}>
                  <${Ico} name="folderPlus" />${picking ? tr("開啟視窗中…") : tr("加入資料夾…")}
                </button>
              </div>
            </div>`
          : html`
            <div class="v2s-stack">
              ${dirs.map(d => html`
                <div class="v2s-row v2s-folder" key=${d.id}>
                  <${Ico} name="folder" size=${16} style=${{ color: "var(--color-neutral-400)", flex: "none" }} />
                  <span class="path" title=${d.path}>${d.path}</span>
                  ${defaultUploadId === d.id ? html`<span class="v2s-badge-upload">${tr("預設上傳")}</span>` : null}
                  <span class="cnt">${tr("{n} 張", { n: fmtN(d.image_count) })}</span>
                  <button type="button" class="v2s-ghost danger" onClick=${() => removeDir(d)}>${tr("移除")}</button>
                </div>`)}
            </div>`}
        <div class="v2s-card">
          <form class="v2s-folder-add" onSubmit=${addDir}>
            <button type="button" class="v2s-btn" disabled=${picking} onClick=${browse}>
              <${Ico} name="folderPlus" />${picking ? tr("開啟視窗中…") : tr("加入資料夾…")}
            </button>
            <input type="text" placeholder=${tr("或貼上路徑，如 C:\\Users\\you\\Pictures")} value=${path}
                   onInput=${(e) => setPath(e.target.value)} aria-label=${tr("資料夾路徑")} />
            <button type="submit" class="v2s-btn accent" disabled=${adding || !path.trim()}>${adding ? tr("加入中…") : tr("加入")}</button>
          </form>
        </div>
      </section>

      <section class="v2s-section" id="v2s-folders-upload">
        <${SecHead} title=${tr("預設上傳資料夾")} sub=${tr("網頁手動上傳與拖放的檔案會儲存到這裡")} />
        <div class="v2s-card">
          <div class="v2s-upload-dest">
            <${Ico} name="upload" size=${15} style=${{ color: "var(--color-neutral-400)", flex: "none" }} />
            <select aria-label=${tr("預設上傳資料夾")}
                    value=${uploadCfg && uploadCfg.default_directory_id != null ? String(uploadCfg.default_directory_id) : ""}
                    onChange=${(e) => saveUploadDir(e.target.value)}>
              <option value="">${tr("內建上傳資料夾（data/uploads）")}</option>
              ${(dirs || []).filter(d => !uploadCfg || d.id !== uploadCfg.builtin_dir_id).map(d => html`
                <option key=${d.id} value=${String(d.id)}>${d.path}</option>`)}
            </select>
          </div>
          ${uploadCfg && uploadCfg.builtin_dir_path ? html`
            <p class="v2s-hint" style=${{ margin: "8px 0 0", fontSize: "12px", color: "var(--color-neutral-500)" }}>
              ${tr("內建位置：{path}", { path: uploadCfg.builtin_dir_path })}
            </p>` : null}
        </div>
      </section>

      <section class="v2s-section" id="v2s-folders-scan">
        <${SecHead} title=${tr("掃描新檔")} />
        <div class=${"v2s-strip" + (scanning ? " is-run" : "")}>
          <span class=${"v2s-strip-dot sm " + (scanning ? "run" : "")}></span>
          <div class="v2s-strip-text">
            <span class="t sm">${scanning ? tr("正在掃描資料夾") : tr("掃描新檔")}</span>
            <span class="s">${scanSub}</span>
          </div>
          <div class="v2s-strip-acts">
            ${scanning ? html`<button type="button" class="v2s-btn sm" onClick=${() => goPage("jobs")}>${tr("查看進度")}</button>` : null}
            <button type="button" class="v2s-btn accent" disabled=${scanning} onClick=${scanNow}>${scanning ? tr("掃描中…") : tr("立即掃描")}</button>
          </div>
          ${scanPct != null ? html`
            <div class="v2s-bar v2s-strip-bar"><div class="run" style=${{ width: `${scanPct.toFixed(2)}%` }}></div></div>` : null}
        </div>
      </section>`;
  }

  // ================= Models =================

  function ModelsPage({ toast }) {
    const [models, setModels] = useState([]);
    const [loadedOnce, setLoadedOnce] = useState(false);
    const [visual, setVisual] = useState(null);
    const [face, setFace] = useState(null);
    const [busy, setBusy] = useState(false);
    const [busyKey, setBusyKey] = useState(null);
    const [error, setError] = useState(null);
    const load = useCallback(async () => {
      setError(null);
      const results = await Promise.allSettled([
        api("/api/models").then(setModels),
        api("/api/visual/status").then(setVisual),
        api("/api/face/status").then(setFace),
      ]);
      setLoadedOnce(true);
      const failed = results.find(r => r.status === "rejected");
      if (failed) setError(failed.reason.message);
    }, []);
    useEffect(() => { load(); }, [load]);
    const run = async (fn, key = null) => {
      if (busy) return;
      setBusy(true);
      setBusyKey(key);
      try { await fn(); await load(); } catch (e) { toast(e.message); }
      finally { setBusy(false); setBusyKey(null); }
    };
    const makePrimary = (m) => run(async () => {
      if (!m.enabled) await post(`/api/models/${m.key}/enable`);
      await post(`/api/models/${m.key}/set-primary`);
      toast(tr("主要模型改為 {key}；標籤分類器的重訓已排入背景處理", { key: m.key }));
    }, m.key);
    const toggleFace = () => run(async () => {
      await post("/api/face/enabled", { enabled: !face.enabled });
      toast(face.enabled ? tr("人臉辨識已關閉；既有人物與名稱仍保留。") : tr("人臉辨識已開啟；索引已排入背景處理。"));
    }, "face");
    const lic = (l) => l ? (l.label || "") : "";
    const dinoKey = visual ? visual.active : null;
    const dinoActive = visual && (visual.models || []).find(m => m.key === dinoKey);
    const dinoPct = visual && dinoActive && visual.total > 0 ? Math.min(100, 100 * (dinoActive.indexed || 0) / visual.total) : null;
    const dinoNote = dinoActive && dinoActive.approx_download_mb
      ? tr("約 {mb} MB", { mb: dinoActive.approx_download_mb }) : "";
    return html`
      <${PageHead} title=${tr("模型")} desc=${tr("只在這裡選模型；換了之後要補建的索引會自動排進「背景處理」。")} />
      ${error ? html`<${LoadFailure} error=${error} onRetry=${load} />` : null}

      <section class="v2s-section" id="v2s-models-clip">
        <${SecHead} title=${tr("搜尋模型（CLIP）")} />
        ${!loadedOnce && !models.length ? html`<${SkeletonStack} count=${3} />` : html`
          <div class="v2s-stack">
            ${!models.length ? html`<div class="v2s-row"><span class="v2s-muted">${tr("沒有可用的模型")}</span></div>` : models.map(m => html`
              <div class=${"v2s-row" + (m.primary ? " is-active" : "")} key=${m.key}>
                <div class="v2s-row-text">
                  <span class="v2s-row-title">
                    <span class="mono">${m.key}</span>
                    ${m.loaded ? html`<span class="v2s-pill ok">${tr("在記憶體中")}</span>` : null}
                  </span>
                  <span class="s">${[m.info.note, m.info.approx_download_mb ? tr("約 {mb} MB", { mb: m.info.approx_download_mb }) : null].filter(Boolean).join(" · ")}</span>
                </div>
                ${m.primary ? html`<span class="v2s-badge"><${Ico} name="check" size=${12} />${tr("使用中")}</span>` : html`
                  <button type="button" class="v2s-chipbtn" disabled=${busy} onClick=${() => makePrimary(m)}>
                    ${busyKey === m.key ? tr("切換中…") : tr("選用")}
                  </button>`}
              </div>`)}
          </div>`}
      </section>

      <section class="v2s-section" id="v2s-models-dino">
        <${SecHead} title=${tr("相似影像（DINOv2）")} />
        <div class="v2s-card row">
          ${dinoActive ? html`<span class="mono">${dinoActive.key}</span>` : null}
          <div class="v2s-dino-meta">
            <span class="v2s-card-note">${visual ? dinoNote : tr("載入中…")}</span>
            ${dinoPct != null ? html`<div class="v2s-bar"><div class=${dinoPct >= 100 ? "ok" : "run"} style=${{ width: `${dinoPct.toFixed(2)}%` }}></div></div>` : null}
          </div>
        </div>
      </section>

      ${face ? html`<section class="v2s-section" id="v2s-models-face">
        <${SecHead} title=${tr("人物辨識")} />
        <div class="v2s-card row">
          <div class="v2s-row-text">
            <span>${tr("啟用人臉辨識")}</span>
            <span class="s">${face.license?.attention ? lic(face.license) : tr("偵測照片與影片中的臉孔並自動分群成人物。")}</span>
          </div>
          <${Switch} on=${face.enabled} disabled=${busy} label=${tr("啟用人臉辨識")} onClick=${toggleFace} />
        </div></section>` : null}
      <${ResidencySection} toast=${toast} />
      <${DownloadSource} toast=${toast} />`;
  }

  // Search model residency (/api/model-residency): only primary CLIP and DINOv2 run at search time.
  const RESIDENCY = [["keep", () => tr("一直留著")], ["idle", () => tr("閒置後釋放")], ["lazy", () => tr("用到才載入")]];
  function ResidencySection({ toast }) {
    const [st, setSt] = useState(null);
    const [minutes, setMinutes] = useState({});
    const load = useCallback(() => api("/api/model-residency").then(setSt).catch(() => {}), []);
    useEffect(() => { load(); }, [load]);
    const settling = st && st.slots.some(r => !r.disabled && (r.loading || (r.mode !== "lazy" && !r.loaded)));
    useEffect(() => {
      if (!settling) return;
      const t = setInterval(load, 2000);
      return () => clearInterval(t);
    }, [settling, load]);
    const save = async (slot, body) => {
      try { setSt(await put(`/api/model-residency/${slot}`, body)); toast(tr("已儲存記憶體設定")); }
      catch (e) { toast(e.message); }
    };
    if (!st) return null;
    const hw = st.hardware || {};
    const hwText = [hw.device === "cuda" ? tr("NVIDIA 顯示卡") : tr("只用 CPU"), hw.ram_gb ? tr("記憶體 {gb} GB", { gb: hw.ram_gb }) : null].filter(Boolean).join(" · ");
    return html`
      <section class="v2s-section" id="v2s-models-memory">
        <${SecHead} title=${tr("記憶體")} sub=${tr("這台電腦：{hw}", { hw: hwText })} />
        <div class="v2s-stack">
          ${st.slots.map(r => {
            const name = r.slot === "clip" ? tr("CLIP 主模型") : tr("DINOv2");
            const use = r.slot === "clip" ? tr("文字搜尋、以圖搜圖") : tr("只有找相似、組合搜尋");
            const state = r.disabled ? [tr("已關閉"), "muted"]
              : r.loading ? [tr("載入中…"), "run"]
              : r.loaded ? [tr("在記憶體中"), "ok"]
              : [tr("未載入"), "muted"];
            const m = minutes[r.slot] != null ? minutes[r.slot] : String(r.idle_minutes);
            const commit = () => {
              const n = parseInt(m, 10);
              setMinutes(x => { const y = { ...x }; delete y[r.slot]; return y; });
              if (Number.isFinite(n) && n !== r.idle_minutes) save(r.slot, { idle_minutes: n });
            };
            const showExtra = !r.disabled && (r.mode !== "keep" || r.customized);
            return html`
              <div class="v2s-row col" key=${r.slot}>
                <div class="v2s-row-top">
                  <div class="v2s-row-text">
                    <span class="v2s-row-title">
                      <span>${name}</span>
                      ${r.model_key ? html`<span class="v2s-muted">${r.model_key}</span>` : null}
                      <span class=${"v2s-pill " + state[1]}>${state[0]}</span>
                    </span>
                    <span class="s">${use}${r.approx_mb ? " · " + tr("約 {mb} MB", { mb: r.approx_mb }) : ""}</span>
                  </div>
                  ${r.disabled ? null : html`<${Seg} label=${tr("{name} 的常駐方式", { name })} value=${r.mode}
                                                   onPick=${(k) => save(r.slot, { mode: k })} opts=${RESIDENCY.map(([k, l]) => [k, l()])} />`}
                </div>
                ${showExtra ? html`
                  <div class="v2s-inline">
                    <span class="grow"></span>
                    ${r.mode !== "keep" ? html`
                      <label class="v2s-check">${tr("閒置")}
                        <input type="number" class="v2s-minutes" min="1" max="1440" value=${m} aria-label=${tr("閒置幾分鐘後釋放")}
                               onInput=${(e) => { const v = e.target.value; setMinutes(x => ({ ...x, [r.slot]: v })); }}
                               onBlur=${commit} onKeyDown=${(e) => { if (e.key === "Enter") e.target.blur(); }} />${tr("分鐘")}</label>` : null}
                    ${r.customized ? html`<button type="button" class="v2s-link" onClick=${() => save(r.slot, { reset: true })}>${tr("恢復建議值")}</button>` : null}
                  </div>` : null}
              </div>`;
          })}
        </div>
      </section>`;
  }

  // Download source: official or mirror (explicit choice; never switches automatically).
  function DownloadSource({ toast }) {
    const [st, setSt] = useState(null);
    const [custom, setCustom] = useState(null);     // null = not editing custom URL
    const [probe, setProbe] = useState(null);
    const [busy, setBusy] = useState(false);
    const load = useCallback(() => api("/api/download-settings").then(setSt).catch(() => {}), []);
    useEffect(() => { load(); }, [load]);
    if (!st) return null;
    const known = st.mirrors.find(m => m.url === st.endpoint);
    const value = custom != null || !known ? "custom" : st.endpoint;
    const save = async (url) => {
      setBusy(true); setProbe(null);
      try {
        const r = await post("/api/download-settings", { endpoint: url });
        toast(tr("下載來源改為 {url}（已下載的模型不受影響）", { url: r.endpoint }));
        setCustom(null);
        load();
      } catch (e) { toast(e.message); }
      finally { setBusy(false); }
    };
    const test = async (url) => {
      setBusy(true); setProbe("testing");
      try { setProbe(await post("/api/download-settings/test", { endpoint: url })); }
      catch (e) { setProbe({ ok: false, message: e.message }); }
      finally { setBusy(false); }
    };
    const editing = value === "custom";
    const url = custom != null ? custom : st.endpoint;
    return html`
      <section class="v2s-section" id="v2s-models-download">
        <${SecHead} title=${tr("下載來源")} sub=${tr("已下載的模型不受影響")} />
        <div class="v2s-card">
          <div class="v2s-inline">
            <${Seg} label=${tr("下載來源")} value=${value} disabled=${busy}
                    onPick=${(k) => { setProbe(null); k === "custom" ? setCustom(st.endpoint) : save(k); }}
                    opts=${[...st.mirrors.map(m => [m.url, m.label]), ["custom", tr("自訂…")]]} />
            <span class="grow"></span>
            ${!editing ? html`
              <button type="button" class="v2s-btn sm" disabled=${busy || !url} onClick=${() => test(url)}>
                ${probe === "testing" ? tr("測試中…") : tr("測試連線")}
              </button>` : null}
          </div>
          ${editing ? html`
            <div class="v2s-inline">
              <input type="url" class="grow" value=${url} placeholder="https://…" disabled=${busy}
                     onInput=${(e) => setCustom(e.target.value)} aria-label=${tr("自訂下載來源")} />
              <button type="button" class="v2s-btn sm accent" disabled=${busy || !url} onClick=${() => save(url)}>${tr("套用")}</button>
              <button type="button" class="v2s-btn sm" disabled=${busy || !url} onClick=${() => test(url)}>
                ${probe === "testing" ? tr("測試中…") : tr("測試連線")}
              </button>
            </div>` : null}
          ${probe && probe !== "testing" ? html`
            <span class=${"v2s-note " + (probe.ok ? "ok" : "bad")}>${probe.ok ? "✓ " : "✕ "}${probe.message}</span>` : null}
          <div class="v2s-storage">
            <span>${tr("已下載 {a}", { a: fmtBytes(st.models_bytes) })}</span>
            <span>${tr("磁碟剩餘 {b}", { b: fmtBytes(st.free_bytes) })}</span>
            <code>${st.models_dir}</code>
          </div>
        </div>
      </section>`;
  }

  // ================= General =================

  function GeneralPage({ toast, onRestartWizard, onGo }) {
    const [coll, setColl] = useState(null);
    const [openingWizard, setOpeningWizard] = useState(false);
    const [testMode, setTestMode] = useState(false);
    const [theme, setTheme] = useState(() => (window.v2ReadTheme ? window.v2ReadTheme() : "dark"));
    const [scale, setScale] = useState(() => (typeof readUiScale === "function" ? readUiScale() : 1));
    useEffect(() => {
      const onTheme = (e) => setTheme(e.detail || (window.v2ReadTheme ? window.v2ReadTheme() : "dark"));
      window.addEventListener("lis:theme", onTheme);
      return () => window.removeEventListener("lis:theme", onTheme);
    }, []);
    const pickTheme = (next) => {
      setTheme(next);
      window.v2ApplyTheme && window.v2ApplyTheme(next);
      try { localStorage.setItem("lis.theme", next); } catch (e) {}
      window.dispatchEvent(new CustomEvent("lis:theme", { detail: next }));
    };
    useEffect(() => {
      api("/api/collection-recommendation-settings").then(setColl).catch(() => {});
      api("/api/auth/status").then(r => setTestMode(!!r.test_mode)).catch(() => {});
    }, []);
    const { lang, languages, setLang } = window.i18n;
    const saveThreshold = async (v) => {
      const minItems = Math.max(2, Math.min(1000, parseInt(v, 10) || 20));
      if (coll && minItems === coll.min_items) return;
      try {
        setColl(await patch("/api/collection-recommendation-settings", { min_items: minItems }));
        toast(tr("相簿推薦門檻改為 {n} 筆；達標的相簿會重新檢查。", { n: minItems }));
      } catch (e) { toast(e.message); }
    };
    const logout = async () => {
      try { await post("/api/auth/logout"); window.dispatchEvent(new Event("unauthorized")); }
      catch (e) { toast(e.message); }
    };
    const scales = typeof UI_SCALES !== "undefined" ? UI_SCALES : [1];
    return html`
      <${PageHead} title=${tr("一般")} desc=${tr("外觀、語言、介面縮放與基本偏好設定。")} />
      <div class="mobile-quick-links" role="navigation" aria-label=${tr("快速前往")}>
        <button type="button" class="v2s-btn" onClick=${() => onGo("organize", "tags")}>
          <${Icon} name="tags" />${tr("標籤整理")}
        </button>
        <button type="button" class="v2s-btn" onClick=${() => onGo("organize", "dups")}>
          <${Icon} name="dups" />${tr("重複項目")}
        </button>
        <button type="button" class="v2s-btn mobile-trash-entry" onClick=${() => onGo("organize", "trash")}>
          <${Icon} name="trash" />${tr("回收桶")}
        </button>
        <button type="button" class="v2s-btn" onClick=${() => onGo("label")}>
          <${Icon} name="check" />${tr("逐張標記")}
        </button>
      </div>

      <section class="v2s-section" id="v2s-gen-display">
        <${SecHead} title=${tr("外觀與顯示")} />
        <div class="v2s-stack">
          <div class="v2s-row wrap">
            <div class="v2s-row-text"><span>${tr("外觀主題")}</span><span class="s">${tr("套用至這台裝置")}</span></div>
            <${Seg} label=${tr("外觀主題")} value=${theme} onPick=${pickTheme}
                    opts=${[["dark", tr("深色"), "moon"], ["light", tr("淺色"), "sun"]]} />
          </div>
          <div class="v2s-row wrap">
            <div class="v2s-row-text"><span>${tr("介面語言")}</span><span class="s">${tr("切換後會重新載入頁面。標籤、相簿與檔名維持原文。")}</span></div>
            <select value=${lang} onChange=${(e) => setLang(e.target.value)} aria-label=${tr("介面語言")}>
              ${languages.map(l => html`<option key=${l.code} value=${l.code} lang=${l.code}>${l.name}</option>`)}
            </select>
          </div>
          <div class="v2s-row wrap">
            <div class="v2s-row-text"><span>${tr("介面大小")}</span><span class="s">${tr("套用至這台裝置")}</span></div>
            <${Seg} label=${tr("介面大小")} value=${scale} onPick=${(v) => { setScale(v); writeUiScale(v); }}
                    opts=${scales.map(v => [v, `${Math.round(v * 100)}%`])} />
          </div>
        </div>
      </section>

      <${LanAccessSection} toast=${toast} />

      <section class="v2s-section" id="v2s-gen-rec">
        <${SecHead} title=${tr("相簿與推薦")} />
        <div class="v2s-stack">
          <div class="v2s-row wrap">
            <div class="v2s-row-text">
              <span>${tr("相簿推薦門檻")}</span>
              <span class="s">${tr("達到此數量後開始推薦，每本相簿可另設。照片、影片各算一筆。")}</span>
            </div>
            ${coll ? html`
              <label class="v2s-check"><input type="number" class="v2s-minutes" min="2" max="1000" key=${coll.min_items}
                     defaultValue=${coll.min_items} aria-label=${tr("相簿推薦門檻")}
                     onBlur=${(e) => saveThreshold(e.target.value)} onKeyDown=${(e) => { if (e.key === "Enter") e.target.blur(); }} />${tr("筆")}</label>`
              : html`<span class="v2s-muted">${tr("載入中…")}</span>`}
          </div>
        </div>
      </section>

      <section class="v2s-section" id="v2s-gen-account">
        <${SecHead} title=${tr("設定與帳號")} />
        <div class="v2s-stack">
          <div class="v2s-row wrap">
            <div class="v2s-row-text"><span>${tr("設定精靈")}</span><span class="s">${tr("重跑第一次啟動時的模型與資料夾設定。")}</span></div>
            <button type="button" class="v2s-btn sm" disabled=${openingWizard} onClick=${async () => {
              setOpeningWizard(true);
              try { await onRestartWizard(); } finally { setOpeningWizard(false); }
            }}>${openingWizard ? tr("載入中…") : tr("重跑設定精靈")}</button>
          </div>
          ${!testMode ? html`
            <div class="v2s-row wrap">
              <div class="v2s-row-text"><span>${tr("帳號")}</span><span class="s">${tr("登出目前工作階段，下次開啟需重新輸入密碼。")}</span></div>
              <button type="button" class="v2s-btn sm" onClick=${logout}>${tr("登出")}</button>
            </div>` : null}
        </div>
      </section>
      <${DesktopPrivacySection} toast=${toast} testMode=${testMode} />`;
  }

  // ---------- Phone & LAN access (/api/lan/*) ----------
  const isStandaloneApp = () => {
    try {
      return window.matchMedia("(display-mode: standalone)").matches || window.navigator.standalone === true;
    } catch (e) { return false; }
  };
  const isIpHost = (host) => /^\d{1,3}(?:\.\d{1,3}){3}$/.test(host || "");

  function LanAccessSection({ toast }) {
    const [st, setSt] = useState(null);
    const [busy, setBusy] = useState(false);
    const [refreshing, setRefreshing] = useState(false);
    const [pickedId, setPickedId] = useState(null);
    const [helpOpen, setHelpOpen] = useState(false);
    const [canInstall, setCanInstall] = useState(() => Boolean(window.__lisInstallPrompt));
    const [standalone, setStandalone] = useState(isStandaloneApp);
    const alive = useRef(true);
    useEffect(() => () => { alive.current = false; }, []);

    const load = useCallback(async () => {
      try {
        const data = await api("/api/lan/status");
        if (alive.current) setSt(data);
      } catch (e) {}
    }, []);
    useEffect(() => { load(); }, [load]);
    useEffect(() => {
      const onPwa = () => {
        setCanInstall(Boolean(window.__lisInstallPrompt));
        setStandalone(isStandaloneApp());
      };
      window.addEventListener("lis:pwa-install", onPwa);
      return () => window.removeEventListener("lis:pwa-install", onPwa);
    }, []);

    const toggle = async () => {
      if (!st || busy || st.test_mode) return;
      const nextEnabled = !st.enabled;
      if (!nextEnabled && st.via_lan && !st.startup_forced) {
        const ok = await window.v2Confirm({
          title: tr("關閉區域網路連線"),
          message: tr("你目前是透過區域網路連線。關閉後這台裝置會立刻斷線，需要回到電腦才能重新開啟。確定要關閉嗎？"),
          confirmLabel: tr("確定關閉"),
          danger: true,
        });
        if (!ok) return;
      }
      setBusy(true);
      try {
        const next = await put("/api/lan/settings", { enabled: nextEnabled });
        if (!alive.current) return;
        setSt(next);
        if (nextEnabled) {
          toast(next.active
            ? tr("已開啟區域網路連線；下次啟動也會自動開啟")
            : tr("已儲存預設開啟，但目前找不到可用的區域網路"));
        } else if (next.startup_forced) {
          toast(tr("已取消下次啟動時自動開啟；本次由區網啟動器開啟，重開程式後生效"));
        } else {
          toast(tr("已關閉區域網路連線，目前僅限這台電腦存取"));
        }
      } catch (e) { toast(e.message); }
      finally { if (alive.current) setBusy(false); }
    };

    const refresh = async () => {
      if (refreshing) return;
      setRefreshing(true);
      try {
        const next = await post("/api/lan/refresh");
        if (alive.current) {
          setSt(next);
          toast(next.urls && next.urls.length ? tr("已更新區域網路連線資訊") : tr("目前沒有偵測到可用的區域網路"));
        }
      } catch (e) { toast(e.message); }
      finally { if (alive.current) setRefreshing(false); }
    };

    const copyUrl = async (url) => {
      try {
        await navigator.clipboard.writeText(url);
        toast(tr("已複製連線網址"));
      } catch (e) {
        toast(tr("這個連線方式不允許自動複製，請手動複製網址"));
      }
    };

    const triggerInstall = async () => {
      const promptEvt = window.__lisInstallPrompt;
      if (!promptEvt) return;
      try {
        await promptEvt.prompt();
        await promptEvt.userChoice;
      } catch (e) {}
      window.__lisInstallPrompt = null;
      setCanInstall(false);
    };

    const urls = (st && st.urls) || [];
    const selected = urls.find(u => u.id === pickedId) || urls[0] || null;
    const stableUrl = st && (st.mdns_url || st.hostname_url);
    const onRawIp = typeof window !== "undefined" && isIpHost(window.location.hostname);
    const isIos = typeof navigator !== "undefined" && /iPad|iPhone|iPod/.test(navigator.userAgent);

    const pill = !st ? null
      : st.test_mode ? [tr("測試模式停用"), "muted"]
      : st.active && st.startup_forced && !st.enabled ? [tr("本次區網模式"), "warn"]
      : st.active ? [tr("已開啟"), "ok"]
      : st.enabled ? [tr("等待網路"), "warn"]
      : [tr("僅限本機"), "muted"];

    const urlTitle = (u) => u.kind === "mdns" ? tr("固定網址（推薦）")
      : u.kind === "hostname" ? tr("電腦名稱網址")
      : tr("備用 IP · {name}", { name: u.label });
    const urlDesc = (u) => u.kind === "mdns" ? tr("電腦換 IP 也能連，適合加入手機主畫面")
      : u.kind === "hostname" ? tr("使用電腦本機名稱，不隨 IP 變動")
      : tr("若手機無法開啟 .local 網址時改用這個");

    return html`
      <section class="v2s-section" id="v2s-gen-lan">
        <${SecHead} title=${tr("手機與區域網路連線")}>
          ${pill ? html`<span class=${"v2s-pill " + pill[1]}>${pill[0]}</span>` : null}
        <//>
        <div class="v2s-stack">
          <div class="v2s-row wrap">
            <div class="v2s-row-text">
              <span>${tr("允許同區域網路裝置連線")}</span>
              <span class="s">${st && st.test_mode
                ? tr("測試模式沒有密碼保護，為確保安全已停用區域網路連線。")
                : tr("讓同一 Wi-Fi 的手機或平板存取媒體庫（仍需密碼登入）。開啟後立即生效，下次啟動也會自動開啟。")}</span>
            </div>
            ${st ? html`<${Switch} on=${st.enabled} disabled=${busy || st.test_mode}
                                   label=${tr("允許同區域網路裝置連線")} onClick=${toggle} />`
                 : html`<span class="v2s-muted">${tr("載入中…")}</span>`}
          </div>

          ${st && st.startup_forced && !st.enabled ? html`
            <div class="v2s-row-warn">
              <${Ico} name="info" size=${14} />
              <span>${tr("本次是透過區網啟動器開啟，目前區域網路仍保持可連線；關閉開關代表下次正常啟動時回到僅限本機。")}</span>
            </div>` : null}

          ${st && st.error && !st.active ? html`
            <div class="v2s-row-warn">
              <${Ico} name="info" size=${14} />
              <span>${tr("無法開啟區域網路監聽：{err}", { err: st.error })}</span>
            </div>` : null}

          ${st && st.active && !st.via_lan ? html`
            <div class="v2s-lan-panel">
              ${selected ? html`
                <div class="v2s-lan-grid">
                  <div class="v2s-lan-qr-col">
                    <div class="v2s-lan-qr-box">
                      ${selected.qr_svg ? html`
                        <img class="v2s-lan-qr-img"
                             src=${"data:image/svg+xml;charset=utf-8," + encodeURIComponent(selected.qr_svg)}
                             alt=${tr("手機連線 QR code")} />` : null}
                    </div>
                    <span class="v2s-lan-qr-cap">${selected.url.replace(/^https?:\/\//, "")}</span>
                  </div>
                  <div class="v2s-lan-info">
                    <div class="v2s-lan-urls" role="radiogroup" aria-label=${tr("選擇連線網址")}>
                      ${urls.map(u => {
                        const on = selected && u.id === selected.id;
                        return html`
                          <div key=${u.id} class=${"v2s-lan-url" + (on ? " on" : "")}
                               role="radio" aria-checked=${on} tabindex="0"
                               onClick=${() => setPickedId(u.id)}
                               onKeyDown=${(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setPickedId(u.id); } }}>
                            <div class="v2s-lan-url-main">
                              <span class="v2s-lan-url-head">
                                <span class="v2s-lan-dot"></span>
                                <span class="t">${urlTitle(u)}</span>
                              </span>
                              <code class="v2s-lan-addr">${u.url}</code>
                              <span class="d">${urlDesc(u)}</span>
                            </div>
                            <button type="button" class="v2s-btn sm"
                                    onClick=${(e) => { e.stopPropagation(); copyUrl(u.url); }}>
                              <${Ico} name="copy" size=${13} />${tr("複製")}
                            </button>
                          </div>`;
                      })}
                    </div>

                    <div class="v2s-lan-tip">
                      <span class="v2s-lan-tip-ico"><${Ico} name="phone" size=${15} /></span>
                      <div class="v2s-lan-tip-body">
                        <strong>${tr("免重複掃碼：加到手機主畫面一次就好")}</strong>
                        <span>${tr("手機首次掃碼開啟後，在瀏覽器點「加入主畫面」（iOS：分享 → 加入主畫面；Android：選單 → 安裝應用程式）。搭配固定網址，之後直接點手機桌面圖示就能開啟，電腦換 IP 也不用重掃。")}</span>
                      </div>
                    </div>

                    <div class="v2s-lan-foot">
                      <button type="button" class="v2s-btn sm" disabled=${refreshing} onClick=${refresh}>
                        <${Ico} name="refresh" size=${13} />${refreshing ? tr("偵測中…") : tr("重新偵測網路")}
                      </button>
                      <button type="button" class="v2s-link" aria-expanded=${helpOpen}
                              onClick=${() => setHelpOpen(v => !v)}>
                        ${helpOpen ? tr("收起連線說明") : tr("連不上怎麼辦？")}
                      </button>
                    </div>
                  </div>
                </div>
                ${helpOpen ? html`
                  <ul class="v2s-lan-help">
                    <li>${tr("確認手機與這台電腦連在同一個 Wi-Fi 或區域網路，且沒有開啟「AP 隔離／訪客網路」。")}</li>
                    <li>${tr("若 Windows 防火牆跳出詢問，請僅允許「私人網路」，切勿勾選公用網路。")}</li>
                    <li>${tr("若部分舊版 Android 或路由器不支援 .local 固定網址，請點選上方「備用 IP」項目切換 QR code 重掃。")}</li>
                  </ul>` : null}`
              : html`
                <div class="v2s-inline">
                  <span class="v2s-note grow">${tr("目前沒有偵測到可用的 Wi-Fi 或區域網路連線。連上網路後點右側重新偵測即可。")}</span>
                  <button type="button" class="v2s-btn sm" disabled=${refreshing} onClick=${refresh}>
                    <${Ico} name="refresh" size=${13} />${refreshing ? tr("偵測中…") : tr("重新偵測網路")}
                  </button>
                </div>`}
            </div>` : null}

          ${st && st.active && st.via_lan ? html`
            <div class="v2s-lan-panel">
              <div class="v2s-lan-mobile">
                <div class="v2s-lan-tip">
                  <span class="v2s-lan-tip-ico"><${Ico} name="wifi" size=${15} /></span>
                  <div class="v2s-lan-tip-body">
                    <strong>${standalone ? tr("已加入手機主畫面") : tr("加到主畫面，下次直接點圖示開啟")}</strong>
                    <span>${standalone
                      ? tr("之後只要連上同一個 Wi-Fi，點手機桌面上的 OwnLens 圖示就能直接連進來。")
                      : isIos
                        ? tr("點 Safari 底部的「分享」按鈕，選擇「加入主畫面」。之後直接點桌面圖示即可開啟，不用再打網址或掃碼。")
                        : tr("把這個頁面加到手機主畫面，之後直接點桌面圖示即可開啟，不用再打網址或掃碼。")}</span>
                  </div>
                </div>
                ${!standalone && canInstall ? html`
                  <div class="v2s-inline">
                    <button type="button" class="v2s-btn accent" onClick=${triggerInstall}>
                      <${Ico} name="phone" size=${14} />${tr("加入手機主畫面")}
                    </button>
                  </div>` : null}
                ${onRawIp && stableUrl ? html`
                  <div class="v2s-lan-switch-stable">
                    <div class="v2s-row-text grow">
                      <span>${tr("建議改用固定網址開啟")}</span>
                      <span class="s">${tr("目前是用 IP 連線；改用 {url} 加入主畫面，以後電腦換 IP 也不會失效。", { url: stableUrl })}</span>
                    </div>
                    <a class="v2s-btn sm accent" href=${stableUrl}>${tr("改用固定網址")}</a>
                  </div>` : null}
              </div>
            </div>` : null}
        </div>
      </section>`;
  }

  // ---------- Desktop window: tray, lock on minimize, hotkey (only in pywebview window) ----------
  // Settings are stored in the desktop shell (HostApi in app/desktop_window.py), not on the server.
  const hostApi = () => window.pywebview && window.pywebview.api;
  const pushTrayLabels = () => {
    const api = hostApi();
    if (api && api.set_labels) api.set_labels({ show: tr("顯示視窗"), lock: tr("立即鎖定"), quit: tr("結束") }).catch(() => {});
  };
  window.addEventListener("pywebviewready", pushTrayLabels);
  if (hostApi()) pushTrayLabels();

  function DesktopPrivacySection({ toast, testMode }) {
    const [ready, setReady] = useState(() => !!(hostApi() && hostApi().get_settings));
    const [st, setSt] = useState(null);
    const [recording, setRecording] = useState(false);
    useEffect(() => {
      if (ready) return;
      const on = () => setReady(true);
      window.addEventListener("pywebviewready", on);
      return () => window.removeEventListener("pywebviewready", on);
    }, [ready]);
    useEffect(() => { if (ready) hostApi().get_settings().then(setSt).catch(() => {}); }, [ready]);
    const save = async (changes) => {
      try {
        const next = await hostApi().set_settings(changes);
        setSt(next);
        if (next.error === "invalid_hotkey") toast(tr("要搭配 Ctrl、Alt 或 Win 鍵"));
        else if (!next.hotkey_ok) toast(tr("{k} 已被其他程式使用，請換一組", { k: next.hotkey_label }));
        else toast(tr("已儲存隱私設定"));
      } catch (e) { toast(e.message || String(e)); }
    };
    // Recording hotkey: disable the old binding while capturing so pressing it doesn't trigger lock.
    useEffect(() => {
      if (!recording) return;
      let saved = false;
      const api = hostApi();
      api.pause_hotkey(true);
      const onKey = (e) => {
        e.preventDefault(); e.stopPropagation();
        if (e.key === "Escape") { setRecording(false); return; }
        if (["Control", "Alt", "Shift", "Meta"].includes(e.key)) return;
        const mods = [e.ctrlKey && "ctrl", e.altKey && "alt", e.shiftKey && "shift", e.metaKey && "win"].filter(Boolean);
        saved = true;
        setRecording(false);
        save({ hotkey: { mods, key: e.code } });
      };
      window.addEventListener("keydown", onKey, true);
      return () => {
        window.removeEventListener("keydown", onKey, true);
        if (!saved) api.pause_hotkey(false);
      };
    }, [recording]);
    if (!ready || !st) return null;
    const lockLabel = (m) => m < 0 ? tr("不鎖定") : m === 0 ? tr("立即") : tr("{n} 分鐘", { n: m });
    return html`
      <section class="v2s-section" id="v2s-gen-privacy">
        <${SecHead} title=${tr("隱私")} />
        <div class="v2s-stack">
          <div class="v2s-row wrap">
            <div class="v2s-row-text"><span>${tr("縮小到系統匣")}</span><span class="s">${tr("縮小時不留在工作列，從右下角的圖示叫回來。")}</span></div>
            <${Switch} on=${st.minimize_to_tray} label=${tr("縮小到系統匣")} onClick=${() => save({ minimize_to_tray: !st.minimize_to_tray })} />
          </div>
          <div class="v2s-row wrap">
            <div class="v2s-row-text"><span>${tr("縮小後自動鎖定")}</span><span class="s">${testMode ? tr("測試模式沒有密碼，鎖定只會重新載入。") : tr("超過這段時間，叫回視窗要重新輸入密碼。")}</span></div>
            <select value=${st.lock_after_min} aria-label=${tr("縮小後自動鎖定")}
                    onChange=${(e) => save({ lock_after_min: parseInt(e.target.value, 10) })}>
              ${st.lock_choices.map(m => html`<option key=${m} value=${m}>${lockLabel(m)}</option>`)}
            </select>
          </div>
          <div class="v2s-row wrap">
            <div class="v2s-row-text">
              <span>${tr("快速鎖定快捷鍵")}</span>
              <span class="s">${recording ? tr("請按下組合鍵，或按 Esc 取消。") : tr("在任何程式裡按下，馬上鎖定並收起視窗。")}</span>
            </div>
            <span class="v2s-check">
              <button type="button" class=${"v2s-btn sm" + (recording ? " recording" : "")} aria-pressed=${recording} onClick=${() => setRecording(!recording)}>
                ${recording ? tr("請按下組合鍵…") : st.hotkey_label || tr("未設定")}
              </button>
              ${st.hotkey && !recording ? html`<button type="button" class="v2s-ghost" onClick=${() => save({ hotkey: null })}>${tr("清除")}</button>` : null}
            </span>
          </div>
          ${st.hotkey && !st.hotkey_ok ? html`
            <div class="v2s-row-warn">
              <${Ico} name="info" size=${14} />
              <span>${tr("{k} 已被其他程式使用，請換一組", { k: st.hotkey_label })}</span>
            </div>` : null}
          <div class="v2s-row wrap">
            <div class="v2s-row-text"><span>${tr("立即鎖定")}</span></div>
            <button type="button" class="v2s-btn sm" onClick=${() => hostApi().lock_now()}>${tr("立即鎖定")}</button>
          </div>
        </div>
      </section>`;
  }

  // ================= Advanced =================

  const SEARCH_SCORES_KEY = "lis.showSearchScores";
  function SearchScoresSection({ toast }) {
    const [enabled, setEnabled] = useState(() => {
      try { return localStorage.getItem(SEARCH_SCORES_KEY) === "true"; } catch (e) { return false; }
    });
    const toggle = () => setEnabled(value => {
      const next = !value;
      try { localStorage.setItem(SEARCH_SCORES_KEY, String(next)); } catch (e) {}
      window.dispatchEvent(new CustomEvent("lis:search-scores", { detail: next }));
      toast && toast(next ? tr("已開啟顯示搜尋分數") : tr("已關閉顯示搜尋分數"));
      return next;
    });
    return html`
      <section class="v2s-section" id="v2s-adv-scores">
        <${SecHead} title=${tr("搜尋結果分數")} />
        <div class="v2s-card">
          <div class="v2s-inline">
            <div class="v2s-row-text grow">
              <span>${tr("顯示搜尋分數")}</span>
              <span class="s">${tr("開啟後，在搜尋結果與相似結果中顯示分數。預設關閉。")}</span>
            </div>
            <${Switch} on=${enabled} onClick=${toggle} label=${tr("顯示搜尋分數")} />
          </div>
        </div>
      </section>`;
  }

  // Video sampling density: 3 cards; meta estimates frames per 1m and 1h from backend sampling_profiles.
  function DensitySection({ toast }) {
    const [st, setSt] = useState(null);
    const load = useCallback(() => api("/api/videos").then(setSt).catch(() => {}), []);
    useEffect(() => { load(); }, [load]);
    if (!st || !st.enabled) return null;
    const framesAt = (preset, sec) => {
      const prof = (st.sampling_profiles || {})[preset] || [];
      const hit = prof.find(p => p.duration >= sec) || prof[prof.length - 1];
      return hit ? hit.frames : null;
    };
    const DESC = {
      "低": [tr("省時"), tr("只抽關鍵畫面，索引最快、佔用最小")],
      "中": [tr("標準"), tr("短片密、長片逐漸稀疏，多數情況夠用")],
      "高": [tr("精細"), tr("取樣最密，適合短暫出現的畫面")],
    };
    const pick = async (p) => {
      try { await post("/api/videos/preset", { preset: p }); toast(tr("影片取樣密度改為「{p}」；只影響之後索引的影片", { p: (DESC[p] || [p])[0] })); load(); }
      catch (e) { toast(e.message); }
    };
    return html`
      <section class="v2s-section" id="v2s-adv-density">
        <${SecHead} title=${tr("影片取樣密度")} sub=${tr("只影響之後索引的影片")} />
        <div class="v2s-choices" role="radiogroup" aria-label=${tr("影片取樣密度")}>
          ${(st.presets || []).map(p => {
            const m1 = framesAt(p, 60), h1 = framesAt(p, 3600);
            return html`<${Choice} key=${p} on=${st.default_preset === p} title=${(DESC[p] || [p])[0]} body=${(DESC[p] || [, ""])[1]}
                                   meta=${m1 != null ? tr("1 分鐘約 {a} 幀 · 1 小時約 {b} 幀", { a: m1, b: h1 }) : ""}
                                   onPick=${() => st.default_preset !== p && pick(p)} />`;
          })}
        </div>
      </section>`;
  }

  // System diagnostics: one-line summary + re-check/copy report; details expand lazily, raw text nested one level deeper.
  function DoctorSection({ toast }) {
    const [report, setReport] = useState(null);
    const [busy, setBusy] = useState(false);
    const [failed, setFailed] = useState(null);
    const [open, setOpen] = useState(false);
    const [rawOpen, setRawOpen] = useState(false);
    const [checkedAt, setCheckedAt] = useState(null);
    const run = useCallback(async (opts) => {
      const params = new URLSearchParams();
      if (opts && opts.network) params.set("network", "1");
      if (opts && opts.verifyWeights) params.set("verify_weights", "1");
      setBusy(true); setFailed(null);
      try { setReport(await api(`/api/doctor${params.toString() ? `?${params}` : ""}`)); setCheckedAt(new Date()); }
      catch (e) { setFailed(e.message); }
      finally { setBusy(false); }
    }, []);
    useEffect(() => { run(); }, [run]);
    const copy = async () => {
      if (!report) return;
      try { await navigator.clipboard.writeText(report.report); toast(tr("診斷報告已複製，回報問題時可直接貼上。")); }
      catch (e) { setOpen(true); setRawOpen(true); toast(tr("這個連線方式不允許自動複製，請手動選取下方文字。")); }
    };
    const checks = report ? report.checks : [];
    const bad = checks.filter(c => c.status !== "ok");
    const tone = failed ? "bad" : !report ? "muted" : bad.some(c => c.status === "error" || c.status === "fail") ? "bad" : bad.length ? "warn" : "ok";
    const title = failed ? tr("診斷失敗") : !report ? tr("檢查中…")
      : bad.length ? tr("{n} 項需要注意", { n: bad.length }) : tr("{n} 項檢查全部正常", { n: checks.length });
    const sub = failed || [tr("Python、顯示卡、ffmpeg、磁碟空間、模型權重"),
                           checkedAt ? (Date.now() - checkedAt < 60000 ? tr("剛剛檢查") : tr("{t} 檢查", { t: when(checkedAt.toISOString()) })) : null].filter(Boolean).join(" · ");
    return html`
      <section class="v2s-section" id="v2s-adv-doctor">
        <${SecHead} title=${tr("系統診斷")} />
        <div class="v2s-card">
          <div class="v2s-inline">
            <span class=${"v2s-strip-dot sm " + tone}></span>
            <div class="v2s-row-text grow"><span>${title}</span><span class="s">${sub}</span></div>
            <button type="button" class="v2s-btn sm" disabled=${busy} onClick=${() => run()}>${busy ? tr("檢查中…") : tr("重新檢查")}</button>
            <button type="button" class="v2s-btn sm" disabled=${busy || !report} onClick=${copy}>${tr("複製診斷報告")}</button>
            ${report ? html`<button type="button" class="v2s-link" aria-expanded=${open} onClick=${() => setOpen(v => !v)}>${open ? tr("收起細節") : tr("看細節")}</button>` : null}
          </div>
          ${open && report ? html`
            <ul class="v2s-doctor">
              ${checks.map(c => html`
                <li key=${c.key} class=${c.status}>
                  <span class="d"></span>
                  <span class="doc-main">
                    <span class="doc-top"><span class="l">${c.label}</span> <span class="v">${c.value}</span></span>
                    ${c.detail ? html`<span class="x">${c.detail}</span>` : null}
                    ${c.status !== "ok" && c.hint ? html`<span class="h">${c.hint}</span>` : null}
                  </span>
                </li>`)}
            </ul>
            <div class="v2s-inline">
              <button type="button" class="v2s-btn sm" disabled=${busy} onClick=${() => run({ network: true })}>${tr("連同網路一起測")}</button>
              <button type="button" class="v2s-btn sm" disabled=${busy} onClick=${() => run({ verifyWeights: true })}>${tr("驗證模型檔完整性")}</button>
              <span class="grow"></span>
              <button type="button" class="v2s-link" aria-expanded=${rawOpen} onClick=${() => setRawOpen(v => !v)}>
                ${rawOpen ? tr("隱藏原始文字") : tr("顯示原始文字")}
              </button>
            </div>
            <span class="v2s-note">${report.system.platform} · ${report.system.machine} · ${tr("{n} 核心", { n: report.system.cpu_count })} · <code>${report.system.data_dir}</code></span>
            ${rawOpen ? html`<textarea class="v2s-raw" rows="10" readOnly=${true} value=${report.report}></textarea>` : null}` : null}
        </div>
      </section>`;
  }

  // Nudity rules: one-row summary; "Edit rules" expands NudenetPanel inline.
  function NudeRulesSection({ toast }) {
    const [open, setOpen] = useState(false);
    const [st, setSt] = useState(null);
    useEffect(() => { api("/api/nudenet/status").then(setSt).catch(() => {}); }, [open]);
    const minScore = st && st.rules ? st.rules.min_score : null;
    return html`
      <section class="v2s-section" id="v2s-nude-rules">
        <${SecHead} title=${tr("裸露判定規則")} />
        <div class="v2s-card">
          <div class="v2s-inline">
            <div class="v2s-row-text grow">
              <span>${tr("每種偵測框對到哪一級")}</span>
              <span class="s">${tr("改了只重算等級，不重跑模型")}${minScore != null ? " · " + tr("最低信心 {n}", { n: minScore }) : ""}</span>
            </div>
            <button type="button" class="v2s-btn sm" aria-expanded=${open} onClick=${() => setOpen(v => !v)}>${open ? tr("收起") : tr("編輯規則")}</button>
          </div>
          ${open ? html`<div class="v2s-legacy"><${NudenetPanel} toast=${toast} rulesOnly=${true} /></div>` : null}
        </div>
      </section>`;
  }

  function AdvancedPage({ toast }) {
    return html`
      <${PageHead} title=${tr("進階")} desc=${tr("索引與診斷設定")} />
      <${SearchScoresSection} toast=${toast} />
      <${DensitySection} toast=${toast} />
      <${NudeRulesSection} toast=${toast} />
      <${DoctorSection} toast=${toast} />`;
  }

  // ================= Cross-tab quick search index =================

  const SEARCH_INDEX = [
    { page: "jobs", id: "v2s-jobs-active", title: () => tr("進行中與最近工作"), desc: () => tr("暫停、繼續、取消與重試背景佇列"), kw: "jobs queue pause resume cancel retry" },
    { page: "jobs", id: "v2s-jobs-index", title: () => tr("索引清單"), desc: () => tr("語意、DINO、人臉、姿態、OCR、裸露判定、SAM2 視覺軸、影片"), kw: "index clip dino face pose ocr nudenet sam2 scene clothing exposure video chapters moments" },
    { page: "jobs", id: "v2s-jobs-auto", title: () => tr("自動處理"), desc: () => tr("新檔進來立即處理、每晚定時排程或手動"), kw: "schedule nightly auto instant manual" },
    { page: "folders", id: "v2s-folders-list", title: () => tr("已加入的資料夾"), desc: () => tr("新增或移除照片與影片目錄"), kw: "folder directory path add remove" },
    { page: "folders", id: "v2s-folders-upload", title: () => tr("預設上傳資料夾"), desc: () => tr("選擇網頁手動上傳與拖放檔案的儲存目錄"), kw: "upload folder default destination data/uploads" },
    { page: "folders", id: "v2s-folders-scan", title: () => tr("掃描新檔"), desc: () => tr("立即掃描所有資料夾的新增與移除"), kw: "scan rescan" },
    { page: "models", id: "v2s-models-clip", title: () => tr("搜尋模型（CLIP）"), desc: () => tr("切換主要文字與以圖搜圖模型"), kw: "clip model siglip primary" },
    { page: "models", id: "v2s-models-dino", title: () => tr("相似影像（DINOv2）"), desc: () => tr("構圖與質感相似搜尋模型"), kw: "dinov2 visual similar" },
    { page: "models", id: "v2s-models-face", title: () => tr("人物辨識"), desc: () => tr("啟用或關閉人臉偵測與分群"), kw: "face insightface people recognition" },
    { page: "models", id: "v2s-models-memory", title: () => tr("記憶體"), desc: () => tr("模型常駐、閒置自動釋放時間、硬體資訊"), kw: "memory ram vram cuda gpu residency idle lazy keep" },
    { page: "models", id: "v2s-models-download", title: () => tr("下載來源"), desc: () => tr("Hugging Face 官方、鏡像站與自訂網址、連線測試"), kw: "download mirror huggingface hf endpoint proxy test" },
    { page: "general", id: "v2s-gen-display", title: () => tr("外觀與顯示"), desc: () => tr("深色／淺色主題、介面語言、介面大小縮放"), kw: "theme dark light language i18n scale zoom font" },
    { page: "general", id: "v2s-gen-lan", title: () => tr("手機與區域網路連線"), desc: () => tr("開關區網連線、固定網址 ownlens.local、QR code 與加入手機主畫面"), kw: "lan phone mobile qr qrcode wifi network mdns ownlens.local pwa home screen" },
    { page: "general", id: "v2s-gen-rec", title: () => tr("相簿推薦門檻"), desc: () => tr("相簿達到幾筆後開始推薦類似項目"), kw: "album collection recommendation threshold" },
    { page: "general", id: "v2s-gen-account", title: () => tr("設定精靈與帳號"), desc: () => tr("重跑初始設定精靈、登出帳號"), kw: "wizard onboarding setup logout password account" },
    { page: "general", id: "v2s-gen-privacy", title: () => tr("隱私與快速鎖定"), desc: () => tr("系統匣、縮小後自動鎖定、全域快捷鍵"), kw: "privacy tray lock hotkey shortcut minimize" },
    { page: "advanced", id: "v2s-adv-scores", title: () => tr("搜尋結果分數"), desc: () => tr("在搜尋與相似結果顯示相似度分數"), kw: "score similarity debug" },
    { page: "advanced", id: "v2s-adv-density", title: () => tr("影片取樣密度"), desc: () => tr("省時、標準、精細取樣設定"), kw: "video sampling fps preset density" },
    { page: "advanced", id: "v2s-nude-rules", title: () => tr("裸露判定規則"), desc: () => tr("各部位偵測框等級對應與最低信心值"), kw: "nudenet rules grade exposure confidence" },
    { page: "advanced", id: "v2s-adv-doctor", title: () => tr("系統診斷"), desc: () => tr("檢查 Python、顯示卡、ffmpeg、磁碟與模型權重"), kw: "doctor diagnostics gpu cuda ffmpeg disk weights report" },
  ];

  // ================= Shell: left sub-navigation =================

  const NAV = [
    ["jobs", () => tr("背景處理"), "jobs"], ["folders", () => tr("資料夾"), "folders"], ["models", () => tr("模型"), "cpu"],
    ["general", () => tr("一般"), "gear"], ["advanced", () => tr("進階"), "wrench"],
  ];
  const NAV_LABELS = Object.fromEntries(NAV.map(([k, l]) => [k, l]));
  const ALIAS = { dev: "advanced" };

  window.SettingsV2 = function SettingsV2({ toast, tab, onTab, onGo, onRestartWizard }) {
    const page = ALIAS[tab] || (NAV.some(n => n[0] === tab) ? tab : "jobs");
    const [activeJobs, setActiveJobs] = useState(0);
    const [activeRunning, setActiveRunning] = useState(false);
    const [query, setQuery] = useState("");
    const [hiIdx, setHiIdx] = useState(0);
    const [focusId, setFocusId] = useState(null);
    const mainRef = useRef(null);
    useEffect(() => {
      let alive = true, timer = null;
      const tick = async () => {
        try {
          const rows = await api("/api/jobs?limit=30");
          if (alive) {
            const act = rows.filter(isActiveJob);
            setActiveJobs(act.length);
            setActiveRunning(act.some(j => j.state === "running" && !j.paused));
          }
        } catch (e) {}
        if (alive) timer = setTimeout(tick, document.hidden ? 15000 : 4000);
      };
      tick();
      return () => { alive = false; clearTimeout(timer); };
    }, []);
    useEffect(() => {
      if (focusId) return;
      if (mainRef.current) mainRef.current.scrollTop = 0;
    }, [page, focusId]);

    // Jump from quick search to a target section: wait for DOM mount, scroll into view, and flash the outline.
    useEffect(() => {
      if (!focusId) return;
      let cancelled = false;
      let tries = 0;
      let flashTimer = null;
      const attempt = () => {
        if (cancelled) return;
        const el = document.getElementById(focusId);
        if (el) {
          el.scrollIntoView({ block: "start", behavior: "smooth" });
          el.classList.remove("v2s-flash");
          void el.offsetWidth;
          el.classList.add("v2s-flash");
          flashTimer = setTimeout(() => { el.classList.remove("v2s-flash"); setFocusId(null); }, 1450);
        } else if (tries++ < 15) {
          flashTimer = setTimeout(attempt, 80);
        } else {
          setFocusId(null);
        }
      };
      const start = setTimeout(attempt, 30);
      return () => { cancelled = true; clearTimeout(start); if (flashTimer) clearTimeout(flashTimer); };
    }, [focusId, page]);

    const goPage = (k) => onTab(k);
    const q = query.trim().toLowerCase();
    const matches = q ? SEARCH_INDEX.filter(item => {
      const hay = `${item.title()} ${item.desc()} ${item.kw} ${NAV_LABELS[item.page]()}`.toLowerCase();
      return q.split(/\s+/).every(tok => hay.includes(tok));
    }).slice(0, 6) : [];
    const jumpTo = (item) => {
      setQuery("");
      setHiIdx(0);
      setFocusId(item.id);
      if (page !== item.page) onTab(item.page);
    };
    const onFindKey = (e) => {
      if (!matches.length) {
        if (e.key === "Escape") setQuery("");
        return;
      }
      if (e.key === "ArrowDown") { e.preventDefault(); setHiIdx(i => (i + 1) % matches.length); }
      else if (e.key === "ArrowUp") { e.preventDefault(); setHiIdx(i => (i - 1 + matches.length) % matches.length); }
      else if (e.key === "Enter") { e.preventDefault(); jumpTo(matches[Math.min(hiIdx, matches.length - 1)]); }
      else if (e.key === "Escape") { e.preventDefault(); setQuery(""); }
    };

    return html`
      <main class="main pane v2s-shell">
        <nav class="v2s-nav" aria-label=${tr("設定")}>
          <div class="v2s-nav-head">
            <span class="v2s-nav-title">${tr("設定")}</span>
          </div>
          <div class="v2s-find-wrap">
            <div class="v2s-find">
              <${Ico} name="search" size=${13} />
              <input type="text" value=${query} placeholder=${tr("尋找設定…")} aria-label=${tr("尋找設定")}
                     onInput=${(e) => { setQuery(e.target.value); setHiIdx(0); }} onKeyDown=${onFindKey} />
              ${query ? html`<button type="button" class="v2s-find-x" aria-label=${tr("清除")} onClick=${() => setQuery("")}>
                <${Ico} name="x" size=${11} /></button>` : null}
            </div>
            ${q ? html`
              <div class="v2s-find-results" role="listbox" aria-label=${tr("設定搜尋結果")}>
                ${matches.length ? matches.map((item, i) => html`
                  <button key=${item.id} type="button" role="option" aria-selected=${i === hiIdx}
                          class=${"v2s-find-item" + (i === hiIdx ? " active" : "")}
                          onMouseEnter=${() => setHiIdx(i)} onClick=${() => jumpTo(item)}>
                    <span class="ft"><span>${item.title()}</span><span class="fp">${NAV_LABELS[item.page]()}</span></span>
                    <span class="fd">${item.desc()}</span>
                  </button>`)
                : html`<div class="v2s-find-empty">${tr("找不到相符的設定")}</div>`}
              </div>` : null}
          </div>
          <div class="v2s-nav-list">
            ${NAV.map(([k, label, icon]) => html`
              <button key=${k} type="button" class=${"v2s-nav-item" + (page === k ? " on" : "")}
                      aria-current=${page === k ? "page" : undefined} onClick=${() => goPage(k)}>
                <${Ico} name=${icon} size=${16} />
                <span class="l">${label()}</span>
                ${k === "jobs" && activeJobs ? html`
                  <span class=${"v2s-nav-badge " + (activeRunning ? "running" : "paused")}>${activeJobs}</span>` : null}
              </button>`)}
          </div>
        </nav>
        <div class="v2s-main scroll-pane" ref=${mainRef}>
          <div class="v2s-body">
            <div class="v2s-page" key=${page}>
              ${page === "jobs" ? html`<${JobsPage} toast=${toast} onGo=${onGo} goPage=${goPage} />` : null}
              ${page === "folders" ? html`<${FoldersPage} toast=${toast} goPage=${goPage} />` : null}
              ${page === "models" ? html`<${ModelsPage} toast=${toast} />` : null}
              ${page === "general" ? html`<${GeneralPage} toast=${toast} onRestartWizard=${onRestartWizard} onGo=${onGo} />` : null}
              ${page === "advanced" ? html`<${AdvancedPage} toast=${toast} />` : null}
            </div>
          </div>
        </div>
      </main>`;
  };
})();
