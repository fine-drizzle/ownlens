/* 影片播放器(video_UI/design_handoff_video_player,2026-10-02 改版)。
   window.VideoPlayerModal({ video, startTs, onClose, toast, tags, onSimilarFrame, onTrashed, viewSource })
   —— 簽章與舊版相同,app.js / composition.js / v2-explore.js 的呼叫點不用改。
   檢視器頂列、檔案資訊與相簿使用照片檢視器的共用元件。
   播放專屬操作留在時間軸與影片工具側欄:
     - 不讓使用者看到「已索引的抽樣幀」:每個動作都對準目前暫停的那一刻。
       找相似 —— 目前時間剛好落在抽樣幀上(±0.5 秒)就用它,否則當場擷取這一幀(live)。
       組合 —— compositionAddFrame 本來就接受任意一幀(後端當場分析成參考幀)。
       標記 —— 存到最近的抽樣幀(標籤只能掛在有向量的幀上),介面只顯示暫停的時間。
   app.js 的 api / Icon 以外的 VideoThumbnail / useViewRecorder / videoThumbUrl / imageThumbUrl
   都在 render 時才取用(這支檔在 app.js 之前載入,同 composition.js 的作法)。 */
(() => {
  const { useState, useEffect, useCallback, useRef } = React;
  const html = htm.bind(React.createElement);

  const SEEK_STEP = 5;          // ← / → 一次跳幾秒
  const NEAR_INDEXED = 0.5;     // 暫停處離抽樣幀這麼近就直接用抽樣幀找相似(省一次擷取)
  const TOAST_MS = 2200;
  // 靜音是使用者的偏好,跨影片、跨重新整理都記著(只是這台瀏覽器的方便設定)。
  const MUTE_KEY = "lis.player.muted";
  const VOL_KEY = "lis.player.vol";
  const RATE_KEY = "lis.player.rate";
  const RATES = [0.5, 0.75, 1, 1.25, 1.5, 2];
  const readMuted = () => { try { return localStorage.getItem(MUTE_KEY) === "1"; } catch (e) { return false; } };
  const readVol = () => {
    try { const v = parseFloat(localStorage.getItem(VOL_KEY)); return Number.isFinite(v) && v >= 0 && v <= 1 ? v : 1; }
    catch (e) { return 1; }
  };
  const readRate = () => {
    try { const v = parseFloat(localStorage.getItem(RATE_KEY)); return RATES.includes(v) ? v : 1; }
    catch (e) { return 1; }
  };
  // 收藏 = 名叫「收藏」的手動相簿(與詳細檢視同一個);名字是資料,不翻譯。
  const FAVORITES = "收藏";

  // 設計稿的時間一律 mm:ss(補零);超過一小時才帶小時。
  const fmt = (s) => fmtTime(s, { pad: true });
  // 時刻收藏的時間:旁邊 1 秒內還有別張時帶到十分之一秒,否則幾張都印成同一個 mm:ss。
  const fmtBm = (b, list) => (list || []).some(o => o.id !== b.id && Math.abs(o.ts - b.ts) < 1)
    ? `${fmt(Math.floor(b.ts))}.${Math.floor((b.ts % 1) * 10 + 1e-6)}` : fmt(b.ts);
  const ymd = (d) => d ? `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}` : "";

  // ---------- 圖示 ----------
  // 設計稿用 Phosphor;這個 app 不發任何外部請求,所以照 app.js 的作法手寫成 24×24 線條圖示。
  const PATHS = {
    play: "M8 5.2v13.6L19 12z",
    pause: "M7 5h3.6v14H7zM13.4 5H17v14h-3.6z",
    search: "M11 4.5a6.5 6.5 0 100 13 6.5 6.5 0 000-13zM15.8 15.8L20 20",
    stackPlus: "M3.5 9.5L12 5l8.5 4.5L12 14zM3.5 14l8.5 4.5 2.6-1.4M18 14v6M15 17h6",
    caretUp: "M6.5 14.5L12 9l5.5 5.5",
    sidebar: "M3.5 5h17v14h-17zM15 5v14",
    cornersOut: "M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5",
    cornersIn: "M9 4v5H4M20 9h-5V4M15 20v-5h5M4 15h5v5",
    speaker: "M4 9.5h3.5L12 5.5v13l-4.5-4H4zM15.5 9a4 4 0 010 6M18 6.5a7.5 7.5 0 010 11",
    speakerX: "M4 9.5h3.5L12 5.5v13l-4.5-4H4zM15.5 9.5l5 5M20.5 9.5l-5 5",
    heart: "M12 20s-7-4.6-7-9.4A3.9 3.9 0 0112 8a3.9 3.9 0 017 2.6c0 4.8-7 9.4-7 9.4z",
    dots: "M5.5 12h.01M12 12h.01M18.5 12h.01",
    x: "M6.5 6.5l11 11M17.5 6.5l-11 11",
    folderOpen: "M3.5 18.5V5.5h6l2 2.2h7V11M3.5 18.5L6.4 11h14.1l-2.9 7.5z",
    film: "M4 4h16v16H4zM8 4v16M16 4v16M4 8h4M4 12h4M4 16h4M16 8h4M16 12h4M16 16h4",
    trash: "M4.5 6.5h15M9.5 6.5v-2h5v2M6.5 6.5l1 13h9l1-13M10 10.5v5.5M14 10.5v5.5",
    check: "M5 12.5l4.5 4.5L19 7.5",
    question: "M8.6 8.8a3.4 3.4 0 116.5 1.6c-.8 1.3-3.1 1.9-3.1 4.1M12 18.6v.1",
    checkCircle: "M12 3.5a8.5 8.5 0 100 17 8.5 8.5 0 000-17zM8.4 12.2l2.5 2.5 4.7-5",
    warnCircle: "M12 3.5a8.5 8.5 0 100 17 8.5 8.5 0 000-17zM12 7.8v5.2M12 16.2v.1",
    image: "M4 5h16v14H4zM4 16l4.5-4.5 3.5 3.5 2.5-2.5 5.5 5.5M15.5 8.5h.01",
    mountains: "M2.5 19h19l-6.2-9.5-3.4 5.1L8.7 9zM16.5 4.2a1.6 1.6 0 100 3.2 1.6 1.6 0 000-3.2z",
    userFocus: "M4 8.5V4h4.5M15.5 4H20v4.5M20 15.5V20h-4.5M8.5 20H4v-4.5M12 7.5a2.5 2.5 0 100 5 2.5 2.5 0 000-5zM7.6 17c1-1.7 2.6-2.6 4.4-2.6s3.4.9 4.4 2.6",
    walk: "M13.5 3.5a1.6 1.6 0 100 3.2 1.6 1.6 0 000-3.2zM7 12l2.8-3.3h3.7l2.4 3.6 2.6.7M12.6 8.7l-1.6 6.1 3.3 2.6v3.6M11 14.8L8.4 20.6",
    shirt: "M9.5 4l2.5 1.8L14.5 4 19 6.6 17 10l-1.4-.8V20H8.4V9.2L7 10 5 6.6z",
    grid: "M4.5 4.5h6v6h-6zM13.5 4.5h6v6h-6zM4.5 13.5h6v6h-6zM13.5 13.5h6v6h-6z",
    caretLeft: "M14.5 6.5L9 12l5.5 5.5",
    caretRight: "M9.5 6.5L15 12l-5.5 5.5",
    caretDown: "M6.5 9.5L12 15l5.5-5.5",
    bookmark: "M6.5 3.8h11v16.4L12 16.3l-5.5 3.9z",
    warning: "M12 4.2L21 19.5H3zM12 10v4.2M12 17v.1",
    info: "M12 3.5a8.5 8.5 0 100 17 8.5 8.5 0 000-17zM12 11v5.2M12 7.9v.1",
    download: "M12 4v10m-4-3 4 4 4-4M5 20h14",
    keyboard: "M3 7h18v10H3zM7 10h.01M10 10h.01M13 10h.01M16 10h.01M8 14h8",
    repeat: "M17 4l3 3-3 3M20 7H8a4 4 0 00-4 4v1M7 20l-3-3 3-3M4 17h12a4 4 0 004-4v-1",
    scissors: "M6 5a2.5 2.5 0 100 5 2.5 2.5 0 000-5M6 14a2.5 2.5 0 100 5 2.5 2.5 0 000-5M8.3 8.8L19.5 16.5M8.3 15.2L19.5 7.5",
    stepBack: "M6 6v12M18 6l-8 6 8 6z",
    stepFwd: "M18 6v12M6 6l8 6-8 6z",
    pip: "M3 6h18v12H3zM12 11h7v5h-7z",
    stop: "M6.5 6.5h11v11h-11z",
    pencil: "M15.2 4.8l4 4L8.5 19.5H4.5v-4L15.2 4.8z",
  };
  const FILLED = new Set(["play", "pause", "stop"]);
  function Ico({ name, size = 17, fill = false, className = "ico", style }) {
    const d = PATHS[name];
    if (!d) return null;
    const solid = fill || FILLED.has(name);
    // 點狀圖示(⋯)用粗筆畫畫成圓點。
    const sw = name === "dots" ? 3 : 1.6;
    return html`<svg width=${size} height=${size} viewBox="0 0 24 24" class=${className} style=${style}
      fill=${solid ? "currentColor" : "none"} stroke=${FILLED.has(name) || (solid && name === "bookmark") ? "none" : "currentColor"}
      stroke-width=${sw} stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d=${d} /></svg>`;
  }

  // ---------- 影片內容地圖(DESIGN-BRIEF A-25)共用的小工具 ----------

  // 幀縮圖的記憶體快取。所有媒體端點都回 `private, no-store`(私人圖片不進瀏覽器的
  // 磁碟快取),所以瀏覽器不會幫忙記;時間軸預覽與卡片換章會反覆要同一張,在這裡
  // 留成 blob URL。LRU,超過上限就 revoke 最舊的。
  // exact = 時刻收藏:那一刻的精確畫面(/moment-thumb),不是最近的已索引幀。
  const momentThumbUrl = (vid, ts) => `/api/videos/${vid}/moment-thumb/${Math.round((ts || 0) * 1000)}`;
  const thumbCache = (() => {
    const LIMIT = 600;
    const urls = new Map();
    const pending = new Map();
    const keyOf = (vid, ts, exact) => `${exact ? "e" : "i"}:${vid}:${Math.round((ts || 0) * 1000)}`;
    const peek = (vid, ts, exact = false) => {
      const k = keyOf(vid, ts, exact), u = urls.get(k);
      if (u) { urls.delete(k); urls.set(k, u); }
      return u;
    };
    const get = (vid, ts, exact = false) => {
      const hit = peek(vid, ts, exact);
      if (hit) return Promise.resolve(hit);
      const k = keyOf(vid, ts, exact);
      if (pending.has(k)) return pending.get(k);
      const p = fetch(exact ? momentThumbUrl(vid, ts) : videoThumbUrl(vid, ts))
        .then(r => r.ok ? r.blob() : null)
        .then(b => {
          pending.delete(k);
          if (!b) return null;
          const u = URL.createObjectURL(b);
          urls.set(k, u);
          while (urls.size > LIMIT) {
            const [oldKey, oldUrl] = urls.entries().next().value;
            urls.delete(oldKey);
            URL.revokeObjectURL(oldUrl);
          }
          return u;
        })
        .catch(() => { pending.delete(k); return null; });
      pending.set(k, p);
      return p;
    };
    return { get, peek };
  })();

  // 章節列表,卡片 hover 與播放器共用;播放器開啟或重算時會換成最新的。
  const chapterCache = new Map();
  const fetchChapters = (vid) => {
    const p = api(`/api/videos/${vid}/chapters`).catch(() => null);
    chapterCache.set(vid, p);
    return p;
  };
  const chaptersFor = (vid) => chapterCache.get(vid) || fetchChapters(vid);
  // 時刻收藏(只留原檔沒變的、依時間排),卡片 hover 用;播放器載入/改動後會換成最新的。
  const bookmarkCache = new Map();
  const liveSorted = (items) => (items || []).filter(b => !b.stale).sort((a, b) => a.ts - b.ts);
  const bookmarksFor = (vid) => {
    if (!bookmarkCache.has(vid)) {
      bookmarkCache.set(vid, api(`/api/videos/${vid}/bookmarks`).then(r => liveSorted(r && r.items))
        .catch(() => { bookmarkCache.delete(vid); return []; }));
    }
    return bookmarkCache.get(vid);
  };

  // 章節分界來自抽樣幀,第一章從第一個抽樣點開始、最後一章停在最後一個抽樣點。
  // 顯示時接成連續的 0 → 片長(時間軸上才不會兩頭留空),每章從上一章結束處開始。
  const spanChapters = (items, dur) => (items || []).map((c, i, all) => ({
    ...c,
    s: i === 0 ? 0 : c.start_ts,
    e: i === all.length - 1 ? Math.max(c.end_ts, dur || 0) : all[i + 1].start_ts,
  }));

  // 章節邊界的誤差(A-6):精準層沒有誤差,不顯示。
  const fmtAccuracy = (r) => {
    if (!r || r.precise || !(r.accuracy_sec > 0)) return null;
    const sec = r.accuracy_sec;
    if (sec < 60) return tr("邊界約 ±{n} 秒", { n: Math.max(1, Math.round(sec)) });
    return tr("邊界約 ±{n} 分", { n: String(Math.round(sec / 6) / 10).replace(/\.0$/, "") });
  };
  // 不精準的時間點前面加「≈」,不把 ±1 分鐘的邊界印成一個精準值。
  const approx = (r, s) => `${r && r.precise ? "" : "≈"}${fmt(s)}`;

  // 已排序的 ts 陣列裡,離 t 最近的那一個的索引。
  const nearestIndex = (list, t) => {
    let lo = 0, hi = list.length - 1;
    if (hi < 0) return -1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (list[mid] < t) lo = mid + 1; else hi = mid;
    }
    return lo > 0 && Math.abs(list[lo - 1] - t) <= Math.abs(list[lo] - t) ? lo - 1 : lo;
  };

  // ---------- 時刻收藏在時間軸上的吸附 ----------
  // 吸的是預覽與播放頭,不是游標:游標照樣自由,只決定「這個位置算哪一張」。
  //   - 範圍用 px(時間軸寬度會變),相鄰兩張在中點切開,誰也搶不走誰;
  //   - 擠在一起的併成一組,這組的範圍撐寬到每張至少 BM_SLOT,左右移動逐張切換;
  //   - 已吸住時邊界往外多留 BM_HOLD,不在邊上閃;移動太快(掃過)不吸;Alt 暫停吸附。
  const BM_R = 11;            // px;單張的吸附半徑
  const BM_DRAG_R = 6;        // px;拖曳時縮小,不妨礙微調
  const BM_GAP = 9;           // px;比這更近就併成一組
  const BM_SLOT = 22;         // px;一組展開後每張分到的寬度
  const BM_ZONE_MAX = 160;    // px;一組最多撐到這麼寬,張數再多就每張分少一點,不佔掉半條時間軸
  const BM_HOLD = 4;          // px
  const BM_FAST = 1.2;        // px/ms
  const BM_SETTLE_MS = 90;    // 掃過後停下來,這麼久沒再動就補判一次
  const BM_STRIP_MAX = 7;     // 一組展開最多同時顯示幾張

  // list:已依 ts 排序的收藏;回傳 [{l, r, ids}](px,ids 是 list 的索引)。
  function bookmarkZones(list, dur, width, radius = BM_R) {
    if (!(dur > 0) || !(width > 0) || !list.length) return [];
    const xs = list.map(b => Math.min(width, Math.max(0, (b.ts / dur) * width)));
    const groups = [];
    xs.forEach((x, i) => {
      const g = groups[groups.length - 1];
      if (g && x - xs[g[g.length - 1]] < BM_GAP) g.push(i); else groups.push([i]);
    });
    const zones = groups.map(ids => {
      const a = xs[ids[0]], b = xs[ids[ids.length - 1]], c = (a + b) / 2;
      const half = ids.length > 1
        ? Math.max((b - a) / 2 + radius, Math.min(ids.length * BM_SLOT, BM_ZONE_MAX) / 2) : radius;
      return { l: Math.max(0, c - half), r: Math.min(width, c + half), ids };
    });
    for (let k = 1; k < zones.length; k++) {
      const p = zones[k - 1], q = zones[k];
      if (p.r > q.l) {
        const mid = (xs[p.ids[p.ids.length - 1]] + xs[q.ids[0]]) / 2;
        p.r = Math.min(p.r, mid);
        q.l = Math.max(q.l, mid);
      }
    }
    return zones;
  }

  // x 落在哪一張;prev = 目前吸住的那張的索引(邊界寬限用)。回傳 { zone, sel } | null。
  function pickBookmark(zones, x, prev = -1) {
    const within = (z, pad) => x >= z.l - pad && x <= z.r + pad;
    let zone = zones.find(z => within(z, 0));
    if (!zone && prev >= 0) zone = zones.find(z => z.ids.includes(prev) && within(z, BM_HOLD));
    if (!zone) return null;
    const n = zone.ids.length;
    if (n === 1) return { zone, sel: zone.ids[0] };
    const k = Math.floor((x - zone.l) / ((zone.r - zone.l) / n));
    return { zone, sel: zone.ids[Math.min(n - 1, Math.max(0, k))] };
  }
  window.__vpBookmarkSnap = { bookmarkZones, pickBookmark };   // 給瀏覽器端驗證用

  // ---------- 第 1 層:格狀卡片 hover 看章節 ----------
  // window.VideoPeek({ video, ts, alt }) 取代卡片裡的 VideoThumbnail:平常就是那張縮圖;
  // 滑鼠停一下,左右移動就換成一格格畫面,底部分段條標出是第幾格。觸控裝置沒有 hover,
  // 只在播放器裡提供。格子怎麼來(使用者 2026-10-05):
  //   * 時刻收藏夠多(≥ PEEK_MIN)→ 只看收藏;使用者挑的比自動代表幀更能叫回記憶。
  //   * 收藏只有一兩張 → 章節 + 收藏:收藏自成一格插進它那一章旁邊;離那章代表幀很近
  //     (同一個畫面)就直接取代那章的畫面,不排兩張幾乎一樣的。
  //   * 沒有收藏 → 章節。
  //   相差不到 1 秒的收藏先併成一格(標「+n」),上面的張數算的是併完的格數。
  // 不論哪種,超過 PEEK_MAX 格就平均抽掉一些(收藏優先留下),太密的話滑一點點就跳好幾格。
  const PEEK_DELAY = 180;
  const PEEK_MIN = 3;          // 至少這麼多格才值得 hover;收藏到這個數就只看收藏
  const PEEK_MAX = 12;
  const PEEK_SAME_SEC = 2;     // 收藏離章節代表幀這麼近就算同一個畫面
  const PEEK_MERGE_SEC = 1;    // 相鄰收藏差不到這麼多併成一格(使用者 2026-10-05):幾乎同一個畫面,排幾格只是重複
  // 依時間串起來,和前一張差 < PEEK_MERGE_SEC 就同一組;代表那張優先取有名稱的,沒有就取最早的。
  const mergeClose = (bms) => {
    const groups = [];
    bms.forEach(b => {
      const g = groups[groups.length - 1];
      if (g && b.ts - g[g.length - 1].ts < PEEK_MERGE_SEC) g.push(b);
      else groups.push([b]);
    });
    return groups.map(g => ({ ...(g.find(b => b.label) || g[0]), more: g.length - 1 }));
  };
  // 平均挑 max 個,keep(c) 為真的優先;回傳仍依時間排序。
  const thinOut = (items, max, keep) => {
    if (items.length <= max) return items;
    const spread = (list, n) => list.length <= n ? list
      : Array.from({ length: n }, (_, k) => list[Math.floor((k + 0.5) * list.length / n)]);
    const must = items.filter(keep);
    const picked = must.length >= max ? spread(must, max)
      : must.concat(spread(items.filter(c => !keep(c)), max - must.length));
    return picked.sort((a, b) => a.s - b.s);
  };
  const peekItems = (chapterItems, rawBms, dur) => {
    const bms = mergeClose(rawBms);
    const bmItem = (b) => ({ idx: `bm${b.id}`, s: b.ts, e: b.ts, keyframe_ts: b.ts, bm: b, only: true });
    if (bms.length >= PEEK_MIN) return thinOut(bms.map(bmItem), PEEK_MAX, () => true);
    const items = spanChapters(chapterItems, dur).map(c => ({ ...c, bm: null }));
    bms.forEach(b => {
      const host = items.find((c, i) => !c.only && b.ts >= c.s && (b.ts < c.e || i === items.length - 1));
      if (host && !host.bm && Math.abs(host.keyframe_ts - b.ts) <= PEEK_SAME_SEC) host.bm = b;
      else items.push(bmItem(b));
    });
    // 插進來的收藏排在它那一章的代表幀前或後(依時間),分段條才不會跳回頭。
    items.sort((a, b) => (a.bm ? a.bm.ts : a.keyframe_ts) - (b.bm ? b.bm.ts : b.keyframe_ts));
    return thinOut(items, PEEK_MAX, c => Boolean(c.bm));
  };
  window.__vpPeekItems = peekItems;   // 給瀏覽器端驗證用
  window.VideoPeek = function VideoPeek({ video, ts, alt = "", className = "" }) {
    const vid = video.video_id;
    const isPreview = video.evidence && video.evidence.representative === "preview";
    const [coverTs, setCoverTs] = useState(video.cover_ts ?? null);
    useEffect(() => setCoverTs(video.cover_ts ?? null), [vid, video.cover_ts]);
    useEffect(() => {
      if (!isPreview) return;
      const changed = (e) => {
        if (e.detail.videoId === vid) setCoverTs(e.detail.coverTs);
      };
      window.addEventListener("lis:video-cover-changed", changed);
      return () => window.removeEventListener("lis:video-cover-changed", changed);
    }, [vid, isPreview]);
    const [peek, setPeek] = useState(null);      // { r, items } 兩章以上才有
    const [idx, setIdx] = useState(0);
    const [src, setSrc] = useState(null);
    const inside = useRef(false);
    const ratio = useRef(0);
    const timer = useRef(0);
    useEffect(() => () => clearTimeout(timer.current), []);

    const ratioOf = (e) => {
      const r = e.currentTarget.getBoundingClientRect();
      return r.width > 0 ? Math.min(0.9999, Math.max(0, (e.clientX - r.left) / r.width)) : 0;
    };
    const onEnter = (e) => {
      if (e.pointerType !== "mouse") return;
      inside.current = true;
      ratio.current = ratioOf(e);
      clearTimeout(timer.current);
      timer.current = setTimeout(() => {
        Promise.all([chaptersFor(vid), bookmarksFor(vid)]).then(([r, bms]) => {
          if (!inside.current) return;
          const items = peekItems(r && r.items, bms, video.duration);
          if (items.length < 2) return;
          items.forEach(c => c.bm ? thumbCache.get(vid, c.bm.ts, true) : thumbCache.get(vid, c.keyframe_ts));
          setIdx(Math.floor(ratio.current * items.length));
          setPeek({ r, items });
        });
      }, PEEK_DELAY);
    };
    const onMove = (e) => {
      ratio.current = ratioOf(e);
      if (peek) {
        const i = Math.floor(ratio.current * peek.items.length);
        if (i !== idx) setIdx(i);
      }
    };
    const onLeave = () => {
      inside.current = false;
      clearTimeout(timer.current);
      setPeek(null);
      setSrc(null);
    };

    const cur = peek ? peek.items[Math.min(idx, peek.items.length - 1)] : null;
    const curTs = cur ? (cur.bm ? cur.bm.ts : cur.keyframe_ts) : null;
    const curExact = Boolean(cur && cur.bm);
    useEffect(() => {
      if (curTs == null) return;
      let live = true;
      const hit = thumbCache.peek(vid, curTs, curExact);
      if (hit) setSrc(hit);
      else thumbCache.get(vid, curTs, curExact).then(u => { if (live && u) setSrc(u); });
      return () => { live = false; };
    }, [vid, curTs, curExact]);

    return html`
      <${React.Fragment}>
        <${VideoThumbnail} videoId=${vid}
          ts=${isPreview ? (coverTs ?? video.preview_ts ?? ts) : ts}
          exact=${isPreview && coverTs != null} alt=${alt} className=${className} />
        <span class=${"vpeek" + (cur ? " on" : "")} aria-hidden="true"
              onPointerEnter=${onEnter} onPointerMove=${onMove} onPointerLeave=${onLeave}>
          ${cur ? html`
            ${src ? html`<img class="vpeek-img" src=${src} alt="" />` : null}
            <span class=${"vpeek-label" + (cur.bm ? " bm" : "")}
                  title=${cur.only ? fmt(cur.s) : [`${fmt(cur.s)} – ${fmt(cur.e)}`, fmtAccuracy(peek.r)].filter(Boolean).join(" · ")}>
              ${idx + 1}/${peek.items.length} · ${cur.bm ? html`${fmt(cur.bm.ts)}${cur.bm.label ? ` ${cur.bm.label}` : ""}${cur.bm.more ? ` +${cur.bm.more}` : ""}` : approx(peek.r, cur.s)}</span>
            <span class="vpeek-bar">
              ${peek.items.map((c, i) => html`<i key=${c.idx} class=${[i === idx ? "on" : "", c.bm ? "bm" : ""].filter(Boolean).join(" ")}></i>`)}
            </span>` : null}
        </span>
      <//>`;
  };

  // 組合搜尋的軸,照設計稿的順序。「互動」刻意不放(實驗中)。
  const AXES = [
    { k: "overall", name: tr("整體"), icon: "image" },
    { k: "scene", name: tr("場景"), icon: "mountains" },
    { k: "person", name: tr("人物"), icon: "userFocus" },
    { k: "pose", name: tr("姿勢"), icon: "walk" },
    { k: "clothing", name: tr("衣著"), icon: "shirt" },
  ];
  const readSlots = () => {
    try {
      const snap = window.compositionSnapshot ? window.compositionSnapshot() : null;
      return (snap && snap.slots) || {};
    } catch (e) { return {}; }
  };

  // ---------- 側欄「章節」分頁 ----------
  // 一章一列(代表畫面、時間範圍、收藏幀數、搜尋命中);點一章 = 跳過去並在下面攤開這章的
  // 畫面(三欄),收藏幀也依時間排進去。再點同一章收起。最接近目前位置的那格加白框。
  const SHEET_LIMIT = 24;
  // 時刻收藏的精確畫面;還沒抓到時呈現柔和骨架脈動。
  function MomentImg({ vid, ts, delay = 0 }) {
    const src = useMomentThumb(vid, ts, delay);
    return src ? html`<img src=${src} alt="" />` : html`<span class="vp-thumb-skel" aria-hidden="true"></span>`;
  }

  function ChapterFrames({ vid, c, last, curT, bms, allBms, onSeek }) {
    const [frames, setFrames] = useState(null);
    useEffect(() => {
      let live = true;
      setFrames(null);
      // /frames 的 end 含端點,而這一章的結束就是下一章的開始 —— 不扣掉一點,
      // 下一章的第一格會混進來。最後一章沒有下一章,照原樣。
      const end = last ? c.e : c.e - 0.001;
      api(`/api/videos/${vid}/frames?start=${c.s}&end=${end}&limit=${SHEET_LIMIT}`)
        .then(list => { if (live) setFrames(list || []); })
        .catch(() => { if (live) setFrames([]); });
      return () => { live = false; };
    }, [vid, c.s, c.e, last]);
    if (frames === null) {
      return html`<div class="vp-cgrid">${Array.from({ length: Math.min(9, Math.max(3, c.frame_count || 6)) },
        (_, i) => html`<div key=${i} class="vp-cf skel"></div>`)}</div>`;
    }
    const cells = frames.map(f => ({ ts: f.ts, bm: null }))
      .concat(bms.map(b => ({ ts: b.ts, bm: b })))
      .sort((a, b) => a.ts - b.ts);
    const here = curT >= c.s && curT <= c.e && cells.length ? nearestIndex(cells.map(x => x.ts), curT) : -1;
    return html`
      <div class="vp-cgrid">
        ${cells.map((f, i) => html`
          <button key=${f.bm ? `b${f.bm.id}` : `f${f.ts}`} type="button"
                  class=${"vp-cf" + (i === here ? " here" : f.bm ? " bm" : "")} onClick=${() => onSeek(f.ts)}
                  title=${f.bm ? [tr("收藏幀"), f.bm.label].filter(Boolean).join(" ") : tr("跳到 {time}", { time: fmt(f.ts) })}>
            ${f.bm ? html`<${MomentImg} vid=${vid} ts=${f.bm.ts} />` : html`<${VideoThumbnail} videoId=${vid} ts=${f.ts} alt="" />`}
            ${f.bm ? html`<span class="vp-cf-bm"><${Ico} name="bookmark" fill size=${12} /></span>` : null}
            <span class="vp-cf-time">${f.bm ? fmtBm(f.bm, allBms) : fmt(f.ts)}</span>
          </button>`)}
      </div>`;
  }

  function ChapterList({ vid, r, items, cur, open, curT, hits, bms, onPick, onSeek, onRebuild }) {
    if (!r) return html`<div class="vp-empty"><span class="sub">${tr("載入中…")}</span></div>`;
    if (!items.length) {
      return html`
        <div class="vp-empty">
          <span>${tr("這支影片還沒有章節")}</span>
          <span class="sub">${tr("章節從抽樣畫面推導，不解碼、不跑模型，很快。")}</span>
          <button type="button" class="vp-ob" style=${{ alignSelf: "flex-start" }} onClick=${onRebuild}>${tr("建立章節")}</button>
        </div>`;
    }
    const acc = fmtAccuracy(r);
    return html`
      <div class="vp-list">
        ${acc ? html`<span class="vp-list-note">${acc}</span>` : null}
        ${items.map((c, i) => {
          const last = i === items.length - 1;
          const inBm = bms.filter(b => b.ts >= c.s && (b.ts < c.e || last));
          const isOpen = open === i;
          return html`
            <div key=${c.idx} class="vp-chap-item">
              <button type="button" class=${"vp-crow" + (i === cur ? " on" : "")} aria-expanded=${isOpen}
                      onClick=${() => onPick(i)}>
                <span class="vp-crow-thumb"><${VideoThumbnail} videoId=${vid} ts=${c.keyframe_ts} alt="" /></span>
                <span class="vp-crow-text">
                  <span class="t">${tr("第 {n} 章", { n: i + 1 })}</span>
                  <span class="r">${approx(r, c.s)} – ${approx(r, c.e)}</span>
                </span>
                ${inBm.length ? html`<span class="vp-crow-bm" title=${tr("收藏幀")}><${Ico} name="bookmark" fill size=${12} />${inBm.length}</span>` : null}
                ${hits.has(i) ? html`<span class="vp-dot" title=${tr("搜尋命中")}></span>` : null}
                <${Ico} name=${isOpen ? "caretDown" : "caretRight"} size=${12} className="ico vp-caret" />
              </button>
              ${isOpen ? html`<${ChapterFrames} vid=${vid} c=${c} last=${last} curT=${curT} bms=${inBm} allBms=${bms} onSeek=${onSeek} />` : null}
            </div>`;
        })}
      </div>`;
  }

  // ---------- 第 3 層:時間軸 hover 預覽 ----------
  // 自己掛事件、自己管 state,滑鼠移動只重繪這一小塊。縮圖是最近的已索引幀;
  // 時間永遠是游標的時間,跟那一幀差太多時角落另外標出那一幀的時間。
  // 靠近時刻收藏時改成吸到那一刻(見 bookmarkZones),縮圖是那一刻的精確畫面。
  // snapRef 回報目前吸住的收藏給播放器:點下去/拖曳時跳到那一刻,而不是游標的位置。
  const PEEK_FAR = 5;          // 秒;最近的幀離游標超過這麼遠才標出它的時間
  const PREVIEW_H = 82;
  const STRIP_H = 56;
  // 時刻收藏的精確縮圖(blob URL);快取沒有就去抓(delay 毫秒後),抓到前先留著上一張。
  function useMomentThumb(vid, ts, delay = 0) {
    const [src, setSrc] = useState(() => ts == null ? null : thumbCache.peek(vid, ts, true) || null);
    useEffect(() => {
      if (ts == null) return;
      const hit = thumbCache.peek(vid, ts, true);
      if (hit) { setSrc(hit); return; }
      let live = true;
      const go = () => thumbCache.get(vid, ts, true).then(u => { if (live && u) setSrc(u); });
      const timer = setTimeout(go, delay);
      return () => { live = false; clearTimeout(timer); };
    }, [vid, ts, delay]);
    return src;
  }
  function PeekThumb({ vid, ts, w, h, cls = "", badge = null }) {
    const src = useMomentThumb(vid, ts);
    return html`<div class=${"vp-peek-img" + (cls ? " " + cls : "")} style=${{ width: `${w}px`, height: `${h}px` }}>
      ${src ? html`<img src=${src} alt="" />` : null}${badge}</div>`;
  }
  function TimelinePeek({ vid, dur, trackRef, moments, items, aspect, bookmarks, snapRef }) {
    const [at, setAt] = useState(null);        // { x, w, t, snap: { ids, sel, cx } | null }
    const [src, setSrc] = useState(null);
    const bmRef = useRef(bookmarks);
    bmRef.current = bookmarks;
    useEffect(() => {
      const el = trackRef.current;
      if (!el) return;
      let last = null, settle = 0, prevId = null;
      // input: { clientX, altKey, dragging, touch };speed:px/ms(掃過判斷)
      const evaluate = (input, speed) => {
        clearTimeout(settle);
        // 比例用 getBoundingClientRect 算(跟 clientX 同一套座標),寫回 left 的 px 要用
        // clientWidth:body 的 zoom(介面大小)會把 rect 放大,拿它當 left 會再被放大一次,
        // 越往右偏越多。吸附的 px 門檻是眼睛看到的距離,所以用 rect 的寬度算。
        const rect = el.getBoundingClientRect();
        const r = rect.width > 0 ? Math.min(1, Math.max(0, (input.clientX - rect.left) / rect.width)) : 0;
        const w = el.clientWidth;
        const list = bmRef.current || [];
        let snap = null;
        if (!input.altKey && list.length) {
          const zones = bookmarkZones(list, dur, rect.width, input.dragging ? BM_DRAG_R : BM_R);
          const prev = prevId == null ? -1 : list.findIndex(b => b.id === prevId);
          const hit = pickBookmark(zones, r * rect.width, prev);
          if (hit && !input.dragging && speed > BM_FAST && list[hit.sel].id !== prevId) {
            // 掃過去不吸;停下來就補判一次(停住之後不會再有 pointermove)。
            settle = setTimeout(() => evaluate(input, 0), BM_SETTLE_MS);
          } else if (hit) {
            const scale = rect.width > 0 ? w / rect.width : 1;
            snap = { ids: hit.zone.ids.map(i => list[i].id), sel: list[hit.sel].id,
                     cx: ((hit.zone.l + hit.zone.r) / 2) * scale };
          }
        }
        const id = snap ? snap.sel : null;
        if (id !== prevId && id != null && input.touch && navigator.vibrate) navigator.vibrate(8);
        prevId = id;
        snapRef.current = snap ? list.find(b => b.id === id) : null;
        setAt({ x: r * w, w, t: r * dur, snap });
      };
      const show = (e) => {
        if (!(dur > 0)) return;
        if (e.pointerType !== "mouse" && !(el.hasPointerCapture && el.hasPointerCapture(e.pointerId))) return;
        let speed = 0;
        const now = performance.now();
        if (e.type === "pointermove") {
          if (last) speed = Math.abs(e.clientX - last.x) / Math.max(1, now - last.t);
          last = { x: e.clientX, t: now };
        }
        // pointerdown 不算拖曳:按下去要跳到「剛剛看到的」那一刻。
        evaluate({ clientX: e.clientX, altKey: e.altKey, touch: e.pointerType !== "mouse",
                   dragging: e.type === "pointermove" && e.buttons > 0 }, speed);
      };
      const hide = (e) => {
        if (e.type === "pointerleave" && el.hasPointerCapture && el.hasPointerCapture(e.pointerId)) return;
        if (e.type === "pointerup" && e.pointerType === "mouse") return;
        clearTimeout(settle);
        last = null; prevId = null; snapRef.current = null;
        setAt(null);
      };
      el.addEventListener("pointermove", show);
      el.addEventListener("pointerdown", show);
      el.addEventListener("pointerleave", hide);
      el.addEventListener("pointerup", hide);
      el.addEventListener("pointercancel", hide);
      return () => {
        clearTimeout(settle);
        el.removeEventListener("pointermove", show);
        el.removeEventListener("pointerdown", show);
        el.removeEventListener("pointerleave", hide);
        el.removeEventListener("pointerup", hide);
        el.removeEventListener("pointercancel", hide);
      };
    }, [trackRef, dur]);

    const snap = at && at.snap;
    const mi = at && !snap && moments && moments.length ? nearestIndex(moments, at.t) : -1;
    const mts = mi >= 0 ? moments[mi] : null;
    useEffect(() => {
      if (mts == null) return;
      let live = true;
      const hit = thumbCache.peek(vid, mts);
      if (hit) setSrc(hit);
      else thumbCache.get(vid, mts).then(u => { if (live && u) setSrc(u); });
      // 順手抓左右兩張,沿著時間軸滑過去時下一張多半已經在手上。
      [mi - 1, mi + 1].forEach(j => { if (j >= 0 && j < moments.length) thumbCache.get(vid, moments[j]); });
      return () => { live = false; };
    }, [vid, mts]);
    if (!at) return null;

    // 預覽卡:縮圖下面一行「時間 · 第幾章」;吸到收藏幀時改成「時間 · 名稱」,外框換收藏色。
    const chapOf = (tt) => {
      const ci = items.findIndex((c, i) => tt >= c.s && (tt < c.e || i === items.length - 1));
      return ci >= 0 && items.length > 1 ? tr("第 {n} 章", { n: ci + 1 }) : "";
    };
    const line = (time, sub, extra = null) => html`
      <span class="vp-peek-line"><span class="t">${time}</span>${sub ? html`<span class="sub">${sub}</span>` : null}${extra}</span>`;
    const bmBadge = html`<span class="vp-peek-bmicon"><${Ico} name="bookmark" fill size=${12} /></span>`;
    const fit = (x, half) => Math.min(Math.max(x, half), Math.max(half, at.w - half));
    const byId = new Map((bookmarks || []).map(b => [b.id, b]));
    const sel = snap && byId.get(snap.sel);
    if (sel) {
      const ids = snap.ids.filter(id => byId.has(id));
      const markX = dur > 0 ? (sel.ts / dur) * at.w : 0;
      const mark = html`<div class="vp-bm-snap" style=${{ left: `${markX}px` }} aria-hidden="true"></div>`;
      const selClip = sel.kind === "clip" && sel.start_ms != null && sel.end_ms > sel.start_ms;
      const selClipBadge = selClip ? html`<span class="vp-peek-clip">${((sel.end_ms - sel.start_ms) / 1000).toFixed(1)}s</span>` : null;
      if (ids.length <= 1) {
        const w = Math.round(Math.min(200, Math.max(84, PREVIEW_H * aspect)));
        return html`${mark}
          <div class="vp-peek bm" style=${{ left: `${fit(markX, w / 2 + 6)}px` }} aria-hidden="true">
            <${PeekThumb} vid=${vid} ts=${sel.ts} w=${w} h=${PREVIEW_H} badge=${bmBadge} />
            ${line(fmtBm(sel, bookmarks), sel.label || tr("收藏幀"), selClipBadge)}
          </div>`;
      }
      // 一組:縮圖排成一排,左右移動逐張切換;太多張時只顯示目前這張附近的。
      const k = ids.indexOf(snap.sel);
      const from = Math.max(0, Math.min(ids.length - BM_STRIP_MAX, k - (BM_STRIP_MAX >> 1)));
      const shown = ids.slice(from, from + BM_STRIP_MAX);
      const tw = Math.round(Math.min(110, Math.max(56, STRIP_H * aspect)));
      const half = (shown.length * (tw + 4) + 40) / 2;
      return html`${mark}
        <div class="vp-peek bm" style=${{ left: `${fit(snap.cx, half)}px` }} aria-hidden="true">
          <div class="vp-peek-strip">
            ${from > 0 ? html`<span class="vp-peek-more">+${from}</span>` : null}
            ${shown.map(id => html`<${PeekThumb} key=${id} vid=${vid} ts=${byId.get(id).ts} w=${tw} h=${STRIP_H}
                                                  cls=${id === snap.sel ? "sel" : ""} />`)}
            ${from + shown.length < ids.length ? html`<span class="vp-peek-more">+${ids.length - from - shown.length}</span>` : null}
          </div>
          ${line(fmtBm(sel, bookmarks), sel.label || tr("收藏幀"), html`${selClipBadge}<span class="n">${k + 1}/${ids.length}</span>`)}
        </div>`;
    }

    const hasThumb = mts != null && src;
    const w = hasThumb ? Math.round(Math.min(200, Math.max(84, PREVIEW_H * aspect))) : 0;
    const far = mts != null && Math.abs(mts - at.t) > PEEK_FAR;
    return html`
      <div class=${"vp-peek" + (hasThumb ? "" : " bare")} style=${{ left: `${fit(at.x, Math.max(w, 64) / 2 + 6)}px` }} aria-hidden="true">
        ${hasThumb ? html`
          <div class="vp-peek-img" style=${{ width: `${w}px`, height: `${PREVIEW_H}px` }}>
            <img src=${src} alt="" />
            ${far ? html`<span class="vp-peek-at" title=${tr("最近的已索引畫面")}>${tr("畫面 {time}", { time: fmt(mts) })}</span>` : null}
          </div>` : null}
        ${line(fmt(at.t), chapOf(at.t))}
      </div>`;
  }

  // 側欄三個分頁;側欄開關鈕預設開「收藏幀」。
  const TOAST_ACTION_MS = 4500;
  const BM_HERE = 0.25;   // 秒;播放頭離收藏這麼近就算「在這一刻」

  // 同一個播放器位置可能被返回／前進或下一個收藏直接換來源。
  // 用播放來源作為 session 身分，時間、錯誤、面板與編輯草稿都跟著重新建立。
  window.VideoPlayerModal = function VideoPlayerModal(props) {
    const key = JSON.stringify([props.video.video_id, props.bookmarkId ?? null,
      props.startTs ?? 0, props.replayMode || "point", Boolean(props.startPaused)]);
    return html`<${VideoPlayerSession} key=${key} ...${props} />`;
  };

  function VideoPlayerSession({ video, startTs, onClose, toast, tags, onSimilarFrame,
      onTrashed, viewSource = "videos", bookmarkId, replayMode = "point", startPaused = false, onClipEnd }) {
    const vid = video.video_id;
    const vref = useRef(null);
    const cardRef = useRef(null);
    const colRef = useRef(null);
    const headRef = useRef(null);
    const fillRef = useRef(null);
    const clickTimerRef = useRef(0);
    const fsTimerRef = useRef(0);
    const osdTimerRef = useRef(0);
    const tRef = useRef(bookmarkId ? 0 : startTs || 0);        // Validate a saved source before positioning.
    const replayUsed = useRef(Boolean(bookmarkId));
    useViewRecorder("video", vid, viewSource, () => tRef.current, () => !replayUsed.current);
    const clipRef = useRef(null);
    const pendingReplay = useRef(null);
    const [clipState, setClipState] = useState(null);
    const [clipEditor, setClipEditor] = useState(null);
    const [replayReady, setReplayReady] = useState(!bookmarkId);

    const [err, setErr] = useState(false);
    const [retry, setRetry] = useState(0);
    const [transcoding, setTranscoding] = useState(false);
    const [playing, setPlaying] = useState(false);
    const [t, setT] = useState(startTs || 0);
    const [dur, setDur] = useState(video.duration || 0);
    const [playbackSize, setPlaybackSize] = useState(null);
    const [bufferedEnd, setBufferedEnd] = useState(0);
    const [panel, setPanel] = useState(defaultViewerPanel);
    const [menu, setMenu] = useState(null);           // "more" | "album" | "rate" | null
    const [fileInfo, setFileInfo] = useState(null);
    const [fileInfoError, setFileInfoError] = useState("");
    const [infoAttempt, setInfoAttempt] = useState(0);
    const [indexOpen, setIndexOpen] = useState(false);
    const [shortcutsOpen, setShortcutsOpen] = useState(false);
    const [tagFilter, setTagFilter] = useState("");
    const [frame, setFrame] = useState(null);         // 最近的抽樣幀 {ts, labels};false = 這支沒有抽樣幀
    const [chapters, setChapters] = useState(null);
    const [openChap, setOpenChap] = useState(null);   // 章節分頁攤開的那一章
    const [collections, setCollections] = useState([]);
    const [bookmarks, setBookmarks] = useState([]);
    const [bookmarkBusy, setBookmarkBusy] = useState(false);
    const [bookmarkError, setBookmarkError] = useState("");
    const [drafts, setDrafts] = useState({});         // 收藏幀名稱的編輯中文字 {id: text}
    const [bmFilter, setBmFilter] = useState("all");  // "all" | "clip" | "rec"
    const [bmSearch, setBmSearch] = useState("");
    const [nudgingId, setNudgingId] = useState(null);
    const bmListRef = useRef(null);
    const [replayBlocked, setReplayBlocked] = useState(false);
    const bookmarkSource = useRef(null);
    const [slots, setSlots] = useState(readSlots);
    const [pending, setPending] = useState({});       // 組合:分析中的軸
    const [note, setNote] = useState(null);           // {msg, tone, icon, fill, mark, action, actionLabel}
    const [osd, setOsd] = useState(null);             // {text, icon, key} 畫面中央短暫提示
    const [fs, setFs] = useState(false);
    const [fsIdle, setFsIdle] = useState(false);
    const [muted, setMuted] = useState(readMuted);
    const [volume, setVolume] = useState(readVol);
    const [rate, setRate] = useState(readRate);
    const [buffering, setBuffering] = useState(!bookmarkId && !startPaused);
    const paused = !playing || err;
    const alive = useRef(true);
    useEffect(() => {
      alive.current = true;
      return () => {
        alive.current = false;
        clipRef.current = null;
        pendingReplay.current = null;
        clearTimeout(clickTimerRef.current);
        clearTimeout(fsTimerRef.current);
        clearTimeout(osdTimerRef.current);
      };
    }, []);

    const flashOsd = useCallback((text, icon = null) => {
      if (!alive.current) return;
      clearTimeout(osdTimerRef.current);
      setOsd({ text, icon, key: Date.now() });
      osdTimerRef.current = setTimeout(() => { if (alive.current) setOsd(null); }, 720);
    }, []);

    React.useLayoutEffect(() => {
      const dialog = cardRef.current;
      dialog.showModal();
      return () => dialog.close();
    }, []);

    const inOtherDialog = (event) => {
      const dialog = event.target?.closest?.("dialog[open]");
      return Boolean(dialog && dialog !== cardRef.current);
    };
    useDialogFocus({
      open: true,
      containerRef: cardRef,
      trapFocusIn: true,
      restoreFocus: true,
      onKeyDown: inOtherDialog,
    });

    useEffect(() => {
      if (panel !== "info" || fileInfo) return;
      let current = true;
      setFileInfoError("");
      api(`/api/videos/${vid}/info`)
        .then(data => { if (current) setFileInfo(data); })
        .catch(e => { if (current) setFileInfoError(e.message); });
      return () => { current = false; };
    }, [panel, vid, fileInfo, infoAttempt]);

    // ---------- toast(播放器自己的,在頂列下方;可以帶一個動作:命名、復原) ----------
    const noteTimer = useRef(0);
    const say = useCallback((msg, tone = "ok", opts = {}) => {
      if (!alive.current) return;
      clearTimeout(noteTimer.current);
      setNote({ msg, tone, ...opts, key: Date.now() });
      noteTimer.current = setTimeout(() => { if (alive.current) setNote(null); }, opts.action ? TOAST_ACTION_MS : TOAST_MS);
    }, []);
    useEffect(() => () => clearTimeout(noteTimer.current), []);
    const runNoteAction = () => {
      const fn = note && note.action;
      clearTimeout(noteTimer.current);
      setNote(null);
      if (fn) fn();
    };

    // ---------- 播放 ----------
    const sync = () => {
      const el = vref.current;
      if (!el) return;
      tRef.current = el.currentTime;
      setT(el.currentTime);
    };
    const onMeta = () => {
      const el = vref.current;
      if (!el) return;
      el.volume = volume;
      el.playbackRate = rate;
      if (!video.duration && isFinite(el.duration)) setDur(el.duration);
      if (el.videoWidth > 0 && el.videoHeight > 0) setPlaybackSize([el.videoWidth, el.videoHeight]);
      if (tRef.current > 0) el.currentTime = tRef.current;
      if (pendingReplay.current) beginReplay(pendingReplay.current.item, pendingReplay.current.mode);
      else if (startPaused || bookmarkId) { el.pause(); setBuffering(false); }
    };
    const seek = (value) => {
      clipRef.current = null; setClipState(null);
      const max = dur > 0 ? Math.max(0, dur - 0.05) : Infinity;
      const v = Math.min(max, Math.max(0, Number(value) || 0));
      tRef.current = v;
      setT(v);
      if (vref.current && !err) vref.current.currentTime = v;
    };
    const beginReplay = (item, mode = "once") => {
      const el = vref.current;
      if (!el || item.stale) { say(tr("原檔已更新，請重新確認這個時刻"), "warn"); return; }
      if (el.readyState < 1) { pendingReplay.current = { item, mode }; return; }
      pendingReplay.current = null;
      setReplayBlocked(false); setBookmarkError("");
      replayUsed.current = true;
      const range = item.start_ms != null && item.end_ms > item.start_ms && mode !== "point";
      const target = range ? item.start_ms / 1000 : item.ts;
      el.pause();
      el.currentTime = target; tRef.current = target; setT(target);
      clipRef.current = range ? { id: item.id, revision: item.revision, start: target, end: item.end_ms / 1000, mode, validating: false } : null;
      setClipState(clipRef.current);
      if (range) el.play().catch(() => say(tr("按播放即可回播這一段"), "warn"));
    };
    const checkClipEnd = () => {
      const el = vref.current, clip = clipRef.current;
      if (!el || !clip || el.currentTime < clip.end) return;
      if (clip.mode === "loop" && !document.hidden) {
        el.pause();
        if (el.currentTime > clip.end) el.currentTime = clip.end;
        if (clip.validating) return;
        clip.validating = true;
        api(`/api/videos/${vid}/bookmarks`).then(result => {
          if (clipRef.current !== clip) return;
          const current = (result.items || []).find(b => b.id === clip.id);
          setBookmarks(result.items || []);
          if (!current || current.stale || current.revision !== clip.revision) throw new Error("原檔或片段已改變，停止循環；請重新開啟確認。");
          clip.validating = false;
          el.currentTime = clip.start; tRef.current = clip.start; setT(clip.start);
          if (!document.hidden) el.play().catch(() => {});
        }).catch(e => {
          if (clipRef.current !== clip) return;
          clipRef.current = null; setClipState(null); setReplayBlocked(true); setBookmarkError(e.message);
        });
      } else {
        el.pause(); el.currentTime = Math.min(clip.end, Number.isFinite(el.duration) ? el.duration : clip.end);
        tRef.current = el.currentTime; setT(el.currentTime);
        clipRef.current = null; setClipState(null);
        if (!document.hidden) onClipEnd && onClipEnd(clip.id);
      }
    };
    useEffect(() => {
      const hide = () => { if (document.hidden && vref.current) vref.current.pause(); };
      document.addEventListener("visibilitychange", hide);
      return () => document.removeEventListener("visibilitychange", hide);
    }, []);
    useEffect(() => {
      if (!bookmarkId) return;
      let active = true;
      api(`/api/videos/${vid}/bookmarks`).then(result => {
        if (!active) return;
        const item = (result.items || []).find(b => b.id === bookmarkId);
        if (!item || item.stale) { setReplayBlocked(true); setBuffering(false); setBookmarkError(tr("原檔或收藏已失效，停止自動定位")); return; }
        tRef.current = 0; setReplayReady(true);
        pendingReplay.current = { item, mode: replayMode };
        beginReplay(item, replayMode);
      }).catch(e => { if (active) { setBuffering(false); setBookmarkError(e.message); } });
      return () => { active = false; clipRef.current = null; };
    }, [vid, bookmarkId]);
    const syncBuffered = () => {
      const el = vref.current;
      if (!el || !el.buffered || !el.buffered.length) return;
      const cur = el.currentTime || 0;
      let end = 0;
      for (let i = 0; i < el.buffered.length; i++) {
        if (el.buffered.start(i) <= cur + 0.5 && el.buffered.end(i) > end) end = el.buffered.end(i);
      }
      if (!end) end = el.buffered.end(el.buffered.length - 1);
      setBufferedEnd(end);
    };
    const togglePlay = () => {
      setMenu(null);
      setShortcutsOpen(false);
      const el = vref.current;
      if (err || replayBlocked || !el) return;
      if (el.paused || el.ended) el.play().catch(() => {}); else el.pause();
    };
    const onStageClick = () => {
      if (menu) { setMenu(null); return; }
      if (shortcutsOpen) { setShortcutsOpen(false); return; }
      clearTimeout(clickTimerRef.current);
      clickTimerRef.current = setTimeout(() => { togglePlay(); }, 165);
    };
    const onStageDoubleClick = (e) => {
      if (err) return;
      e.preventDefault();
      clearTimeout(clickTimerRef.current);
      toggleFs();
    };
    // 播放中 timeupdate 一秒只有約 4 次,播放頭與已播進度條用 rAF 直接改 style,不必整個重繪。
    useEffect(() => {
      if (!playing || !(dur > 0)) return;
      let raf = 0;
      const tick = () => {
        const el = vref.current;
        checkClipEnd();
        if (el) {
          tRef.current = el.currentTime;
          const p = `${Math.min(100, Math.max(0, (100 * el.currentTime) / dur))}%`;
          if (headRef.current) headRef.current.style.left = p;
          if (fillRef.current) fillRef.current.style.width = p;
        }
        raf = requestAnimationFrame(tick);
      };
      raf = requestAnimationFrame(tick);
      return () => cancelAnimationFrame(raf);
    }, [playing, dur]);

    // React 的 muted 屬性只在掛載時生效,之後要直接改元素(重試會換一個新的 video 元素)。
    useEffect(() => { if (vref.current) vref.current.muted = muted; }, [muted, retry, err]);
    useEffect(() => { if (vref.current) vref.current.volume = volume; }, [volume, retry, err]);
    useEffect(() => { if (vref.current) vref.current.playbackRate = rate; }, [rate, retry, err]);
    const toggleMute = (showOsd = false) => setMuted(m => {
      const next = !m;
      try { localStorage.setItem(MUTE_KEY, next ? "1" : "0"); } catch (e) {}
      let vol = volume;
      if (!next && volume === 0) {
        vol = 0.5;
        setVolume(vol);
        try { localStorage.setItem(VOL_KEY, "0.5"); } catch (e) {}
      }
      if (showOsd) flashOsd(next ? tr("靜音") : tr("音量 {pct}%", { pct: Math.round(vol * 100) }), next ? "speakerX" : "speaker");
      return next;
    });
    const changeVolume = (val, showOsd = false) => {
      const v = Math.max(0, Math.min(1, Number(val) || 0));
      setVolume(v);
      try { localStorage.setItem(VOL_KEY, String(v)); } catch (e) {}
      const nextMuted = v === 0;
      if (nextMuted !== muted) {
        setMuted(nextMuted);
        try { localStorage.setItem(MUTE_KEY, nextMuted ? "1" : "0"); } catch (e) {}
      }
      if (showOsd) flashOsd(nextMuted ? tr("靜音") : tr("音量 {pct}%", { pct: Math.round(v * 100) }), nextMuted ? "speakerX" : "speaker");
    };
    const changeRate = (val, showOsd = false) => {
      const r = RATES.includes(Number(val)) ? Number(val) : 1;
      setRate(r);
      try { localStorage.setItem(RATE_KEY, String(r)); } catch (e) {}
      if (showOsd) flashOsd(`${r}×`);
    };
    const stepRate = (dir) => {
      const idx = RATES.indexOf(rate);
      const next = RATES[Math.min(RATES.length - 1, Math.max(0, (idx < 0 ? 2 : idx) + dir))];
      if (next !== rate) changeRate(next, true);
      else flashOsd(`${next}×`);
    };

    const buildPlayable = async () => {
      setTranscoding(true);
      try {
        await post(`/api/videos/${vid}/prepare-playback`);
        toast && toast(tr("已開始建立播放版本,完成後重新開啟即可播放(可在影片頁看進度)。"));
        onClose();
      } catch (e) { say(e.message, "warn"); setTranscoding(false); }
    };
    const retryPlayback = () => { setErr(false); setPlaying(false); setBuffering(true); setRetry(n => n + 1); };

    // ---------- 拖曳時間軸 ----------
    const ratioAt = (e, el) => {
      const r = el.getBoundingClientRect();
      return r.width > 0 ? Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) : 0;
    };
    // TimelinePeek 的原生事件比 React 的先跑,所以這裡讀到的 snapRef 就是預覽正顯示的那一刻。
    const trackRef = useRef(null);
    const snapRef = useRef(null);
    const onTrackDown = (e) => {
      if (!(dur > 0)) return;
      const el = e.currentTarget;
      try { el.setPointerCapture(e.pointerId); } catch (x) {}
      const bm = snapRef.current;
      seek(bm ? bm.ts : ratioAt(e, el) * dur);
    };
    const onTrackMove = (e) => {
      const el = e.currentTarget;
      if (!(dur > 0) || !el.hasPointerCapture || !el.hasPointerCapture(e.pointerId)) return;
      const bm = snapRef.current;
      seek(bm ? bm.ts : ratioAt(e, el) * dur);
    };
    const onTrackKey = (e) => {
      if (!(dur > 0)) return;
      if (e.key === "ArrowLeft") { e.preventDefault(); e.stopPropagation(); seek(tRef.current - SEEK_STEP); }
      else if (e.key === "ArrowRight") { e.preventDefault(); e.stopPropagation(); seek(tRef.current + SEEK_STEP); }
      else if (e.key === "Home") { e.preventDefault(); e.stopPropagation(); seek(0); }
      else if (e.key === "End") { e.preventDefault(); e.stopPropagation(); seek(dur); }
      else if (e.key === "PageUp") { e.preventDefault(); e.stopPropagation(); seek(tRef.current + 30); }
      else if (e.key === "PageDown") { e.preventDefault(); e.stopPropagation(); seek(tRef.current - 30); }
    };
    // 時間軸的實際寬度(全螢幕、側欄開關都會變);收藏標記併組要用 px 判斷。
    const [trackW, setTrackW] = useState(0);
    useEffect(() => {
      const el = trackRef.current;
      if (!el) return;
      setTrackW(el.getBoundingClientRect().width);   // RO 的第一次通知要等下一次繪製,先量一次
      if (!window.ResizeObserver) return;
      const ro = new ResizeObserver(() => setTrackW(el.getBoundingClientRect().width));
      ro.observe(el);
      return () => ro.disconnect();
    }, []);

    // ---------- 逐格 ----------
    // 沒有幀率資料;播放時用 requestVideoFrameCallback 量相鄰兩幀的 mediaTime 差,量不到就當 30fps。
    const frameDur = useRef(0);
    useEffect(() => {
      const el = vref.current;
      if (!playing || !el || !el.requestVideoFrameCallback || frameDur.current) return;
      let last = null, n = 0, best = Infinity, handle = 0;
      const cb = (now, meta) => {
        if (last != null) {
          const d = meta.mediaTime - last;
          if (d > 0.004 && d < 0.2) best = Math.min(best, d);
        }
        last = meta.mediaTime;
        if (++n < 40) handle = el.requestVideoFrameCallback(cb);
        else if (isFinite(best)) frameDur.current = best;
      };
      handle = el.requestVideoFrameCallback(cb);
      return () => { if (el.cancelVideoFrameCallback) el.cancelVideoFrameCallback(handle); };
    }, [playing, retry]);
    const oneFrame = () => frameDur.current || 1 / 30;
    const pauseAt = (ts) => {
      const el = vref.current;
      if (el && !el.paused) el.pause();
      seek(ts);
    };
    const stepFrame = (dir, showOsd = false) => {
      pauseAt(tRef.current + dir * oneFrame());
      if (showOsd) flashOsd(dir < 0 ? tr("−1 格") : tr("+1 格"), dir < 0 ? "stepBack" : "stepFwd");
    };

    // ---------- 全螢幕(只有影片欄進去,控制列跟著；播放中靜止自動隱藏控制列) ----------
    const toggleFs = () => {
      if (document.fullscreenElement) { document.exitFullscreen().catch(() => {}); return; }
      const el = colRef.current;
      const videoEl = vref.current;
      // iPhone Safari exposes native video fullscreen even when container
      // fullscreen is unavailable. Keep this call in the button gesture.
      const nativeFullscreen = () => {
        try {
          if (videoEl && typeof videoEl.webkitEnterFullscreen === "function") {
            videoEl.webkitEnterFullscreen();
            return;
          }
        } catch (e) {}
        say(tr("無法開啟全螢幕，請使用橫向觀看"), "warn");
      };
      if (el && el.requestFullscreen && document.fullscreenEnabled !== false) {
        try { Promise.resolve(el.requestFullscreen()).catch(nativeFullscreen); }
        catch (e) { nativeFullscreen(); }
      } else nativeFullscreen();
    };
    const togglePip = async () => {
      setMenu(null);
      const el = vref.current;
      if (!el || !document.pictureInPictureEnabled) return;
      try {
        if (document.pictureInPictureElement) await document.exitPictureInPicture();
        else await el.requestPictureInPicture();
      } catch (e) { say(tr("無法開啟子母畫面"), "warn"); }
    };
    useEffect(() => {
      const onFs = () => setFs(Boolean(colRef.current) && document.fullscreenElement === colRef.current);
      document.addEventListener("fullscreenchange", onFs);
      return () => {
        document.removeEventListener("fullscreenchange", onFs);
        if (colRef.current && document.fullscreenElement === colRef.current) document.exitFullscreen().catch(() => {});
      };
    }, []);
    const pokeFs = useCallback(() => {
      if (!fs) return;
      setFsIdle(false);
      clearTimeout(fsTimerRef.current);
      if (playing && !menu && !shortcutsOpen) {
        fsTimerRef.current = setTimeout(() => { if (alive.current) setFsIdle(true); }, 2400);
      }
    }, [fs, playing, menu, shortcutsOpen]);
    useEffect(() => {
      clearTimeout(fsTimerRef.current);
      if (!fs || !playing || menu || shortcutsOpen) {
        setFsIdle(false);
        return;
      }
      fsTimerRef.current = setTimeout(() => { if (alive.current) setFsIdle(true); }, 2400);
      return () => clearTimeout(fsTimerRef.current);
    }, [fs, playing, menu, shortcutsOpen]);

    // ---------- 暫停處最近的抽樣幀(標記存在這裡;找相似也拿它判斷要不要當場擷取) ----------
    const frameReq = useRef(0);
    useEffect(() => {
      const gen = ++frameReq.current;
      setFrame(null);
      if (!paused) return;
      const at = t;
      const timer = setTimeout(() => {
        api(`/api/videos/${vid}/frames?around=${at}&limit=1`)
          .then(list => {
            if (!alive.current || frameReq.current !== gen) return;
            setFrame(list && list.length ? { ts: list[0].ts, labels: list[0].labels || {} } : false);
          })
          .catch(() => { if (alive.current && frameReq.current === gen) setFrame(false); });
      }, 120);
      return () => {
        clearTimeout(timer);
        if (frameReq.current === gen) ++frameReq.current;
      };
    }, [paused, t, vid]);

    const setLabel = async (tagId, value) => {
      if (!frame) return;
      const ts = frame.ts, key = String(tagId);
      const before = frame.labels;
      const clearing = before[key] === value;
      const next = { ...before };
      if (clearing) delete next[key]; else next[key] = value;
      setFrame(f => f && f.ts === ts ? { ...f, labels: next } : f);
      try {
        if (clearing) await del(`/api/frame-labels/${vid}/${Math.round(ts * 1000)}/${tagId}`);
        else await post("/api/frame-labels", { video_id: vid, ts, tag_id: tagId, value, source: "player" });
      } catch (e) {
        setFrame(f => f && f.ts === ts ? { ...f, labels: before } : f);
        say(e.message, "warn");
      }
    };
    const shownTags = (tags || []).filter(tg => tg.feature_space === "semantic"
      && tg.name.toLowerCase().includes(tagFilter.trim().toLowerCase()));

    // ---------- 章節 ----------
    const loadChapters = useCallback(() => {
      fetchChapters(vid).then(r => { if (alive.current) setChapters(r); });
    }, [vid]);
    useEffect(loadChapters, [loadChapters]);
    const rebuildChapters = async () => {
      setMenu(null);
      setOpenChap(null);
      try {
        const r = await post(`/api/videos/${vid}/chapters`);
        loadChapters();
        say(r && r.total ? tr("已重算章節 · {n} 個", { n: r.total }) : tr("這支影片推導不出章節"), r && r.total ? "ok" : "warn");
      } catch (e) { say(e.message, "warn"); }
    };
    const chapterItems = spanChapters(chapters && chapters.items, dur);

    // ---------- 時間軸預覽:這支影片所有已索引的時間點,開啟時拿一次 ----------
    const [moments, setMoments] = useState(undefined);
    useEffect(() => {
      api(`/api/videos/${vid}/moments`)
        .then(r => { if (alive.current) setMoments(((r && r.items) || []).map(it => it.ts)); })
        .catch(() => { if (alive.current) setMoments(null); });
    }, [vid]);

    const segs = video.segments || [];
    const curChapter = chapterItems.findIndex((c, i) =>
      t >= c.s && (t < c.e || (i === chapterItems.length - 1 && t <= c.e)));
    const hitIn = (c) => segs.filter(g => g.start >= c.s && g.start < c.e).sort((a, b) => a.start - b.start);
    const hitChapters = new Set(chapterItems.map((c, i) => hitIn(c).length ? i : -1).filter(i => i >= 0));
    // 點一章:跳過去(有搜尋命中就跳到第一個命中)並攤開;再點攤開中的那章就收起,不跳。
    const pickChapter = (i) => {
      if (openChap === i) { setOpenChap(null); return; }
      const c = chapterItems[i];
      const hit = hitIn(c)[0];
      seek(hit ? hit.start : c.s);
      setOpenChap(i);
    };
    const toolsOpen = panel === "chap" || panel === "bm" || panel === "tag";
    const closePanel = () => {
      if (document.activeElement?.closest("#vp-panel")) {
        cardRef.current?.querySelector('button[aria-controls="vp-panel"][aria-pressed="true"]')
          ?.focus({ preventScroll: true });
      }
      setPanel(null);
    };
    const openTab = (tab) => {
      setMenu(null);
      setShortcutsOpen(false);
      if (panel === tab) { closePanel(); return; }
      if (tab === "chap" && panel !== "chap" && openChap == null && curChapter >= 0) setOpenChap(curChapter);
      if (tab === "sim" && vref.current && !vref.current.paused) { vref.current.pause(); sync(); }
      setPanel(tab);
    };

    // ---------- 相簿與最愛 ----------
    const loadCollections = useCallback(() => {
      post("/api/collections/membership", { image_ids: [], video_ids: [vid] })
        .then(data => { if (alive.current) setCollections(data.collections || []); }).catch(() => {});
    }, [vid]);
    useEffect(loadCollections, [loadCollections]);
    const addTo = (cid) => post(`/api/collections/${cid}/add`, {
      image_ids: [], videos: [{ video_id: vid, evidence_ts: tRef.current, evidence_source: "player" }],
    });
    const removeFrom = (cid) => post(`/api/collections/${cid}/remove`, { image_ids: [], video_ids: [vid] });
    const favCol = collections.find(c => c.name === FAVORITES);
    const fav = Boolean(favCol && favCol.all_selected);
    const toggleFav = async () => {
      try {
        if (fav) {
          await removeFrom(favCol.id);
          say(tr("已從最愛移除"), "ok", { icon: "heart" });
        } else {
          let id = favCol && favCol.id;
          if (id == null) id = (await post("/api/collections", { name: FAVORITES })).id;
          await addTo(id);
          say(tr("整支影片已加入最愛"), "ok", { icon: "heart", fill: true });
        }
      } catch (e) { say(e.message, "warn"); }
      loadCollections();
    };
    const toggleAlbum = async (c) => {
      try {
        if (c.all_selected) {
          await removeFrom(c.id);
          say(tr("已從相簿「{name}」移除", { name: c.name }));
        } else {
          await addTo(c.id);
          say(tr("已加入相簿「{name}」", { name: c.name }));
        }
      } catch (e) { say(e.message, "warn"); }
      loadCollections();
    };
    const newAlbum = async () => {
      setMenu(null);
      const name = await window.v2Prompt({ title: tr("新相簿"), message: tr("請輸入新相簿名稱："), confirmLabel: tr("建立並加入") });
      if (!name || !name.trim()) return;
      try {
        const r = await post("/api/collections", { name: name.trim() });
        await addTo(r.id);
        say(tr("已加入相簿「{name}」", { name: name.trim() }));
      } catch (e) { say(e.message, "warn"); }
      loadCollections();
    };

    // ---------- 更多 ----------
    const reveal = async () => {
      setMenu(null);
      try { await post(`/api/videos/${vid}/reveal`); } catch (e) { say(e.message, "warn"); }
    };
    const copyPath = async () => {
      const copied = await copyViewerPath(fileInfo.path, cardRef.current);
      say(copied ? tr("已複製檔案路徑") : tr("無法複製檔案路徑"), copied ? "ok" : "warn");
    };
    // 影片跟照片走同一個回收桶:原檔搬到 data/trash/,30 天內都還原得回去。
    const trashVideo = async () => {
      setMenu(null);
      if (!await window.v2Confirm({ title: tr("移到回收桶"), message: tr("把「{name}」移到回收桶？（30 天內可以還原）", { name: video.name }), confirmLabel: tr("移到回收桶"), danger: true })) return;
      try {
        const result = await post("/api/trash", { video_ids: [vid], include_undo: true });
        if (result.failed && result.failed.length) { say(tr("移除失敗:{error}", { error: result.failed[0].error }), "warn"); return; }
        onTrashed && onTrashed(vid);
        toast?.(trashSummary(result.trashed_videos.length), result.undo_items);
        onClose();
      } catch (e) { say(e.message, "warn"); }
    };

    // ---------- 找相似:對準暫停的這一刻 ----------
    const findSimilar = () => {
      if (replayBlocked) { say(tr("原檔已更新，請重新確認這個時刻"), "warn"); return; }
      if (!onSimilarFrame) return;
      if (vref.current && !vref.current.paused) { vref.current.pause(); sync(); }
      const cur = tRef.current;
      const near = frame && Math.abs(frame.ts - cur) <= NEAR_INDEXED;
      // 無法播放時沒有畫面可以擷取 → 交給後端挑最近的抽樣幀。
      const live = !err && !near;
      toast && toast(tr("搜尋 {time} 的相似畫面", { time: fmt(cur) }));
      onSimilarFrame(vid, near ? frame.ts : cur, live, video);
    };
    // 收藏幀是精確的一刻:一律當場擷取那一幀(live),不退回最近的抽樣幀。
    const similarAtMoment = (item) => {
      if (item.stale || replayBlocked) { say(tr("原檔已更新，請重新確認這個時刻"), "warn"); return; }
      if (!onSimilarFrame) return;
      toast && toast(tr("搜尋 {time} 的相似畫面", { time: fmt(item.ts) }));
      onSimilarFrame(vid, item.ts, true, video);
    };

    // ---------- 收藏幀(時刻收藏):跟著原檔,不因重新抽樣而消失,也不影響相簿 ----------
    const loadBookmarks = useCallback(async () => {
      try {
        const result = await api(`/api/videos/${vid}/bookmarks`);
        bookmarkCache.set(vid, Promise.resolve(liveSorted(result.items)));
        const newest = liveSorted(result.items).sort((a, b) =>
          String(b.created_at).localeCompare(String(a.created_at)) || b.id - a.id)[0];
        window.dispatchEvent(new CustomEvent("lis:video-cover-changed", {
          detail: { videoId: vid, coverTs: newest ? newest.ts : null },
        }));
        if (alive.current) {
          setBookmarks(result.items || []); setBookmarkError("");
          if (bookmarkSource.current === null) bookmarkSource.current = result.source_signature;
        }
      } catch (e) { if (alive.current) setBookmarkError(e.message); }
    }, [vid]);
    useEffect(() => { loadBookmarks(); }, [loadBookmarks]);
    // 原檔變了的收藏時間不可信:不畫實心標記、不吸、不能跳(清單裡同樣停用)。
    const liveBookmarks = bookmarks.filter(b => !b.stale).sort((a, b) => a.ts - b.ts);
    const hereBm = liveBookmarks.length ? liveBookmarks[nearestIndex(liveBookmarks.map(b => b.ts), t)] : null;
    const hereId = hereBm && Math.abs(hereBm.ts - t) <= BM_HERE ? hereBm.id : null;
    // 新收藏或按「命名」:打開收藏幀分頁,游標放進那一列的名稱欄。
    const focusName = (id) => {
      setPanel("bm");
      setTimeout(() => {
        const el = cardRef.current && cardRef.current.querySelector(`[data-bm="${id}"]`);
        if (el) el.focus();
      }, 60);
    };
    const saveBookmark = async () => {
      if (bookmarkBusy) return;
      if (hereId != null) { focusName(hereId); return; }
      setBookmarkBusy(true);
      try {
        const result = await post(`/api/videos/${vid}/bookmarks`, {
          ts: tRef.current, source_signature: bookmarkSource.current,
        });
        await loadBookmarks();
        say(tr("已收藏 {time}", { time: `${fmt(Math.floor(result.ts))}.${Math.floor((result.ts % 1) * 10 + 1e-6)}` }), "ok",
            { icon: "bookmark", fill: true, mark: true, actionLabel: tr("命名"), action: () => focusName(result.id) });
      } catch (e) { say(e.message, "warn"); }
      finally { if (alive.current) setBookmarkBusy(false); }
    };
    // 名稱就地編輯:離開欄位(或按 Enter)才存;Esc 放棄。
    const commitLabel = async (item) => {
      const text = drafts[item.id];
      setDrafts(d => { const n = { ...d }; delete n[item.id]; return n; });
      if (text == null || text.trim() === (item.label || "")) return;
      const label = text.trim();
      setBookmarkBusy(true);
      setBookmarks(list => list.map(b => b.id === item.id ? { ...b, label } : b));
      try {
        const fresh = await patch(`/api/videos/${vid}/bookmarks/${item.id}`, { label, revision: item.revision });
        if (alive.current) setBookmarks(list => list.map(b => b.id === item.id ? { ...b, ...fresh } : b));
        bookmarkCache.delete(vid);
      } catch (e) { say(e.message, "warn"); loadBookmarks(); }
      finally { if (alive.current) setBookmarkBusy(false); }
    };
    // 移除不先問;toast 給「復原」(原檔沒變的才復原得回來)。
    const removeBookmark = async (item) => {
      if (bookmarkBusy) return;
      setBookmarkBusy(true);
      try {
        const removed = await del(`/api/videos/${vid}/bookmarks/${item.id}`);
        await loadBookmarks();
        const restore = item.stale ? null : async () => {
          try {
            await post(`/api/videos/${vid}/bookmarks/restore`, { token: removed.undo_token });
            loadBookmarks();
          } catch (e) { say(e.message, "warn"); }
        };
        say(tr("已移除 {time} 的收藏", { time: fmtBm(item, bookmarks) }), "ok",
            restore ? { icon: "trash", actionLabel: tr("復原"), action: restore } : { icon: "trash" });
      } catch (e) { say(e.message, "warn"); }
      finally { if (alive.current) setBookmarkBusy(false); }
    };
    const updateMoment = async (item, fields) => {
      if (bookmarkBusy) return;
      setBookmarkBusy(true);
      try {
        await patch(`/api/videos/${vid}/bookmarks/${item.id}`, {
          ...fields, revision: item.revision, source_signature: bookmarkSource.current,
        });
        bookmarkCache.delete(vid); await loadBookmarks(); setClipEditor(null);
        return true;
      } catch (e) { say(e.message, "warn"); await loadBookmarks(); return false; }
      finally { if (alive.current) setBookmarkBusy(false); }
    };
    const openClipEditor = (item) => setClipEditor({ item,
      start: (item.start_ms ?? Math.max(0, item.ts_ms - 3000)) / 1000,
      end: (item.end_ms ?? Math.min(dur * 1000, item.ts_ms + 7000)) / 1000 });
    const replayMoment = async (item, mode) => {
      try {
        const result = await api(`/api/videos/${vid}/bookmarks`);
        const fresh = (result.items || []).find(b => b.id === item.id);
        if (!fresh || fresh.stale) throw new Error(tr("原檔或收藏已失效，停止自動定位"));
        beginReplay(fresh, mode);
      } catch (e) { say(e.message, "warn"); loadBookmarks(); }
    };
    // 收藏通常沒幾張,開啟時就把精確縮圖抓好,滑到時間軸上馬上看得到。一張一張抓:
    // 每張都是一次 ffmpeg,一口氣丟出去會佔滿瀏覽器的連線,連影片串流都要排隊。
    useEffect(() => {
      let live = true;
      (async () => {
        for (const b of bookmarks.slice(0, 60)) {
          if (!live) return;
          if (!b.stale) await thumbCache.get(vid, b.ts, true);
        }
      })();
      return () => { live = false; };
    }, [vid, bookmarks.map(b => b.id).join(",")]);   // 只看有哪幾張;微調中的縮圖由清單自己節流
    // [ / ]:上一個/下一個。往前要多讓一點,剛跳到某張(或正在播)時按 [ 才會到前一張。
    const jumpBookmark = (dir) => {
      const cur = tRef.current;
      const hit = dir < 0
        ? [...liveBookmarks].reverse().find(b => b.ts < cur - 0.3)
        : liveBookmarks.find(b => b.ts > cur + 0.05);
      if (hit) pauseAt(hit.ts);
      else say(liveBookmarks.length ? (dir < 0 ? tr("前面沒有收藏幀了") : tr("後面沒有收藏幀了"))
        : tr("這支影片還沒有收藏幀"), "ok", { icon: "info" });
    };
    // 按下收藏時多半已經慢了半拍:逐格挪動。畫面先動、清單先改,連按停下來才存。
    const nudgeTimers = useRef({});
    const nudgePending = useRef({});
    useEffect(() => () => Object.values(nudgeTimers.current).forEach(clearTimeout), []);
    const nudgeBookmark = (item, dir) => {
      if (bookmarkBusy || item.stale) return;
      const max = dur > 0 ? dur : Infinity;
      const base = nudgePending.current[item.id] ? nudgePending.current[item.id].ts : item.ts;
      const next = Math.round(Math.min(max, Math.max(0, base + dir * oneFrame())) * 1000) / 1000;
      if (next === base) return;
      const revision = nudgePending.current[item.id] ? nudgePending.current[item.id].revision : item.revision;
      nudgePending.current[item.id] = { ts: next, revision };
      setNudgingId(item.id);
      setBookmarks(list => list.map(b => b.id === item.id ? { ...b, ts: next, ts_ms: Math.round(next * 1000) } : b));
      pauseAt(next);
      clearTimeout(nudgeTimers.current[item.id]);
      nudgeTimers.current[item.id] = setTimeout(async () => {
        const pending = nudgePending.current[item.id];
        delete nudgeTimers.current[item.id];
        delete nudgePending.current[item.id];
        if (!pending || !alive.current) return;
        setBookmarkBusy(true);
        try {
          await patch(`/api/videos/${vid}/bookmarks/${item.id}`, {
            ts: pending.ts, revision: pending.revision, source_signature: bookmarkSource.current,
          });
          bookmarkCache.delete(vid);
          await loadBookmarks();
        } catch (e) {
          say(e.message, "warn");
          await loadBookmarks();
        } finally {
          if (alive.current) {
            setBookmarkBusy(false);
            setNudgingId(cur => cur === item.id ? null : cur);
          }
        }
      }, 380);
    };
    const stopClip = () => {
      clipRef.current = null;
      setClipState(null);
      if (vref.current && !vref.current.paused) vref.current.pause();
    };
    const previewClipRange = (start, end, id) => {
      const el = vref.current;
      if (!el || replayBlocked || !(end > start)) return;
      el.pause();
      el.currentTime = start; tRef.current = start; setT(start);
      clipRef.current = { id, revision: null, start, end, mode: "once", validating: false };
      setClipState(clipRef.current);
      el.play().catch(() => {});
    };
    useEffect(() => {
      if (panel !== "bm" || hereId == null || !bmListRef.current) return;
      const row = bmListRef.current.querySelector(`[data-bm-row="${hereId}"]`);
      if (row && row.scrollIntoView) row.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }, [panel, hereId]);
    // 「所有收藏幀」:側欄的時刻收藏頁(App 聽 popstate 換頁)。
    const openAllMoments = (e) => {
      e.preventDefault();
      try { window.history.pushState({ view: "moments" }, "", "#moments"); } catch (x) {}
      window.dispatchEvent(new PopStateEvent("popstate", { state: { view: "moments" } }));
      onClose();
    };

    // ---------- 組合搜尋:每一軸一個參考,參考就是 composition.js 的全域槽 ----------
    useEffect(() => {
      const onChange = () => setSlots(readSlots());
      window.addEventListener("lis:composition", onChange);
      return () => window.removeEventListener("lis:composition", onChange);
    }, []);
    const compCount = Object.keys(slots).length;
    const addRef = async (axis) => {
      if (replayBlocked) { say(tr("原檔已更新，請重新確認這個時刻"), "warn"); return; }
      if (!window.compositionAddFrame) return;
      if (vref.current && !vref.current.paused) { vref.current.pause(); sync(); }
      const at = tRef.current;
      setMenu(null);
      setPending(p => ({ ...p, [axis.k]: true }));
      say(tr("{axis} · {time} 已加入組合", { axis: axis.name, time: fmt(at) }), "ok", { icon: "stackPlus" });
      let rt = null;
      try { rt = await window.compositionAddFrame(axis.k, vid, at); } catch (e) {}
      if (!alive.current) return;
      setPending(p => { const n = { ...p }; delete n[axis.k]; return n; });
      if (rt && rt.status === "needs_subject") {
        say(tr("{axis} · 畫面裡有好幾位,到「更多條件 › 圖片相似」點一位", { axis: axis.name }), "warn");
      } else if (rt && (rt.status === "unusable" || rt.status === "stale")) {
        say(`${axis.name} · ${rt.message || tr("這一幀用不了")}`, "warn");
      }
    };
    const runComp = () => {
      setMenu(null);
      if (window.compositionSetApplied) window.compositionSetApplied(true);
      toast && toast(tr("以 {n} 個條件組合搜尋", { n: compCount }));
      // 圖庫開著就由圖庫接手(清掉以圖找圖等互斥條件);在別頁則由 App 跳回圖庫。
      window.dispatchEvent(new Event("lis:composition-run"));
      onClose();
    };
    const refBadge = (k) => {
      const s = slots[k];
      if (!s || !s.ref) return null;
      const cls = "at" + (pending[k] ? " pending" : "");
      if (s.ref.kind === "frame" && Number(s.ref.video_id) === Number(vid)) {
        return html`<span class=${cls}>${fmt(s.ref.ts)}</span>`;
      }
      // 別處放進來的參考:小縮圖,一眼看得出不是這支影片。
      const src = s.ref.kind === "frame" ? videoThumbUrl(s.ref.video_id, s.ref.ts) : imageThumbUrl(s.ref.image_id, {});
      return html`<img class="ref-thumb" src=${src} alt="" />`;
    };

    // ---------- 鍵盤 ----------
    // capture + stopPropagation:播放器開著時,底下頁面的方向鍵/空白鍵處理不能跟著動。
    const dismiss = (e, input = null) => {
      e.preventDefault();
      e.stopPropagation();
      if (shortcutsOpen) setShortcutsOpen(false);
      else if (menu) setMenu(null);
      else if (input) input.blur();
      else if (panel) closePanel();
      else onClose();
    };
    const keyRef = useRef(null);
    keyRef.current = (e) => {
      const target = e.target || {};
      const tag = target.tagName;
      const typing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || target.isContentEditable;
      if (e.key === "Escape") {
        // The name field owns Escape: cancel its draft before any blur/save.
        if (typing && target.hasAttribute("data-bm")) return;
        if (document.fullscreenElement === colRef.current) return;
        dismiss(e, typing ? target : null);
        return;
      }
      const k = e.key.toLowerCase();
      if ((e.ctrlKey || e.metaKey) && k === "k") { e.preventDefault(); e.stopPropagation(); return; }
      if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
      pokeFs();
      if (e.key === "?" || (e.shiftKey && e.key === "/")) {
        e.preventDefault(); e.stopPropagation(); setMenu(null); setShortcutsOpen(v => !v);
      } else if (e.key === " " || e.key === "Spacebar" || k === "k") {
        if (k !== "k" && target.closest("button, a[href], summary")) return;
        e.preventDefault(); e.stopPropagation(); togglePlay();
      } else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault(); e.stopPropagation();
        const delta = e.key === "ArrowLeft" ? -SEEK_STEP : SEEK_STEP;
        seek(tRef.current + delta);
        flashOsd(delta < 0 ? tr("−{s} 秒", { s: SEEK_STEP }) : tr("+{s} 秒", { s: SEEK_STEP }));
      } else if (k === "j" || k === "l") {
        e.preventDefault(); e.stopPropagation();
        const delta = k === "j" ? -10 : 10;
        seek(tRef.current + delta);
        flashOsd(delta < 0 ? tr("−{s} 秒", { s: 10 }) : tr("+{s} 秒", { s: 10 }));
      } else if ((e.key === "ArrowUp" || e.key === "ArrowDown") && !err) {
        e.preventDefault(); e.stopPropagation();
        const cur = muted ? 0 : volume;
        const next = Math.round((cur + (e.key === "ArrowUp" ? 0.05 : -0.05)) * 100) / 100;
        changeVolume(next, true);
      } else if (k === "m") {
        e.stopPropagation(); toggleMute(true);
      } else if (k === "f") {
        e.preventDefault(); e.stopPropagation(); toggleFs();
      } else if (k === "c") {
        e.stopPropagation(); openTab("chap");
      } else if (k === "i" && !fs) {
        e.stopPropagation(); openTab("info");
      } else if (k === "s" && !fs && (onSimilarFrame || window.compositionAddFrame) && !replayBlocked) {
        e.stopPropagation(); openTab("sim");
      } else if (k === "b") {
        e.stopPropagation(); saveBookmark();
      } else if (e.key === "[" || e.key === "]") {
        e.preventDefault(); e.stopPropagation(); jumpBookmark(e.key === "[" ? -1 : 1);
      } else if (e.key === "<" || e.key === ">") {
        e.preventDefault(); e.stopPropagation(); stepRate(e.key === "<" ? -1 : 1);
      } else if ((e.key === "," || e.key === ".") && !err) {
        e.preventDefault(); e.stopPropagation(); stepFrame(e.key === "," ? -1 : 1, true);
      } else if (e.key >= "0" && e.key <= "9" && !e.shiftKey && dur > 0) {
        e.preventDefault(); e.stopPropagation();
        const frac = Number(e.key) / 10;
        const targetTs = dur * frac;
        seek(targetTs);
        flashOsd(`${Math.round(frac * 100)}% · ${fmt(targetTs)}`);
      } else if (e.key === "Enter" && paused && tag !== "BUTTON" && tag !== "A") {
        e.preventDefault(); e.stopPropagation(); findSimilar();
      }
    };
    useEffect(() => {
      const h = (e) => { if (!inOtherDialog(e)) keyRef.current(e); };
      window.addEventListener("keydown", h, true);
      return () => window.removeEventListener("keydown", h, true);
    }, []);
    const volWrapRef = useRef(null), volWheelRef = useRef(null);
    volWheelRef.current = (e) => {
      if (err) return;
      e.preventDefault();
      const cur = muted ? 0 : volume;
      changeVolume(Math.round((cur + (e.deltaY < 0 ? 0.05 : -0.05)) * 100) / 100, true);
    };
    useEffect(() => {
      const el = volWrapRef.current;
      if (!el) return;
      const h = (e) => volWheelRef.current && volWheelRef.current(e);
      el.addEventListener("wheel", h, { passive: false });
      return () => el.removeEventListener("wheel", h);
    }, []);

    // ---------- 畫面 ----------
    const pct = (v) => dur > 0 ? `${Math.min(100, Math.max(0, (100 * v) / dur))}%` : "0%";
    const date = window.v2ItemDate ? window.v2ItemDate(video) : null;
    const [width, height] = video.width > 0 && video.height > 0 ? [video.width, video.height] : (playbackSize || []);
    const resLabel = width && height ? `${width} × ${height}` : "";
    const meta = [dur > 0 ? fmt(dur) : "", resLabel, ymd(date)].filter(Boolean).join(" · ");
    const aspectRatio = width && height ? width / height : 16 / 9;
    const ib = (extra = "") => `vp-ib${extra ? " " + extra : ""}`;
    const tabs = [
      ["chap", tr("章節"), chapters ? chapterItems.length : null],
      ["bm", tr("收藏幀"), bookmarks.length],
      ["tag", tr("標記"), null],
    ];
    const footHint = {
      bm: tr("B 收藏 · [ ] 上一個／下一個 · , . 逐格"),
      chap: tr("C 開關章節 · 點畫面跳到那一刻"),
      tag: tr("是／不是／不確定 會用來訓練標籤"),
    }[panel] || "";
    const sortedBms = bookmarks.slice().sort((a, b) => a.ts - b.ts);
    const bmClipCount = sortedBms.filter(b => b.kind === "clip" && b.start_ms != null && b.end_ms > b.start_ms).length;
    const bmRecCount = sortedBms.filter(b => b.use_for_recommendation).length;
    const bmQuery = bmSearch.trim().toLowerCase();
    const filteredBms = sortedBms.filter(item => {
      const itemClip = item.kind === "clip" && item.start_ms != null && item.end_ms > item.start_ms;
      if (bmFilter === "clip" && !itemClip) return false;
      if (bmFilter === "rec" && !item.use_for_recommendation) return false;
      if (bmQuery) {
        const hay = `${item.label || ""} ${fmtBm(item, bookmarks)}`.toLowerCase();
        if (!hay.includes(bmQuery)) return false;
      }
      return true;
    });
    const albums = collections.filter(c => c.name !== FAVORITES);
    const joinedAlbums = albums.filter(c => c.all_selected);
    const downloadHref = `/api/video-file/${vid}`;
    const fileExt = video.name.includes(".") ? video.name.split(".").pop().toUpperCase().slice(0, 6) : "";
    const path = fileInfo?.path || video.path;
    const canSearch = Boolean(onSimilarFrame || window.compositionAddFrame);
    const indexSummary = moments === undefined ? tr("載入中…")
      : moments === null ? tr("載入失敗")
      : moments.length ? tr("已建立索引") : tr("尚未索引");
    const activeRange = (() => {
      if (clipEditor) {
        const s = Number(clipEditor.start), e = Number(clipEditor.end);
        if (Number.isFinite(s) && Number.isFinite(e) && e > s) return { start: s, end: e, editing: true };
      }
      if (clipState && clipState.end > clipState.start) return { start: clipState.start, end: clipState.end, editing: false };
      return null;
    })();
    const canPip = typeof document !== "undefined" && Boolean(document.pictureInPictureEnabled);
    const shortcutList = [
      [tr("空白鍵 / K"), tr("播放 / 暫停")],
      ["← / →", tr("倒轉 / 快轉 5 秒")],
      ["J / L", tr("倒轉 / 快轉 10 秒")],
      [", / .", tr("往前 / 往後逐格")],
      ["↑ / ↓ · M", tr("調整音量 / 靜音")],
      ["< / >", tr("調整播放速度")],
      ["0 – 9", tr("跳至 0% – 90% 位置")],
      ["B · [ / ]", tr("收藏這一幀 / 上下收藏")],
      ["C", tr("開關章節側欄")],
      ["I", tr("資訊")],
      ...(canSearch ? [["S", tr("找相似")]] : []),
      [tr("F / 雙擊"), tr("全螢幕")],
      ["Enter", tr("暫停時以目前畫面找相似")],
    ];

    return html`
      <dialog class="modal-backdrop v2-detail video-modal-backdrop vp-card" ref=${cardRef}
              aria-modal="true" aria-label=${video.name} onWheel=${(e) => e.stopPropagation()}
              onCancel=${dismiss}>
          <${ViewerHeader} name=${video.name} path=${path} meta=${meta} onClose=${onClose}
            similar=${canSearch ? html`
              <button type="button" class=${"vw-sim-btn" + (panel === "sim" ? " on" : "")}
                      aria-label=${tr("找相似")} aria-controls=${panel === "sim" ? "vp-panel" : undefined}
                      aria-pressed=${panel === "sim"} disabled=${replayBlocked}
                      title=${tr("找相似 (S)")} onClick=${() => openTab("sim")}>
                <${IconSearch} size=${15} /><span>${tr("找相似")}</span>
              </button>` : null}
            album=${{ open: menu === "album",
              onToggle: () => { setShortcutsOpen(false); setMenu(m => m === "album" ? null : "album"); },
              onClose: () => setMenu(null), collections: albums, onPick: toggleAlbum, onCreate: newAlbum }}
            favorite=${{ active: fav, label: fav ? tr("取消最愛") : tr("標為最愛"),
              title: fav ? tr("從最愛移除（整支影片）") : tr("把整支影片加入最愛"), toggle: toggleFav }}
            downloadHref=${downloadHref} onTrash=${trashVideo}
            view=${{ active: fs, label: tr("全螢幕"), title: tr("全螢幕 (F)"), toggle: toggleFs }}
            info=${{ active: panel === "info", controls: "vp-panel", toggle: () => openTab("info") }}
            more=${html`
              <div class="vw-album vp-more">
                <button type="button" class=${"vw-ibtn" + (menu === "more" ? " on" : "")}
                        aria-label=${tr("更多")} title=${tr("更多")} aria-haspopup="menu" aria-expanded=${menu === "more"}
                        onClick=${() => { setShortcutsOpen(false); setMenu(m => m === "more" ? null : "more"); }}>
                  <${Ico} name="dots" />
                </button>
                ${menu === "more" ? html`
                  <div class="vw-pop-mask" onClick=${() => setMenu(null)}></div>
                  <div class="vw-pop" role="menu" aria-label=${tr("更多")}>
                    <a class="vw-pop-item vp-mobile-action" role="menuitem" href=${downloadHref} download=${video.name}
                       onClick=${() => setMenu(null)}><${Icon} name="download" size=${15} />${tr("下載影片")}</a>
                    ${canPip && !err ? html`
                      <button type="button" class="vw-pop-item" role="menuitem" onClick=${togglePip}>
                        <${Ico} name="pip" size=${15} />${tr("子母畫面")}
                      </button>` : null}
                    <button type="button" class="vw-pop-item" role="menuitem" onClick=${reveal}>
                      <${Ico} name="folderOpen" size=${15} />${tr("在檔案總管顯示")}
                    </button>
                    <button type="button" class="vw-pop-item" role="menuitem" onClick=${rebuildChapters}>
                      <${Ico} name="film" size=${15} />${tr("重算章節")}
                    </button>
                    <button type="button" class="vw-pop-item" role="menuitem" onClick=${() => { setMenu(null); setShortcutsOpen(true); }}>
                      <${Ico} name="keyboard" size=${15} />${tr("快捷鍵")}
                    </button>
                    <button type="button" class="vw-pop-item vp-mobile-action" role="menuitem" onClick=${trashVideo}>
                      <${Icon} name="trash" size=${15} />${tr("移到回收桶")}
                    </button>
                  </div>` : null}
              </div>`} />

          <div class="vp-body">
            <div class=${"vp-col" + (fs ? " is-fs" : "") + (fsIdle ? " fs-idle" : "")} ref=${colRef}
                 onPointerMove=${pokeFs} onPointerDown=${pokeFs}>
              <div class="vp-stage" onClick=${onStageClick} onDoubleClick=${onStageDoubleClick}>
                <div class="vp-frame" style=${{ "--vp-ar": aspectRatio.toFixed(4) }}>
                  ${!err ? html`
                    <video key=${retry} ref=${vref} src=${`/api/video-file/${vid}?attempt=${retry}`}
                           autoPlay=${!bookmarkId && !startPaused && replayReady} playsInline preload="metadata" muted=${muted} aria-label=${video.name}
                           onLoadStart=${() => setBuffering(true)} onWaiting=${() => setBuffering(true)} onStalled=${() => setBuffering(true)}
                           onCanPlay=${() => { setBuffering(false); syncBuffered(); }}
                           onLoadedMetadata=${() => { onMeta(); syncBuffered(); }}
                           onProgress=${syncBuffered}
                           onError=${() => { setBuffering(false); setErr(true); setPlaying(false); }}
                           onPlaying=${() => { setBuffering(false); setPlaying(true); }}
                           onPlay=${() => setPlaying(true)} onPause=${() => { setPlaying(false); sync(); }}
                           onEnded=${() => { checkClipEnd(); if (!clipRef.current) setPlaying(false); sync(); }}
                           onTimeUpdate=${() => { checkClipEnd(); sync(); syncBuffered(); }} onSeeked=${sync} />` : null}
                  ${buffering && !err ? html`
                    <div class="vp-buffering" role="status" aria-label=${tr("影片載入中")}><span class="vp-spinner"></span></div>` : null}
                  ${paused && !err && !buffering ? html`
                    <div class="vp-paused">
                      <button type="button" class="vp-bigplay" aria-label=${tr("播放")}
                              onClick=${(e) => { e.stopPropagation(); clearTimeout(clickTimerRef.current); togglePlay(); }}>
                        <${Ico} name="play" size=${24} />
                      </button>
                    </div>` : null}
                </div>
                ${osd ? html`
                  <div key=${osd.key} class="vp-osd" aria-hidden="true">
                    ${osd.icon ? html`<${Ico} name=${osd.icon} size=${16} />` : null}
                    <span>${osd.text}</span>
                  </div>` : null}
                ${shortcutsOpen ? html`
                  <div class="vp-shortcuts-pop" role="dialog" aria-label=${tr("快捷鍵")} onClick=${(e) => e.stopPropagation()}>
                    <div class="vp-shortcuts-head">
                      <span>${tr("快捷鍵")}</span>
                      <button type="button" class="vp-ib vp-side-x" aria-label=${tr("關閉")} onClick=${() => setShortcutsOpen(false)}>
                        <${Ico} name="x" size=${13} />
                      </button>
                    </div>
                    <div class="vp-shortcuts-list">
                      ${shortcutList.map(([k, desc]) => html`
                        <div class="vp-shortcut-row" key=${k}>
                          <kbd>${k}</kbd>
                          <span>${desc}</span>
                        </div>`)}
                    </div>
                  </div>` : null}
                ${err ? html`
                  <div class="vp-error" onClick=${(e) => e.stopPropagation()}>
                    <span class="vp-error-title">${tr("無法播放這個檔案")}</span>
                    <div class="vp-error-acts">
                      <button type="button" class="vp-ob accent" disabled=${transcoding} onClick=${buildPlayable}>${tr("轉成可播放格式")}</button>
                      <button type="button" class="vp-ob" onClick=${retryPlayback}>${tr("重試")}</button>
                    </div>
                  </div>` : null}
              </div>

              <div class="vp-bar">
                ${bookmarkError ? html`<div role="alert" class="vp-none">${bookmarkError}</div>` : null}
                ${clipState ? html`
                  <div class="vp-clip-status" role="status">
                    <span class="vp-clip-status-dot"></span>
                    <${Ico} name=${clipState.mode === "loop" ? "repeat" : "play"} size=${13} />
                    <span>${clipState.mode === "loop" ? tr("循環此段") : tr("播放此段一次")}</span>
                    <span class="vp-clip-status-time">${fmt(clipState.start)} – ${fmt(clipState.end)}</span>
                    <span class="vp-spacer"></span>
                    <button type="button" class="vp-clip-stop" onClick=${() => { clipRef.current = null; setClipState(null); vref.current?.pause(); }}>${tr("停止片段")}</button>
                  </div>` : null}
                <div class=${"vp-track" + (dur > 0 ? "" : " off")} ref=${trackRef}
                     tabIndex=${dur > 0 ? 0 : -1} onKeyDown=${onTrackKey}
                     onPointerDown=${onTrackDown} onPointerMove=${onTrackMove}
                     role="slider" aria-label=${tr("播放位置")} aria-valuemin="0" aria-valuemax=${Math.round(dur)}
                     aria-valuenow=${Math.round(t)} aria-valuetext=${fmt(t)}>
                  <div class="vp-rail">
                    ${chapterItems.length ? chapterItems.map(c => html`
                      <div key=${c.idx} class="vp-chap"
                           style=${{ left: `calc(${pct(c.s)} + 1px)`, width: `calc(${pct(c.e - c.s)} - 2px)` }}></div>`)
                    : html`<div class="vp-rail-base"></div>`}
                    ${bufferedEnd > 0 && dur > 0 ? html`
                      <div class="vp-buf" style=${{ width: pct(bufferedEnd) }}></div>` : null}
                    <div class="vp-prog" ref=${fillRef} style=${{ width: pct(t) }}></div>
                    ${activeRange && dur > 0 ? html`
                      <div class=${"vp-clip-range" + (activeRange.editing ? " editing" : "")}
                           style=${{ left: pct(activeRange.start), width: `max(4px, ${pct(activeRange.end - activeRange.start)})` }}></div>` : null}
                    ${segs.map((g, i) => html`
                      <div key=${i} class="vp-hit" title=${`${fmt(g.start)} · ${Math.round((g.score || 0) * 100)}%`}
                           style=${{ left: pct(g.start), width: dur > 0 ? `max(3px, ${pct(g.end - g.start)})` : 0 }}></div>`)}
                    ${bookmarks.filter(b => b.stale).map(b => html`
                      <div key=${b.id} class="vp-bm stale" style=${{ left: pct(b.ts) }}><span></span></div>`)}
                    ${liveBookmarks.map(b => html`
                      <div key=${b.id} class=${"vp-bm" + (b.id === hereId ? " here" : "")} style=${{ left: pct(b.ts) }}><span></span></div>`)}
                    ${bookmarkZones(liveBookmarks, dur, trackW).filter(z => z.ids.length > 1).map(z => html`
                      <span key=${liveBookmarks[z.ids[0]].id} class="vp-bm-n"
                            style=${{ left: pct((liveBookmarks[z.ids[0]].ts + liveBookmarks[z.ids[z.ids.length - 1]].ts) / 2) }}>
                        ${z.ids.length}</span>`)}
                    <div class="vp-head-mark" ref=${headRef} style=${{ left: pct(t) }}></div>
                  </div>
                  <${TimelinePeek} vid=${vid} dur=${dur} trackRef=${trackRef} moments=${moments}
                                   items=${chapterItems} aspect=${aspectRatio}
                                   bookmarks=${liveBookmarks} snapRef=${snapRef} />
                </div>
                <div class="vp-row">
                  <button type="button" class="vp-play" onClick=${togglePlay} disabled=${err || replayBlocked}
                          title=${paused ? tr("播放 (空白鍵)") : tr("暫停 (空白鍵)")}>
                    <${Ico} name=${paused ? "play" : "pause"} size=${19} /></button>
                  <div class="vp-step-group">
                    <button type="button" class=${ib("vp-step")} disabled=${err || replayBlocked}
                            onClick=${() => stepFrame(-1, true)} title=${tr("往前一格 (,)")} aria-label=${tr("往前一格")}>
                      <${Ico} name="stepBack" size=${14} /></button>
                    <button type="button" class=${ib("vp-step")} disabled=${err || replayBlocked}
                            onClick=${() => stepFrame(1, true)} title=${tr("往後一格 (.)")} aria-label=${tr("往後一格")}>
                      <${Ico} name="stepFwd" size=${14} /></button>
                  </div>
                  <div class=${"vp-vol-wrap" + (err ? " is-disabled" : "")} ref=${volWrapRef}>
                    <button type="button" class="vp-ib vp-mute" onClick=${() => toggleMute(true)} disabled=${err} aria-pressed=${muted}
                            title=${muted ? tr("取消靜音 (M)") : tr("靜音 (M)")} aria-label=${muted ? tr("取消靜音") : tr("靜音")}>
                      <${Ico} name=${muted || volume === 0 ? "speakerX" : "speaker"} size=${17} /></button>
                    ${!err ? html`
                      <div class="vp-vol-pop">
                        <div class="vp-vol-box">
                          <span class="vp-vol-pct" aria-hidden="true">${muted ? 0 : Math.round(volume * 100)}</span>
                          <input type="range" class="vp-vol" min="0" max="1" step="0.05"
                                 value=${muted ? 0 : volume} aria-label=${tr("音量")} aria-orientation="vertical"
                                 aria-valuetext=${`${muted ? 0 : Math.round(volume * 100)}%`} title=${tr("音量")}
                                 onChange=${(e) => changeVolume(e.target.value)}
                                 onPointerUp=${(e) => { if (e.pointerType === "mouse") e.currentTarget.blur(); }} />
                        </div>
                      </div>` : null}
                  </div>
                  <span class="vp-time">${fmt(t)} / ${fmt(dur)}</span>
                  <span class="vp-spacer"></span>
                  <div class=${"vp-bm-ctl" + (liveBookmarks.length ? " has-nav" : "")}>
                    <button type="button" class=${"vp-save" + (hereId != null ? " here" : "")} disabled=${bookmarkBusy || err}
                            onClick=${saveBookmark}
                            title=${hereId != null ? tr("這一幀已收藏，點一下命名") : tr("收藏目前這一幀 (B)")}>
                      <${Ico} name="bookmark" fill=${hereId != null} size=${15} /><span>${hereId != null ? tr("已收藏") : tr("收藏這一幀")}</span></button>
                    ${liveBookmarks.length ? html`
                      <div class="vp-bm-nav">
                        <button type="button" class="vp-bm-jump" disabled=${err || replayBlocked}
                                onClick=${() => jumpBookmark(-1)} title=${tr("上一個收藏幀 ([)")} aria-label=${tr("上一個收藏幀")}>
                          <${Ico} name="caretLeft" size=${13} /></button>
                        <button type="button" class="vp-bm-jump" disabled=${err || replayBlocked}
                                onClick=${() => jumpBookmark(1)} title=${tr("下一個收藏幀 (])")} aria-label=${tr("下一個收藏幀")}>
                          <${Ico} name="caretRight" size=${13} /></button>
                      </div>` : null}
                  </div>
                  <div class="vp-pop-anchor vp-rate-anchor">
                    <button type="button" class=${"vp-rate" + (rate !== 1 ? " active" : "") + (menu === "rate" ? " open" : "")}
                            disabled=${err} aria-haspopup="menu" aria-expanded=${menu === "rate"}
                            aria-label=${tr("播放速度")} title=${tr("播放速度 (< / >)")}
                            onClick=${() => setMenu(m => m === "rate" ? null : "rate")}>
                      ${rate}×
                    </button>
                    ${menu === "rate" ? html`
                      <div class="vp-catcher" onClick=${() => setMenu(null)}></div>
                      <div class="vp-menu up rate" role="menu" aria-label=${tr("播放速度")}>
                        <span class="vp-menu-label">${tr("播放速度")}</span>
                        ${RATES.map(r => html`
                          <button key=${r} type="button" class=${"vp-mi" + (r === rate ? " on" : "")}
                                  role="menuitemradio" aria-checked=${r === rate}
                                  onClick=${() => { changeRate(r, true); setMenu(null); }}>
                            <span class="grow">${r === 1 ? tr("1× 正常") : `${r}×`}</span>
                            ${r === rate ? html`<${Ico} name="check" size=${13} className="ico vp-check" />` : null}
                          </button>`)}
                      </div>` : null}
                  </div>
                  <span class="vp-vsep"></span>
                  <button type="button" class=${ib("panel-btn" + (toolsOpen ? " on" : ""))}
                          onClick=${() => toolsOpen ? closePanel() : openTab("bm")} aria-pressed=${toolsOpen}
                          aria-controls=${toolsOpen ? "vp-panel" : undefined}
                          aria-label=${tr("影片工具")} title=${tr("章節、收藏幀、標記")}>
                    <${Ico} name="sidebar" size=${16} />
                    ${!toolsOpen && bookmarks.length > 0 ? html`<span class="vp-panel-badge" aria-hidden="true">${bookmarks.length > 99 ? "99+" : bookmarks.length}</span>` : null}
                  </button>
                  <button type="button" class=${ib("vp-fullscreen")} onClick=${toggleFs}
                          aria-label=${fs ? tr("離開全螢幕") : tr("全螢幕")} title=${fs ? tr("離開全螢幕 (F)") : tr("全螢幕 (F)")}>
                    <${Ico} name=${fs ? "cornersIn" : "cornersOut"} size=${16} /></button>
                </div>
              </div>
              ${note ? html`
                <div key=${note.key} class=${"vp-toast" + (note.tone === "warn" ? " warn" : "") + (note.mark ? " mark" : "") + (note.action ? " has-act" : "")}
                     role="status" aria-live="polite">
                  <${Ico} name=${note.tone === "warn" ? "warnCircle" : note.icon || "checkCircle"} fill=${Boolean(note.fill)} size=${15} />
                  <span>${note.msg}</span>
                  ${note.action ? html`<button type="button" class="vp-toast-act" onClick=${runNoteAction}>${note.actionLabel}</button>` : null}
                </div>` : null}
            </div>

            ${panel === "info" ? html`
              <aside class="vw-panel" id="vp-panel" aria-label=${tr("資訊")}>
                <${ViewerPanelHead} label=${tr("資訊")} badge=${fileExt} onClose=${closePanel} />
                <div class="vw-panel-body vw-info-body">
                  <${ViewerStats} items=${[
                    { label: tr("尺寸"), value: resLabel, sub: formatAspectLabel(width, height) },
                    { label: tr("大小"), value: fileInfo?.size != null ? fmtBytes(fileInfo.size) : null, sub: fileExt },
                    { label: tr("修改時間"), value: formatMtimeLabel(fileInfo?.mtime), wide: true },
                  ]} />
                  ${fileInfoError ? html`
                    <div class="vw-info-sec"><span role="alert">${fileInfoError}</span>
                      <button type="button" class="vw-copy-btn" onClick=${() => setInfoAttempt(n => n + 1)}>${tr("重試")}</button>
                    </div>` : null}
                  <${ViewerLocation} path=${path} loading=${!fileInfo && !fileInfoError} onCopy=${fileInfo?.path ? copyPath : null} />
                  <${ViewerAlbums} albums=${joinedAlbums} onRemove=${toggleAlbum}
                                   onAdd=${() => { setShortcutsOpen(false); setMenu("album"); }} />
                  <section class="vw-info-sec">
                    <div class="vw-sec-head"><span class="vw-kicker">${tr("標籤")}</span></div>
                    <div class="v2-dt-chips">
                      <button type="button" class="v2-dt-addtag" onClick=${() => openTab("tag")}>${tr("標記目前畫面")}</button>
                    </div>
                  </section>
                  <section class="vw-info-sec vw-idx-sec">
                    <button type="button" class="vw-idx-toggle" aria-expanded=${indexOpen} onClick=${() => setIndexOpen(v => !v)}>
                      <span class=${"v2-dt-idx-dot" + (moments?.length ? " ok" : "")}></span>
                      <span class="vw-kicker">${tr("這個項目的索引")}</span>
                      <span class="grow"></span>
                      <span class="vw-idx-summary">${indexSummary}</span>
                      <${Icon} name="chevronDown" size=${13} className=${indexOpen ? "rot" : ""} />
                    </button>
                    ${indexOpen && Array.isArray(moments) ? html`
                      <div class="vw-idx-list"><div class="v2-dt-idx">
                        <span class="grow">${tr("可搜尋的取樣畫面")}</span>
                        <span class="v2-dt-idx-note">${moments.length.toLocaleString()}</span>
                      </div></div>` : null}
                  </section>
                </div>
              </aside>` : null}

            ${panel === "sim" ? html`
              <aside class="vw-panel" id="vp-panel" aria-label=${tr("找相似")}>
                <${ViewerPanelHead} label=${tr("找相似")} onClose=${closePanel} />
                <div class="vw-panel-body vw-sim-body">
                  <div class="vw-whole-card">
                    <${Ico} name="film" size=${18} />
                    <div class="vw-whole-text"><span>${tr("目前畫面")}</span><span class="vw-sub">${fmt(t)}</span></div>
                  </div>
                  ${window.compositionAddFrame ? html`
                    <section class="vw-info-sec">
                      <span class="vw-kicker">${tr("加入組合搜尋")}</span>
                      <div class="vw-parts">
                        ${AXES.map(a => html`
                          <div class=${"vw-row" + (slots[a.k]?.ref ? " filled" : "")} key=${a.k}>
                            <button type="button" class="vw-row-main" disabled=${replayBlocked || Boolean(pending[a.k])}
                                    onClick=${() => addRef(a)}>
                              <span class="vw-row-icon"><${Ico} name=${a.icon} size=${15} /></span>
                              <span class="vw-row-text"><span class="vw-row-name">${a.name}</span></span>
                              ${refBadge(a.k) || html`<${Icon} name="plus" size=${14} />`}
                            </button>
                          </div>`)}
                      </div>
                      ${compCount > 0 ? html`
                        <button type="button" class="vw-ghost" onClick=${runComp}>
                          ${tr("開始組合搜尋")} <span class="vw-apply-n">${compCount}</span>
                        </button>` : null}
                    </section>` : null}
                </div>
                ${onSimilarFrame ? html`<div class="vw-panel-foot">
                  <button type="button" class="vw-apply vp-similar" disabled=${replayBlocked} onClick=${findSimilar}>
                    <${IconSearch} size=${15} />${tr("以目前畫面找相似")}
                  </button>
                </div>` : null}
              </aside>` : null}

            ${toolsOpen ? html`
              <aside class="vw-panel vp-side" id="vp-panel" aria-label=${tr("影片工具")}>
                <${ViewerPanelHead} label=${tr("影片工具")} onClose=${closePanel} />
                <div class="vp-tabs" role="group" aria-label=${tr("章節、收藏幀、標記")}>
                  ${tabs.map(([k, label, count]) => html`
                    <button key=${k} type="button" aria-pressed=${panel === k}
                            class=${"vp-tab" + (panel === k ? " on" : "")}
                            onClick=${() => { if (panel !== k) openTab(k); }}>
                      ${label}${count != null ? html`<span class="n">${count}</span>` : null}</button>`)}
                </div>

                <div class="vw-panel-body vp-side-body">
                  ${panel === "bm" ? html`
                    <div class="vp-list vp-bm-list" ref=${bmListRef}>
                      ${bookmarkError ? html`
                        <div class="vp-empty"><span role="alert" class="sub">${bookmarkError}</span>
                          <button type="button" class="vp-ob" style=${{ alignSelf: "flex-start" }} onClick=${loadBookmarks}>${tr("重試")}</button></div>` : null}
                      ${!bookmarks.length && !bookmarkError ? html`
                        <div class="vp-empty vp-bm-empty">
                          <span class="vp-bm-empty-ico" aria-hidden="true"><${Ico} name="bookmark" size=${22} /></span>
                          <span class="vp-bm-empty-title">${tr("還沒有收藏幀")}</span>
                          <span class="sub">${tr("按 B 或「收藏這一幀」儲存目前畫面，可在時間軸和搜尋結果找到。")}</span>
                          ${!err ? html`
                            <button type="button" class="vp-ob accent vp-bm-empty-cta" disabled=${bookmarkBusy} onClick=${saveBookmark}>
                              <${Ico} name="bookmark" size=${14} /><span>${tr("收藏目前畫面")}</span>
                            </button>` : null}
                        </div>` : null}
                      ${bookmarks.length > 0 ? html`
                        <div class="vp-bm-toolbar">
                          <div class="vp-bm-toolbar-row">
                            <div class="vp-bm-chips" role="group" aria-label=${tr("篩選收藏幀")}>
                              <button type="button" class=${"vp-bm-chip" + (bmFilter === "all" ? " on" : "")}
                                      aria-pressed=${bmFilter === "all"} onClick=${() => setBmFilter("all")}>
                                ${tr("全部")} <span class="n">${sortedBms.length}</span>
                              </button>
                              ${bmClipCount > 0 ? html`
                                <button type="button" class=${"vp-bm-chip" + (bmFilter === "clip" ? " on" : "")}
                                        aria-pressed=${bmFilter === "clip"} onClick=${() => setBmFilter(bmFilter === "clip" ? "all" : "clip")}>
                                  ${tr("片段")} <span class="n">${bmClipCount}</span>
                                </button>` : null}
                              ${bmRecCount > 0 ? html`
                                <button type="button" class=${"vp-bm-chip" + (bmFilter === "rec" ? " on" : "")}
                                        aria-pressed=${bmFilter === "rec"} onClick=${() => setBmFilter(bmFilter === "rec" ? "all" : "rec")}>
                                  ${tr("推薦")} <span class="n">${bmRecCount}</span>
                                </button>` : null}
                            </div>
                            ${liveBookmarks.length > 1 ? html`
                              <div class="vp-bm-stepnav">
                                <button type="button" class="vp-ib xs" disabled=${err || replayBlocked}
                                        onClick=${() => jumpBookmark(-1)} title=${tr("上一個收藏幀 ([)")} aria-label=${tr("上一個收藏幀")}>
                                  <${Ico} name="caretLeft" size=${13} /></button>
                                <button type="button" class="vp-ib xs" disabled=${err || replayBlocked}
                                        onClick=${() => jumpBookmark(1)} title=${tr("下一個收藏幀 (])")} aria-label=${tr("下一個收藏幀")}>
                                  <${Ico} name="caretRight" size=${13} /></button>
                              </div>` : null}
                          </div>
                          ${sortedBms.length >= 6 ? html`
                            <label class="vp-filter vp-bm-search">
                              <${Ico} name="search" size=${13} />
                              <input type="text" value=${bmSearch} placeholder=${tr("篩選名稱或時間")} aria-label=${tr("篩選名稱或時間")}
                                     onInput=${(e) => setBmSearch(e.target.value)} />
                              ${bmSearch ? html`
                                <button type="button" class="vp-bm-search-clear" aria-label=${tr("清除篩選")}
                                        onClick=${() => setBmSearch("")}><${Ico} name="x" size=${11} /></button>` : null}
                            </label>` : null}
                        </div>` : null}
                      ${bookmarks.length > 0 && !filteredBms.length ? html`
                        <div class="vp-empty vp-bm-empty-filtered">
                          <span class="sub">${tr("沒有符合條件的收藏幀")}</span>
                          <button type="button" class="vp-ob" onClick=${() => { setBmFilter("all"); setBmSearch(""); }}>${tr("顯示全部")}</button>
                        </div>` : null}
                      ${filteredBms.map(item => {
                        const isEditing = Boolean(clipEditor && clipEditor.item.id === item.id);
                        const isClip = item.kind === "clip" && item.start_ms != null && item.end_ms > item.start_ms;
                        const clipSec = isClip ? ((item.end_ms - item.start_ms) / 1000).toFixed(1) : null;
                        const isPlayingClip = Boolean(clipState && clipState.id === item.id);
                        const isNudging = nudgingId === item.id;
                        const prefHint = item.preference_status === "saved_only" ? tr("只保存")
                          : item.preference_status === "ready" ? tr("已用於推薦")
                          : tr("背景建好這一刻的幀之後就會用於推薦");
                        const recLabel = !item.use_for_recommendation ? tr("推薦")
                          : item.preference_status === "ready" ? tr("推薦中") : tr("建置中");
                        const timeTooltip = item.actual_ts != null
                          ? tr("指定 {a} 秒 · 實際幀 {b} 秒", { a: item.ts.toFixed(3), b: item.actual_ts.toFixed(3) })
                          : (item.stale ? "" : tr("跳到這一幀"));
                        const edStart = isEditing ? Number(clipEditor.start) : 0;
                        const edEnd = isEditing ? Number(clipEditor.end) : 0;
                        const edValid = isEditing && Number.isFinite(edStart) && Number.isFinite(edEnd) && edEnd > edStart;
                        const clampTs = (v) => Math.round(Math.min(dur > 0 ? dur : Infinity, Math.max(0, Number(v) || 0)) * 100) / 100;
                        return html`
                          <div key=${item.id} data-bm-row=${item.id}
                               class=${"vp-bmrow" + (item.id === hereId ? " here" : "") + (isPlayingClip ? " playing" : "") + (item.stale ? " stale" : "") + (isEditing ? " editing" : "")}>
                            <div class="vp-bmrow-top">
                              <button type="button" class="vp-bmrow-thumb" disabled=${item.stale}
                                      onClick=${() => pauseAt(item.ts)} title=${timeTooltip} aria-label=${tr("跳到 {time}", { time: fmtBm(item, bookmarks) })}>
                                ${item.stale ? html`<${Ico} name="warning" size=${16} />` : html`<${MomentImg} vid=${vid} ts=${item.ts} delay=${200} />`}
                                <span class="vp-bmrow-thumb-ts">${fmtBm(item, bookmarks)}</span>
                                ${!item.stale ? html`
                                  <span class="vp-bmrow-thumb-hover" aria-hidden="true">
                                    <${Ico} name=${isClip ? "play" : "bookmark"} fill=${!isClip} size=${13} />
                                  </span>` : null}
                              </button>
                              <div class="vp-bmrow-main">
                                <div class="vp-bmrow-head">
                                  <input data-bm=${item.id} class="vp-bmrow-name" type="text" placeholder=${tr("加上名稱…")} maxlength="200"
                                         aria-label=${tr("收藏幀名稱")} disabled=${bookmarkBusy}
                                         value=${drafts[item.id] != null ? drafts[item.id] : (item.label || "")}
                                         onInput=${(e) => { const v = e.target.value; setDrafts(d => ({ ...d, [item.id]: v })); }}
                                         onKeyDown=${(e) => {
                                           if (e.key === "Enter") e.target.blur();
                                           else if (e.key === "Escape") {
                                             e.preventDefault(); e.stopPropagation();
                                             setDrafts(d => { const n = { ...d }; delete n[item.id]; return n; });
                                           }
                                         }}
                                         onBlur=${() => commitLabel(item)} />
                                  <div class="vp-bmrow-acts">
                                    ${!item.stale && onSimilarFrame ? html`
                                      <button type="button" class="vp-ib xs" onClick=${() => similarAtMoment(item)}
                                              title=${tr("以這一幀找相似")} aria-label=${tr("以這一幀找相似")}><${Ico} name="search" size=${13} /></button>` : null}
                                    <button type="button" class="vp-ib xs danger" disabled=${bookmarkBusy} onClick=${() => removeBookmark(item)}
                                            title=${tr("移除收藏")} aria-label=${tr("移除收藏")}><${Ico} name="trash" size=${13} /></button>
                                  </div>
                                </div>
                                <div class="vp-bmrow-meta">
                                  <button type="button" class="vp-bmrow-time" disabled=${item.stale} onClick=${() => pauseAt(item.ts)}
                                          title=${timeTooltip}>${fmtBm(item, bookmarks)}</button>
                                  ${isClip ? html`<span class="vp-bm-badge">${tr("片段 {s}s", { s: clipSec })}</span>` : null}
                                  ${isNudging ? html`<span class="vp-bmrow-nudging">${tr("調整中…")}</span>` : null}
                                  ${!item.stale ? html`
                                    <span class="vp-bmrow-nudge" role="group" aria-label=${tr("逐格微調")}>
                                      <button type="button" class="vp-nudge-btn" onClick=${() => nudgeBookmark(item, -1)}
                                              title=${tr("往前微調一格")} aria-label=${tr("往前一格")}><${Ico} name="caretLeft" size=${11} /></button>
                                      <button type="button" class="vp-nudge-btn" onClick=${() => nudgeBookmark(item, 1)}
                                              title=${tr("往後微調一格")} aria-label=${tr("往後一格")}><${Ico} name="caretRight" size=${11} /></button>
                                    </span>` : null}
                                </div>
                                ${item.stale ? html`<span class="vp-bmrow-note">${item.unavailable
                                  ? tr("原檔目前無法讀取，收藏仍保留") : tr("原檔已更新，這個時間可能不對")}</span>` : null}
                              </div>
                            </div>

                            ${!item.stale ? html`
                              <div class="vp-clip-bar">
                                ${isClip ? html`
                                  ${isPlayingClip ? html`
                                    <button type="button" class="vp-mini-pill playing" onClick=${stopClip} title=${tr("停止片段")}>
                                      <${Ico} name="stop" size=${10} /><span>${tr("停止")}</span>
                                    </button>` : html`
                                    <button type="button" class="vp-mini-pill" onClick=${() => replayMoment(item, "once")} title=${tr("播放此段一次")}>
                                      <${Ico} name="play" size=${11} /><span>${tr("播一次")}</span>
                                    </button>`}
                                  <button type="button" class=${"vp-mini-pill" + (isPlayingClip && clipState.mode === "loop" ? " on" : "")}
                                          onClick=${() => isPlayingClip && clipState.mode === "loop" ? stopClip() : replayMoment(item, "loop")} title=${tr("循環此段")}>
                                    <${Ico} name="repeat" size=${11} /><span>${tr("循環")}</span>
                                  </button>` : null}
                                <button type="button" class=${"vp-mini-pill" + (isEditing ? " on" : "")} disabled=${bookmarkBusy}
                                        onClick=${() => isEditing ? setClipEditor(null) : openClipEditor(item)}>
                                  <${Ico} name="scissors" size=${11} /><span>${isClip ? tr("調整") : tr("設為片段")}</span>
                                </button>
                                <span class="vp-spacer"></span>
                                <label class=${"vp-rec-toggle" + (item.use_for_recommendation ? " on" : "")}
                                       title=${`${prefHint} · ${tr("選入此刻；仍須在好手氣的喜好來源啟用影片時刻")}`}>
                                  <input type="checkbox" checked=${!!item.use_for_recommendation} disabled=${bookmarkBusy}
                                         onChange=${e => updateMoment(item, { use_for_recommendation: e.target.checked })} />
                                  <span class=${"vp-rec-dot" + (item.preference_status === "ready" ? " ready" : item.use_for_recommendation ? " wait" : "")}></span>
                                  <span>${recLabel}</span>
                                </label>
                              </div>` : null}

                            ${isEditing ? html`
                              <fieldset class="vp-clip-editor" disabled=${bookmarkBusy}>
                                <div class="vp-clip-ed-head">
                                  <span class="vp-clip-ed-title">${tr("調整片段範圍")}</span>
                                  <span class=${"vp-clip-ed-meta" + (!edValid ? " err" : "")}>
                                    ${edValid ? tr("{s} 秒", { s: (edEnd - edStart).toFixed(1) }) : tr("終點需大於起點")}
                                  </span>
                                </div>
                                ${dur > 0 ? html`
                                  <div class="vp-clip-viz" aria-hidden="true">
                                    ${edValid ? html`
                                      <span class="vp-clip-viz-seg" style=${{
                                        left: pct(edStart),
                                        width: `max(4px, ${pct(edEnd - edStart)})`,
                                      }}></span>` : null}
                                    <span class="vp-clip-viz-anchor" style=${{ left: pct(item.ts) }}></span>
                                  </div>` : null}
                                ${[["start", tr("起點")], ["end", tr("終點")]].map(([key, label]) => {
                                  const val = Number(clipEditor[key]) || 0;
                                  return html`
                                    <div class="vp-clip-field" key=${key}>
                                      <div class="vp-clip-field-top">
                                        <span class="vp-clip-field-label">${label}</span>
                                        <button type="button" class="vp-clip-jump" onClick=${() => pauseAt(val)} title=${tr("跳到{label}預覽", { label })}>
                                          ${fmt(val)}
                                        </button>
                                        <div class="vp-clip-step-btns">
                                          <button type="button" class="vp-clip-step" onClick=${() => setClipEditor(v => ({ ...v, [key]: clampTs((Number(v[key]) || 0) - 0.5) }))}
                                                  title=${tr("減 0.5 秒")}>−0.5</button>
                                          <button type="button" class="vp-clip-step" onClick=${() => setClipEditor(v => ({ ...v, [key]: clampTs((Number(v[key]) || 0) + 0.5) }))}
                                                  title=${tr("加 0.5 秒")}>+0.5</button>
                                        </div>
                                        <input type="number" class="vp-clip-num" min="0" max=${dur} step="0.1" value=${val.toFixed(2)}
                                               aria-label=${tr("{label}（秒）", { label })}
                                               onInput=${e => setClipEditor(v => ({ ...v, [key]: e.target.value }))} />
                                        <button type="button" class="vp-mini-pill" onClick=${() => setClipEditor(v => ({ ...v, [key]: clampTs(tRef.current) }))}>
                                          ${tr("設為目前")}
                                        </button>
                                      </div>
                                      <input type="range" class="vp-clip-range-in" min="0" max=${dur} step="0.05" value=${clipEditor[key]}
                                             aria-label=${tr("拖動{label}", { label })}
                                             onInput=${e => setClipEditor(v => ({ ...v, [key]: Number(e.target.value) }))} />
                                    </div>`;
                                })}
                                <div class="vp-clip-ed-foot">
                                  <button type="button" class="vp-ob accent" disabled=${!edValid}
                                          onClick=${() => updateMoment(clipEditor.item, {
                                            start_ms: Math.round(Number(clipEditor.start) * 1000),
                                            end_ms: Math.round(Number(clipEditor.end) * 1000),
                                          })}>${tr("保存片段")}</button>
                                  <button type="button" class="vp-ob" disabled=${!edValid || err}
                                          onClick=${() => previewClipRange(edStart, edEnd, item.id)}>
                                    ${tr("預覽")}
                                  </button>
                                  ${isClip ? html`
                                    <button type="button" class="vp-ob"
                                            onClick=${() => updateMoment(clipEditor.item, { start_ms: null, end_ms: null })}>${tr("還原定位點")}</button>` : null}
                                  <button type="button" class="vp-clip-cancel" onClick=${() => setClipEditor(null)}>${tr("取消")}</button>
                                </div>
                              </fieldset>` : null}
                          </div>`;
                      })}
                    </div>` : null}

                  ${panel === "chap" ? html`
                    <${ChapterList} vid=${vid} r=${chapters} items=${chapterItems} cur=${curChapter} open=${openChap}
                                    curT=${t} hits=${hitChapters} bms=${liveBookmarks}
                                    onPick=${pickChapter} onSeek=${pauseAt} onRebuild=${rebuildChapters} />` : null}

                  ${panel === "tag" ? html`
                    <div class="vp-tagpane">
                      ${paused && frame ? html`
                        <div class="vp-sec-head">
                          <span class="vp-sec-title">${tr("標在這一格")}</span>
                          <span class="vp-sec-time">${fmt(t)}</span>
                        </div>
                        <label class="vp-filter">
                          <${Ico} name="search" size=${14} />
                          <input type="text" value=${tagFilter} placeholder=${tr("找標籤")} aria-label=${tr("找標籤")}
                                 onInput=${(e) => setTagFilter(e.target.value)} />
                        </label>
                        <div class="vp-tags">
                          ${shownTags.map(tg => {
                            const v = frame.labels[String(tg.id)];
                            return html`
                              <div key=${tg.id} class="vp-tag">
                                <span class="vp-tag-name">${tg.name}</span>
                                <div class="vp-tog">
                                  <button type="button" class=${"yes" + (v === 1 ? " on" : "")} title=${tr("是")} aria-pressed=${v === 1}
                                          onClick=${() => setLabel(tg.id, 1)}><${Ico} name="check" size=${14} /></button>
                                  <button type="button" class=${"no" + (v === -1 ? " on" : "")} title=${tr("不是")} aria-pressed=${v === -1}
                                          onClick=${() => setLabel(tg.id, -1)}><${Ico} name="x" size=${14} /></button>
                                  <button type="button" class=${"unsure" + (v === 0 ? " on" : "")} title=${tr("不確定")} aria-pressed=${v === 0}
                                          onClick=${() => setLabel(tg.id, 0)}><${Ico} name="question" size=${14} /></button>
                                </div>
                              </div>`;
                          })}
                          ${!shownTags.length ? html`<span class="vp-none">${tr("沒有符合的標籤")}</span>` : null}
                        </div>`
                      : !paused ? html`
                        <div class="vp-empty">
                          <span>${tr("暫停後就能標記這一格。")}</span>
                          <span class="sub">${tr("先暫停在想標記的畫面，再快速點選符合或不符合。")}</span>
                          <button type="button" class="vp-ob accent" style=${{ alignSelf: "flex-start" }}
                                  onClick=${() => { if (vref.current && !vref.current.paused) { vref.current.pause(); sync(); } }}>
                            ${tr("暫停並標記目前畫面")}
                          </button>
                        </div>`
                      : html`<span class="vp-none">${frame === false ? tr("這支影片還沒有抽樣畫面,無法標記") : tr("載入中…")}</span>`}
                    </div>` : null}
                </div>

                <div class="vp-side-foot">
                  <span class="hint">${footHint}</span>
                  ${panel === "bm" ? html`<a href="#moments" onClick=${openAllMoments}>${tr("所有收藏幀 ↗")}</a>` : null}
                </div>
              </aside>` : null}
          </div>
      </dialog>`;
  };
})();
