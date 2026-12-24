/* 組合搜尋（圖庫「圖片相似」、播放器「加入相似」、詳細檢視「找相似」）。
   獨立於 app.js,只靠 window.* 接線:
     SimilarityConditions     圖庫「更多條件 › 圖片相似」
     CompositionAddBlock      「用這張的場景／衣著／…」五顆按鈕(詳細檢視、播放器共用)
     CompositionFramePicker   播放器裡挑一個已索引的抽樣幀再加入
     compositionAddReference  從任何地方把一個參考放進一個槽(只換那一槽,其他保留)
     compositionSlotCount     側欄徽章用
   app.js 的 Icon / imageThumbUrl / videoThumbUrl / VideoThumbnail / fmtTime / api /
   DetailModal / VideoPlayerModal 都在 render 時才取用(這支檔在 app.js 之前載入)。 */
(() => {
  const { useState, useEffect, useRef, useCallback } = React;
  const html = htm.bind(React.createElement);
  // 列舉用的分隔符號也是語言相關的(「、」「;」),當成字串翻。
  const LIST_SEP = tr("、");
  const CLAUSE_SEP = tr(";");

  const AXES = ["overall", "scene", "clothing", "pose", "person", "exposure"];
  // 圖庫「更多條件 › 圖片相似」的五個槽(使用者 2026-09-28 指定的順序)。穿著程度不在
  // 這裡:裸露由裸露篩選負責。舊的組合搜尋整頁仍然用 AXES。
  const UI_AXES = ["overall", "person", "pose", "clothing", "scene"];
  const AXIS = {
    overall:  { name: tr("整體"),     icon: "similar",  needs: null,      blurb: tr("整張圖看起來像") },
    scene:    { name: tr("場景"),     icon: "scene",    needs: null,      blurb: tr("整張圖的地點與背景,人物已排除") },
    clothing: { name: tr("衣著"),     icon: "clothing", needs: "subject", blurb: tr("指定人物的上／下半身穿著") },
    pose:     { name: tr("姿勢"),     icon: "pose",     needs: "subject", blurb: tr("指定人物的身體姿態") },
    person:   { name: tr("人物"),     icon: "person",   needs: "face",    blurb: tr("指定的那一張臉") },
    exposure: { name: tr("穿著程度"), icon: "exposure", needs: "subject", blurb: tr("指定人物的身體露出程度") },
  };
  const MEDIA = [["all", tr("全部")], ["photo", tr("照片")], ["video", tr("影片")]];
  const LIMIT_STEP = 60, LIMIT_MAX = 200;
  const DRAFT_KEY = "lis.composition.draft";
  const DRAFT_V = 1;

  // ---------- 參考的身分 ----------
  const cleanRef = (ref) => ref.kind === "frame"
    ? { kind: "frame", video_id: Number(ref.video_id), ts: Number(ref.ts) }
    : { kind: "image", image_id: Number(ref.image_id) };
  const refKey = (ref) => !ref ? "" : ref.kind === "frame"
    ? `frame:${ref.video_id}:${ref.ts}` : `image:${ref.image_id}`;
  const refThumb = (ref, meta) => ref.kind === "frame"
    ? videoThumbUrl(ref.video_id, ref.ts) : imageThumbUrl(ref.image_id, meta);
  const refLabel = (ref, meta) => {
    const name = meta && meta.name;
    if (ref.kind === "frame") return `${name || tr("影片 #{id}", { id: ref.video_id })} · ${fmtTime(ref.ts)}`;
    return name || tr("照片 #{id}", { id: ref.image_id });
  };

  // ---------- 請求:400 的 detail 是 {code, message, axis},透過 v2-core api()/post() 原樣帶回來 ----------
  const compError = (code, message, axis) =>
    Object.assign(new Error(message || code), { code, axis: axis || null });

  async function request(path, body) {
    try {
      return await post(path, body);
    } catch (e) {
      if (e && e.status === 401) e.message = tr("尚未登入。");
      throw e;
    }
  }

  // ---------- 草稿(版本化的瀏覽器儲存)與執行期狀態 ----------
  // draft 只放會送出去的東西:每槽的參考、主要/次要、選了哪個人、版本;加上綁定與
  // 媒體篩選。runtime 是 resolve 回來的內容與槽的狀態,重整頁面就重新 resolve。
  // NudeNet 裸露篩選只有三態(D-13):無露點/有露點/全裸,多選,空陣列 = 不限。
  // 舊草稿裡的 exposure/breast/… 細分篩選讀進來時丟掉。
  const NUDITY_CLASSES = [["none", tr("無露點")], ["exposed", tr("有露點")], ["full", tr("全裸")]];
  const blankFilters = () => ({ nudity: [] });
  const cleanFilters = (raw) => {
    const src = raw && typeof raw === "object" ? raw : {};
    return { nudity: Array.isArray(src.nudity) ? src.nudity.filter(v => NUDITY_CLASSES.some(([k]) => k === v)) : [] };
  };
  const filtersActive = (f) => !!f && Array.isArray(f.nudity) && f.nudity.length > 0;
  const toggleIn = (list, value) => list.includes(value) ? list.filter(v => v !== value) : list.concat(value);
  // applied:圖庫的「套用圖片相似」開關。關著時槽照樣保留,圖庫照一般條件顯示。
  const blankDraft = () => ({ v: DRAFT_V, slots: {}, binding: "same", media: "all",
                              filters: blankFilters(), applied: false });
  function readDraft() {
    try {
      const d = JSON.parse(localStorage.getItem(DRAFT_KEY) || "null");
      if (d && d.v === DRAFT_V && d.slots && typeof d.slots === "object") {
        const slots = {};
        // 只讀介面上看得到的槽:舊草稿裡的「穿著程度」槽不該默默參與排序。
        UI_AXES.forEach(axis => {
          const s = d.slots[axis];
          if (s && s.ref && (s.ref.kind === "image" || s.ref.kind === "frame")) {
            slots[axis] = {
              ref: cleanRef(s.ref), priority: s.priority === "secondary" ? "secondary" : "primary",
              subject_id: s.subject_id == null ? null : Number(s.subject_id),
              face_id: s.face_id == null ? null : Number(s.face_id),
              version: typeof s.version === "string" ? s.version : null,
              mode: ["similar", "lock", "differ"].includes(s.mode) ? s.mode : "similar",
              weight: Number(s.weight) > 0 && Number(s.weight) <= 5 ? Number(s.weight) : 1,
            };
          }
        });
        return { v: DRAFT_V, slots, binding: d.binding === "any" ? "any" : "same",
                 media: MEDIA.some(([k]) => k === d.media) ? d.media : "all",
                 filters: cleanFilters(d.filters), applied: d.applied === true,
                 libraryQueries: Array.isArray(d.libraryQueries) ? d.libraryQueries : undefined,
                 recipeScoped: d.recipeScoped === true, excludeReferenceVideos: d.excludeReferenceVideos === true };
      }
    } catch (e) {}
    return blankDraft();
  }
  let draft = readDraft();
  let lastLibrary = null;
  let lastMedia = null;
  const EXPLORATION_KEY = "lis.compositionExploration.v1";
  const exploration = (() => { try { return JSON.parse(sessionStorage.getItem(EXPLORATION_KEY)) || {}; } catch (e) { return {}; } })();
  let originSnapshot = exploration.origin?.slots ? exploration.origin : null;
  let previousSnapshot = exploration.previous?.slots ? exploration.previous : null;
  let lastExplorationSnapshot = exploration.last?.slots ? exploration.last : null;
  const persistExploration = () => { try { sessionStorage.setItem(EXPLORATION_KEY, JSON.stringify({ origin: originSnapshot, previous: previousSnapshot, last: lastExplorationSnapshot })); } catch (e) {} };
  const runtime = {};          // axis → { status, resolved, message, code, gen }
  const listeners = new Set();
  const persist = () => { try { localStorage.setItem(DRAFT_KEY, JSON.stringify(draft)); } catch (e) {} };
  const notify = () => {
    listeners.forEach(fn => { try { fn(); } catch (e) {} });
    try { window.dispatchEvent(new Event("lis:composition")); } catch (e) {}
  };
  const setDraft = (patch) => { draft = { ...draft, ...patch }; persist(); notify(); };
  const setSlot = (axis, patch) => {
    draft = { ...draft, slots: { ...draft.slots, [axis]: { ...(draft.slots[axis] || {}), ...patch } } };
    persist(); notify();
  };
  const setRuntime = (axis, patch) => { runtime[axis] = { ...(runtime[axis] || {}), ...patch }; notify(); };
  // 影片任意一幀當場分析出來的參考幀只當參考用(後端 reference_frames):沒有任何
  // 一槽再用它時就請後端刪掉。抽樣器的幀後端會自己略過,這裡不必分辨。
  const releaseIfUnused = (ref) => {
    if (!ref || ref.kind !== "frame") return;
    const key = refKey(ref);
    if (AXES.some(axis => draft.slots[axis] && refKey(draft.slots[axis].ref) === key)) return;
    fetch("/api/composition/frame/release", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_id: ref.video_id, ts: ref.ts }),
    }).catch(() => {});
  };
  const removeSlot = (axis) => {
    const old = draft.slots[axis];
    const slots = { ...draft.slots };
    delete slots[axis];
    delete runtime[axis];
    draft = { ...draft, slots };
    persist(); notify();
    if (old) releaseIfUnused(old.ref);
  };
  function useStore() {
    const [, tick] = useState(0);
    useEffect(() => {
      const fn = () => tick(t => t + 1);
      listeners.add(fn);
      return () => listeners.delete(fn);
    }, []);
    return { draft, runtime };
  }

  // resolve 回來之後這一槽長什麼樣。規則(A-17 §1):這根軸不 available → unusable;
  // 需要人物/人臉的軸,只有一位可用就自動填(和後端 search 的自動選取同一條規則),
  // 多位一定問;版本變了原本選的人就不能沿用(id 重發後同一個數字可能是別人)。
  function slotFromResolved(axis, slot, resolved) {
    const meta = AXIS[axis];
    const ax = resolved.axes && resolved.axes[axis];
    const base = { ...slot, version: resolved.version, subject_id: null, face_id: null };
    if (!ax || !ax.available) {
      return [base, { status: "unusable", resolved, code: null,
                      message: (ax && ax.reason) || tr("這個參考在這一項沒有可用的特徵。") }];
    }
    if (meta.needs) {
      const usable = (meta.needs === "subject" ? ax.subjects : ax.faces) || [];
      const prev = meta.needs === "subject" ? slot.subject_id : slot.face_id;
      const kept = prev != null && slot.version === resolved.version && usable.includes(prev);
      const chosen = kept ? prev : (usable.length === 1 ? usable[0] : null);
      const message = !kept && prev != null && slot.version
        ? (meta.needs === "subject" ? tr("來源已更新,請重新選一位人物。") : tr("來源已更新,請重新選一張臉。")) : null;
      const next = meta.needs === "subject" ? { ...base, subject_id: chosen } : { ...base, face_id: chosen };
      return [next, { status: chosen == null ? "needs_subject" : "ready", resolved, code: null, message }];
    }
    return [base, { status: "ready", resolved, code: null, message: null }];
  }

  async function resolveSlot(axis, presolved = null) {
    const slot = draft.slots[axis];
    if (!slot) return null;
    const gen = ((runtime[axis] && runtime[axis].gen) || 0) + 1;
    const key = refKey(slot.ref);
    setRuntime(axis, { status: "resolving", gen, message: null, code: null });
    try {
      const resolved = presolved && refKey(presolved) === key
        ? presolved : await request("/api/composition/resolve", slot.ref);
      const now = draft.slots[axis];
      if (!now || runtime[axis].gen !== gen || refKey(now.ref) !== key) return null;
      const [next, rt] = slotFromResolved(axis, now, resolved);
      draft = { ...draft, slots: { ...draft.slots, [axis]: next } };
      persist();
      runtime[axis] = { ...runtime[axis], ...rt };
      notify();
      return runtime[axis];
    } catch (e) {
      if (!draft.slots[axis] || runtime[axis].gen !== gen) return null;
      runtime[axis] = { ...runtime[axis], status: "stale", resolved: null, code: e.code || null,
                        message: e.message || tr("無法讀取這個參考。") };
      notify();
      return runtime[axis];
    }
  }

  // 從任何地方放一個參考進一槽:只換這一槽,其他槽不動;主要/次要沿用原本的設定。
  window.compositionAddReference = async (axis, ref, { resolved = null } = {}) => {
    if (!AXIS[axis]) return null;
    previousSnapshot = JSON.parse(JSON.stringify(draft));
    const prev = draft.slots[axis];
    draft = { ...draft, slots: { ...draft.slots, [axis]: {
      ref: cleanRef(ref), priority: prev && prev.priority === "secondary" ? "secondary" : "primary",
      subject_id: null, face_id: null, version: null,
      mode: prev?.mode || "similar", weight: prev?.weight || 1 } } };
    persist();
    if (prev) releaseIfUnused(prev.ref);
    return resolveSlot(axis, resolved);
  };
  window.compositionSlotCount = () => AXES.filter(axis => draft.slots[axis]).length;
  window.compositionApplied = () => draft.applied === true;
  window.compositionSetApplied = (on) => setDraft({ applied: Boolean(on) });

  // 影片的任意一幀:那一秒沒有抽樣幀,後端會當場分析並存成新的抽樣幀(幾秒鐘)。
  // 分析期間槽先顯示使用者要的那一刻,狀態是「分析這一幀…」。
  window.compositionAddFrame = async (axis, videoId, ts) => {
    if (!AXIS[axis]) return null;
    const beforeFrame = JSON.parse(JSON.stringify(draft));
    previousSnapshot = beforeFrame;
    const prev = draft.slots[axis];
    draft = { ...draft, slots: { ...draft.slots, [axis]: {
      ref: { kind: "frame", video_id: Number(videoId), ts: Number(ts) || 0 },
      priority: prev && prev.priority === "secondary" ? "secondary" : "primary",
      subject_id: null, face_id: null, version: null,
      mode: prev?.mode || "similar", weight: prev?.weight || 1 } } };
    persist();
    if (prev) releaseIfUnused(prev.ref);
    const gen = ((runtime[axis] && runtime[axis].gen) || 0) + 1;
    setRuntime(axis, { status: "resolving", gen, resolved: null, code: null,
                       message: tr("分析這一幀…(第一次可能要十幾秒)") });
    try {
      const resolved = await request("/api/composition/frame", { video_id: Number(videoId), ts: Number(ts) || 0 });
      if (!runtime[axis] || runtime[axis].gen !== gen) {
        // 分析期間這一槽已經換掉或移除了:剛做出來的參考幀沒人用。
        releaseIfUnused({ kind: "frame", video_id: Number(videoId), ts: resolved.ts });
        return null;
      }
      const result = await window.compositionAddReference(axis, { kind: "frame", video_id: Number(videoId), ts: resolved.ts }, { resolved });
      previousSnapshot = beforeFrame;
      return result;
    } catch (e) {
      if (!runtime[axis] || runtime[axis].gen !== gen) return null;
      setRuntime(axis, { status: "stale", resolved: null, code: e.code || null,
                         message: e.message || tr("這一幀無法分析。") });
      return runtime[axis];
    }
  };

  // ---------- 拖放:圖庫卡片、槽之間都用同一種資料 ----------
  const DRAG_TYPE = "application/x-lis-ref";
  // item(搜尋結果卡)→ 參考。影片卡的 rep_ts 本來就是抽樣點。
  window.lisDragStart = (e, itemOrRef) => {
    const ref = itemOrRef.kind ? itemOrRef : itemOrRef.type === "video"
      ? { kind: "frame", video_id: itemOrRef.video_id, ts: itemOrRef.rep_ts || 0 }
      : { kind: "image", image_id: itemOrRef.id };
    try {
      e.dataTransfer.setData(DRAG_TYPE, JSON.stringify(ref));
      e.dataTransfer.setData("text/plain", ref.kind === "frame" ? `video ${ref.video_id} @ ${ref.ts}` : `image ${ref.image_id}`);
      e.dataTransfer.effectAllowed = "copy";
    } catch (err) {}
    document.body.classList.add("lis-dragging-ref");
  };
  window.lisDragEnd = () => document.body.classList.remove("lis-dragging-ref");
  const hasRef = (e) => Array.from((e.dataTransfer && e.dataTransfer.types) || []).includes(DRAG_TYPE);
  const readRef = (e) => {
    try {
      const ref = JSON.parse(e.dataTransfer.getData(DRAG_TYPE) || "null");
      if (ref && (ref.kind === "image" || ref.kind === "frame")) return ref;
    } catch (err) {}
    return null;
  };
  // 放進槽:照片直接 resolve;幀先確認有抽樣幀(沒有就當場分析)。
  const dropInto = (axis, ref) => ref.kind === "frame"
    ? window.compositionAddFrame(axis, ref.video_id, ref.ts)
    : window.compositionAddReference(axis, ref);

  // toast 文案:放進去之後這一槽處在什麼狀態。
  function addedMessage(axis, rt) {
    const name = AXIS[axis].name;
    if (!rt) return tr("已放進「{name}」槽。", { name });
    if (rt.status === "ready") return tr("已放進「{name}」槽。", { name });
    if (rt.status === "needs_subject") {
      const ax = rt.resolved && rt.resolved.axes && rt.resolved.axes[axis];
      const n = ax ? ((AXIS[axis].needs === "subject" ? ax.subjects : ax.faces) || []).length : 0;
      return AXIS[axis].needs === "subject"
        ? tr("已放進「{name}」槽 · 有 {n} 位人物,到「更多條件 › 圖片相似」點一個。", { name, n })
        : tr("已放進「{name}」槽 · 有 {n} 張臉,到「更多條件 › 圖片相似」點一個。", { name, n });
    }
    if (rt.status === "unusable") return tr("「{name}」用不了這張:{message}", { name, message: rt.message });
    return tr("「{name}」槽:{message}", { name, message: rt.message || tr("無法讀取這個參考。") });
  }

  // 一個參考裡的人物/人臉在這根軸上的顯示名。人臉優先用已命名的人。
  function subjectLabel(resolved, s) {
    const face = s.face_id != null && (resolved.faces || []).find(f => f.face_id === s.face_id);
    return face && face.person_name ? face.person_name : tr("第 {n} 位", { n: s.person_idx + 1 });
  }
  const faceLabel = (f) => f.person_name || (f.person_id != null ? tr("人物 #{id}", { id: f.person_id }) : tr("臉 {n}", { n: f.face_idx + 1 }));
  function usableUnits(axis, resolved) {
    const meta = AXIS[axis];
    const ax = resolved && resolved.axes && resolved.axes[axis];
    if (!ax || !meta.needs) return [];
    if (meta.needs === "subject") {
      const ids = ax.subjects || [];
      return (resolved.subjects || []).filter(s => ids.includes(s.subject_id))
        .map(s => ({ id: s.subject_id, bbox: s.bbox, label: subjectLabel(resolved, s) }));
    }
    const ids = ax.faces || [];
    return (resolved.faces || []).filter(f => ids.includes(f.face_id))
      .map(f => ({ id: f.face_id, bbox: f.bbox, label: faceLabel(f) }));
  }

  // ---------- 「用這張的…」五顆按鈕 ----------
  // 掛上就 resolve 一次(只讀索引,不推論),資料不夠的維度直接灰掉並說為什麼。
  window.CompositionAddBlock = function CompositionAddBlock({ reference, toast, onAdded, compact = false }) {
    useStore();
    const [resolved, setResolved] = useState(null);
    const [error, setError] = useState(null);
    const [busy, setBusy] = useState(null);
    const key = refKey(reference);
    useEffect(() => {
      let alive = true;
      setResolved(null); setError(null);
      request("/api/composition/resolve", cleanRef(reference))
        .then(r => { if (alive) setResolved(r); })
        .catch(e => { if (alive) setError(e.message || tr("無法讀取這個參考。")); });
      return () => { alive = false; };
    }, [key]);
    const add = async (axis) => {
      // 已經是這一格的參考:再點一下 = 取消(移除這一格)。
      if (draft.slots[axis] && refKey(draft.slots[axis].ref) === key) {
        removeSlot(axis);
        toast && toast(tr("已從「{name}」格移除。", { name: AXIS[axis].name }));
        return;
      }
      setBusy(axis);
      try {
        const rt = await window.compositionAddReference(axis, reference, { resolved });
        toast && toast(addedMessage(axis, rt));
        onAdded && onAdded(axis, rt);
      } finally { setBusy(null); }
    };
    return html`
      <div class=${`comp-add${compact ? " compact" : ""}`} role="group" aria-label=${tr("放進圖片相似條件")}>
        ${UI_AXES.map(axis => {
          const ax = resolved && resolved.axes && resolved.axes[axis];
          const off = Boolean(resolved) && !(ax && ax.available);
          const inSlot = draft.slots[axis] && refKey(draft.slots[axis].ref) === key;
          const title = off ? (ax && ax.reason) || tr("這一項用不了這張。")
            : inSlot ? tr("這張已經是「{name}」格的參考 · 再點一下取消", { name: AXIS[axis].name })
            : tr("用這張的{name}(只換這一格,其他參考保留)", { name: AXIS[axis].name });
          return html`
            <button key=${axis} type="button" class=${`comp-add-btn${inSlot ? " on" : ""}`}
                    disabled=${(off && !inSlot) || (!resolved && !inSlot) || busy != null} title=${title}
                    aria-pressed=${Boolean(inSlot)} aria-label=${tr("用這張的{name}", { name: AXIS[axis].name })}
                    onClick=${() => add(axis)}>
              <${Icon} name=${AXIS[axis].icon} size=${13} />
              <span>${AXIS[axis].name}</span>
              ${inSlot ? html`<b aria-hidden="true">✓</b>` : null}
            </button>`;
        })}
        ${error ? html`<span class="comp-add-note err">${error}</span>`
          : !resolved ? html`<span class="comp-add-note"><span class="loading-indicator"><i></i>${tr("讀取可用維度…")}</span></span>`
          : null}
      </div>`;
  };

  // ---------- 播放器:「加入相似」用目前暫停的那一幀 ----------
  // 任意一幀都可以:不是抽樣點的話,放進槽時後端當場分析。`around` 是按下去那一刻
  // 的播放時間;這一格不先 resolve(那一秒多半還沒有抽樣幀),哪一項用不了由槽說。
  window.CompositionFramePicker = function CompositionFramePicker({ video, around, toast, onClose }) {
    const { draft } = useStore();
    const ts = Math.max(0, Number(around) || 0);
    const [busy, setBusy] = useState(null);
    const add = async (axis) => {
      setBusy(axis);
      try {
        const rt = await window.compositionAddFrame(axis, video.video_id, ts);
        toast && toast(addedMessage(axis, rt) + (draft.applied ? "" : " " + tr("到圖庫「更多條件」打開「套用」才會排序。")));
        onClose && onClose();
      } finally { setBusy(null); }
    };
    return html`
      <div class="player-label-panel comp-frame-panel">
        <div class="panel-heading">
          <div><strong>${tr("加入相似 · {time}", { time: fmtTime(ts) })}</strong><span>${tr("選擇要比對的項目。未索引的畫面會分析數秒，僅供本次搜尋參考。")}</span></div>
          <button class="small" onClick=${onClose}>${tr("取消")}</button>
        </div>
        <div class="comp-add" role="group" aria-label=${tr("放進圖片相似條件")}>
          ${UI_AXES.map(axis => html`
            <button key=${axis} type="button" class="comp-add-btn" disabled=${busy != null}
                    title=${tr("用這一幀的{name}(只換這一槽)", { name: AXIS[axis].name })} onClick=${() => add(axis)}>
              <${Icon} name=${AXIS[axis].icon} size=${13} /><span>${AXIS[axis].name}</span>
              ${busy === axis ? html`<span class="loading-indicator"><i></i></span>` : null}
            </button>`)}
        </div>
      </div>`;
  };

  // ---------- 圖庫「更多條件 › 圖片相似」(使用者 2026-09-28) ----------
  // 五個槽:有放東西的才參考。填法是把圖庫裡的照片/影片卡拖進來(或槽之間互拖、
  // 詳細檢視與播放器的「加入相似」)。「套用」關著時槽照樣留著,方便邊逛邊找圖。
  function FrameScrubber({ videoId, ts, duration, onUse, onCancel }) {
    const vref = useRef(null);
    const [t, setT] = useState(ts || 0);
    const [dur, setDur] = useState(duration || 0);
    const [err, setErr] = useState(false);
    const seek = (value) => { setT(value); if (vref.current) vref.current.currentTime = value; };
    return html`
      <div class="sim-scrub">
        ${err ? html`<div class="sim-scrub-err">${tr("這支影片無法在瀏覽器預覽。可以到播放器裡暫停在想要的畫面,按「加入相似」。")}</div>` : html`
          <video ref=${vref} src=${`/api/video-file/${videoId}`} muted playsInline preload="auto"
                 onLoadedMetadata=${(e) => { if (!dur) setDur(e.target.duration || 0); e.target.currentTime = t; }}
                 onError=${() => setErr(true)} />`}
        <div class="sim-scrub-bar">
          <input type="range" min="0" max=${Math.max(0.1, dur)} step="0.04" value=${t} disabled=${err}
                 aria-label=${tr("選時間")} onInput=${(e) => seek(Number(e.target.value))} />
          <span class="sim-scrub-t">${fmtTime(t)}</span>
        </div>
        <div class="sim-scrub-acts">
          <button type="button" class="btn-primary small" disabled=${err} onClick=${() => onUse(t)}>${tr("用這一幀")}</button>
          <button type="button" class="btn-ghost small" onClick=${onCancel}>${tr("取消")}</button>
        </div>
      </div>`;
  }

  function SimilarSlot({ axis, toast, onPick }) {
    const { draft, runtime } = useStore();
    const [over, setOver] = useState(false);
    const [scrub, setScrub] = useState(false);
    const meta = AXIS[axis];
    const slot = draft.slots[axis];
    const rt = runtime[axis];
    const onDragOver = (e) => { if (!hasRef(e)) return; e.preventDefault(); e.dataTransfer.dropEffect = "copy"; setOver(true); };
    const onDrop = async (e) => {
      setOver(false);
      window.lisDragEnd();
      const ref = readRef(e);
      if (!ref) return;
      e.preventDefault();
      setScrub(false);
      const next = await dropInto(axis, ref);
      if (next && (next.status === "unusable" || next.status === "stale")) toast && toast(addedMessage(axis, next));
    };
    const dropProps = { onDragOver, onDragEnter: onDragOver, onDragLeave: () => setOver(false), onDrop };
    if (!slot) {
      return html`
        <button type="button" class=${"sim-slot vacant" + (over ? " over" : "")} ...${dropProps}
                onClick=${onPick} aria-label=${tr("{name}:尚未指定，點擊挑選參考", { name: meta.name })}>
          <div class="sim-slot-thumb"><span aria-hidden="true">＋</span></div>
          <div class="sim-slot-body">
            <div class="sim-slot-head"><${Icon} name=${meta.icon} size=${12} /><strong>${meta.name}</strong></div>
            <span class="sim-slot-note">${tr("拖曳或點擊挑選參考")}</span>
          </div>
        </button>`;
    }
    const status = rt ? rt.status : "resolving";
    const resolved = rt && rt.resolved;
    const ref = slot.ref;
    const label = refLabel(ref, resolved);
    const units = usableUnits(axis, resolved);
    const selectedId = meta.needs === "subject" ? slot.subject_id : meta.needs === "face" ? slot.face_id : null;
    const picking = status === "needs_subject";
    const chosen = selectedId != null && units.find(u => u.id === selectedId);
    const chooseUnit = (id) => {
      setSlot(axis, meta.needs === "face" ? { face_id: id } : { subject_id: id });
      setRuntime(axis, { status: "ready", message: null, code: null });
    };
    const note = status === "resolving" ? html`<span class="loading-indicator"><i></i>${(rt && rt.message) || tr("讀取中")}</span>`
      : picking ? html`<span class="sim-slot-status warn">${(rt && rt.message) || (meta.needs === "face" ? tr("有好幾張臉:點一張") : tr("有好幾位:點一位"))}</span>`
      : status === "unusable" || status === "stale" ? html`<span class="sim-slot-status bad">${(rt && rt.message) || tr("用不了,請換一張。")}</span>`
      : meta.needs && chosen ? html`<span class="sim-slot-status">${chosen.label}${units.length > 1 ? ` · ${tr("點框可換人")}` : ""}</span>`
      : null;
    return html`
      <div class=${`sim-slot ${status}` + (over ? " over" : "")} ...${dropProps} aria-label=${tr("{name}的參考", { name: meta.name })}>
        <div class="sim-slot-thumb" draggable="true" title=${tr("拖到另一格可以複製這個參考")}
             onDragStart=${(e) => window.lisDragStart(e, ref)} onDragEnd=${window.lisDragEnd}>
          <div class="comp-fit">
            <img src=${refThumb(ref, resolved)} alt=${label} draggable="false" />
            ${units.length ? html`<${SubjectBoxes} units=${units} selectedId=${selectedId} picking=${picking} onPick=${chooseUnit} />` : null}
          </div>
          ${ref.kind === "frame" ? html`<span class="sim-slot-ts">▶ ${fmtTime(ref.ts)}</span>` : null}
        </div>
        <div class="sim-slot-body">
          <div class="sim-slot-head">
            <${Icon} name=${meta.icon} size=${12} /><strong>${meta.name}</strong><span class="grow"></span>
            <button type="button" class="v2-icon-x" aria-label=${tr("移除{name}參考", { name: meta.name })} title=${tr("移除(不參考這一項)")}
                    onClick=${() => removeSlot(axis)}>×</button>
          </div>
          <span class="sim-slot-name" title=${label}>${label}</span>
          ${note}
          <details class="sim-direction"><summary>保留／改變這一軸</summary>
            <select aria-label=${`${meta.name}方向`} value=${slot.mode || "similar"}
              onChange=${e => setSlot(axis, { mode: e.target.value })}>
              <option value="similar">接近</option><option value="lock">保留（前 20%）</option><option value="differ">改變</option>
            </select>
            <label>權重 <input type="number" min="0.1" max="5" step="0.1" value=${slot.weight || 1}
              onChange=${e => setSlot(axis, { weight: Math.min(5, Math.max(.1, Number(e.target.value) || 1)) })} /></label>
          </details>
          ${picking && units.length ? html`
            <div class="sim-slot-units">
              ${units.map(u => html`<button key=${u.id} type="button" class="comp-unit-chip" onClick=${() => chooseUnit(u.id)}>${u.label}</button>`)}
            </div>` : null}
          ${ref.kind === "frame" && !scrub && status !== "resolving" ? html`
            <button type="button" class="btn-ghost small sim-slot-link" onClick=${() => setScrub(true)}>${tr("換一幀…")}</button>` : null}
        </div>
        ${scrub ? html`
          <${FrameScrubber} videoId=${ref.video_id} ts=${ref.ts} duration=${resolved && resolved.duration}
            onCancel=${() => setScrub(false)}
            onUse=${(t) => { setScrub(false); window.compositionAddFrame(axis, ref.video_id, t); }} />` : null}
      </div>`;
  }

  window.SimilarityConditions = function SimilarityConditions({ toast, compact = false }) {
    const { draft, runtime } = useStore();
    const [picker, setPicker] = useState(null);
    useEffect(() => {
      UI_AXES.forEach(axis => { if (draft.slots[axis] && !runtime[axis]) resolveSlot(axis); });
    }, []); // eslint-disable-line
    const filled = UI_AXES.filter(axis => draft.slots[axis]);
    const reuse = [];
    const seenReuse = new Set();
    filled.forEach(a => {
      const ref = draft.slots[a]?.ref;
      const k = ref && refKey(ref);
      if (k && !seenReuse.has(k)) { seenReuse.add(k); reuse.push({ ref, resolved: runtime[a] && runtime[a].resolved }); }
    });
    const blockers = filled.map(axis => {
      const rt = runtime[axis];
      const name = AXIS[axis].name;
      if (!rt || rt.status === "resolving") return null;
      if (rt.status === "needs_subject") return AXIS[axis].needs === "face" ? tr("{name}還沒選臉", { name }) : tr("{name}還沒選人", { name });
      if (rt.status === "unusable" || rt.status === "stale") return tr("{name}的參考用不了", { name });
      return null;
    }).filter(Boolean);
    const applied = draft.applied === true;
    return html`
      <div class="v2-fgroup sim-group">
        <div class="sim-group-head">
          ${compact ? null : html`<span class="v2-kicker grow">${tr("圖片相似")}</span>`}
          <span class="sim-apply-label">${applied ? tr("套用中") : tr("套用")}</span>
          <button type="button" class="switch" role="switch" aria-checked=${applied}
                  aria-label=${tr("套用圖片相似")} disabled=${!filled.length && !applied}
                  title=${!filled.length ? tr("先把至少一張照片或影片放進下面的格子") : applied ? tr("關掉:保留參考,圖庫回到一般條件") : tr("用這些參考排序圖庫")}
                  onClick=${() => window.compositionSetApplied(!applied)}><i></i></button>
        </div>
        <div class="sim-slots">
          ${UI_AXES.map(axis => html`<${SimilarSlot} key=${axis} axis=${axis} toast=${toast} onPick=${() => setPicker(axis)} />`)}
        </div>
        ${blockers.length ? html`<span class="v2-fnote sim-warn">${tr("{blockers}。處理好才會套用。", { blockers: blockers.join(CLAUSE_SEP) })}</span>` : null}
        <span class="v2-fnote dim">${tr("先依其他條件篩選，再比對已選參考。有搜尋文字時，比對前 500 筆相關結果。")}</span>
        ${filled.length ? html`
          <button type="button" class="btn-ghost small" style=${{ alignSelf: "flex-start" }}
                  onClick=${() => { UI_AXES.forEach(removeSlot); setDraft({ applied: false }); }}>${tr("清空參考")}</button>` : null}
        <${RecipeControls} toast=${toast} />
        ${picker ? html`<${Picker} axis=${picker} reuse=${reuse} videosEnabled=${true}
            onPick=${async (ref) => {
              const axis = picker;
              setPicker(null);
              const next = await dropInto(axis, ref);
              if (next && (next.status === "unusable" || next.status === "stale")) toast && toast(addedMessage(axis, next));
            }}
            onClose=${() => setPicker(null)} />` : null}
      </div>`;
  };

  // ---------- 一個槽 ----------
  function SubjectBoxes({ units, selectedId, picking, onPick }) {
    return units.filter(u => Array.isArray(u.bbox) && u.bbox.length === 4).map(u => {
      const [x0, y0, x1, y1] = u.bbox;
      const style = {
        left: `${Math.max(0, x0) * 100}%`, top: `${Math.max(0, y0) * 100}%`,
        width: `${Math.max(0.02, Math.min(1, x1) - Math.max(0, x0)) * 100}%`,
        height: `${Math.max(0.02, Math.min(1, y1) - Math.max(0, y0)) * 100}%`,
      };
      const on = u.id === selectedId;
      return html`
        <button key=${u.id} type="button" style=${style}
                class=${`comp-box${on ? " on" : ""}${picking ? " picking" : ""}`}
                aria-label=${on ? tr("{label}(已選)", { label: u.label }) : u.label} aria-pressed=${on}
                title=${u.label} onClick=${() => onPick(u.id)}><span>${u.label}</span></button>`;
    });
  }

  // ---------- 挑參考:搜圖庫,或複用別的槽已選的參考 ----------
  function Picker({ axis, reuse, videosEnabled, onPick, onClose }) {
    const [q, setQ] = useState("");
    const [media, setMedia] = useState("all");
    const [items, setItems] = useState(null);
    const [total, setTotal] = useState(0);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState(null);
    const [video, setVideo] = useState(null);       // 第二步:這支影片挑哪一幀
    const [frames, setFrames] = useState(null);
    const [jump, setJump] = useState("");
    const gen = useRef(0);
    const inputRef = useRef(null);
    const dialogRef = useRef(null);
    const meta = AXIS[axis];

    const search = useCallback(async (offset = 0, text = q) => {
      const my = ++gen.current;
      setLoading(true); setError(null);
      try {
        const params = new URLSearchParams({ media, limit: "60", offset: String(offset) });
        if (text.trim()) params.set("q", text.trim());
        const data = await api(`/api/search?${params}`);
        if (my !== gen.current) return;
        setTotal(data.total || 0);
        setItems(offset ? prev => (prev || []).concat(data.items || []) : (data.items || []));
      } catch (e) {
        if (my === gen.current) setError(e.message);
      } finally { if (my === gen.current) setLoading(false); }
    }, [q, media]);
    useEffect(() => { search(0); }, [media]); // eslint-disable-line
    useDialogFocus({
      open: true,
      containerRef: dialogRef,
      initialFocusRef: inputRef,
      onClose: () => { if (video) { setVideo(null); setFrames(null); } else onClose(); },
      restoreFocus: true,
    });

    const loadFrames = useCallback(async (v, around) => {
      setFrames(null);
      try {
        const list = await api(`/api/videos/${v.video_id}/frames?around=${encodeURIComponent(around || 0)}&limit=14`);
        setFrames(list);
      } catch (e) { setFrames([]); setError(e.message); }
    }, []);
    const chooseVideo = (v) => { setVideo(v); loadFrames(v, v.rep_ts || 0); };
    const parseTime = (s) => {
      const m = s.trim().match(/^(?:(\d+):)?(\d+)(?:\.(\d+))?$/);
      if (!m) return null;
      return Number(m[1] || 0) * 60 + Number(m[2]) + (m[3] ? Number(`0.${m[3]}`) : 0);
    };

    return html`
      <div ref=${dialogRef} class="modal-backdrop comp-picker-backdrop" role="dialog" aria-modal="true"
           aria-label=${tr("為「{name}」選參考", { name: meta.name })} onClick=${(e) => e.target === e.currentTarget && onClose()}>
        <div class="comp-picker">
          <header class="comp-picker-head">
            <div class="comp-picker-title">
              <span class="kicker">${tr("組合搜尋 · {name}", { name: meta.name })}</span>
              <strong>${video ? tr("{name}:挑一個抽樣幀", { name: video.name }) : tr("選一張照片或一幀當參考")}</strong>
            </div>
            ${video ? html`<button type="button" class="btn-secondary" onClick=${() => { setVideo(null); setFrames(null); }}>${tr("← 換一支")}</button>` : null}
            <span class="grow"></span>
            <button type="button" class="btn-icon btn-secondary" aria-label=${tr("關閉（Esc）")} title=${tr("關閉（Esc）")} onClick=${onClose}>
              <${Icon} name="close" size=${15} />
            </button>
          </header>
          ${video ? html`
            <div class="comp-picker-body">
              <div class="comp-picker-bar">
                <span class="mutetext">${tr("只能用已索引的抽樣幀;時間是實際的抽樣點。目前列出 {time} 附近。", { time: fmtTime(video.rep_ts || 0) })}</span>
                <span class="grow"></span>
                <form class="comp-jump" onSubmit=${(e) => { e.preventDefault(); const t = parseTime(jump); if (t != null) loadFrames(video, t); }}>
                  <input type="text" value=${jump} placeholder=${tr("跳到 分:秒")} aria-label=${tr("跳到時間")} onInput=${(e) => setJump(e.target.value)} />
                  <button type="submit" class="btn-secondary">${tr("列出附近")}</button>
                </form>
              </div>
              ${!frames ? html`<div class="loading-page"><span class="loading-indicator"><i></i>${tr("讀取抽樣幀…")}</span></div>`
                : !frames.length ? html`<div class="empty"><strong>${tr("這支影片還沒有索引的抽樣幀")}</strong><span>${tr("無法當參考。到設定頁補跑影片索引之後再來。")}</span></div>`
                : html`
                  <div class="comp-frame-grid">
                    ${frames.map(f => html`
                      <button key=${f.ts} type="button" class="comp-frame" title=${fmtTime(f.ts)}
                              onClick=${() => onPick({ kind: "frame", video_id: video.video_id, ts: f.ts })}>
                        <img src=${f.thumb_url} alt=${tr("抽樣幀 {time}", { time: fmtTime(f.ts) })} loading="lazy" />
                        <span>${fmtTime(f.ts)}${f.pose_count ? ` · ${tr("{n} 人", { n: f.pose_count })}` : ""}</span>
                      </button>`)}
                  </div>`}
            </div>`
          : html`
            <div class="comp-picker-body">
              <form class="comp-picker-bar" onSubmit=${(e) => { e.preventDefault(); search(0); }}>
                <input ref=${inputRef} type="search" value=${q} placeholder=${tr("搜尋圖庫(文字);留空就是最近的媒體")}
                       aria-label=${tr("搜尋圖庫")} onInput=${(e) => setQ(e.target.value)} />
                <button type="submit" class="btn-primary" disabled=${loading}>${tr("搜尋")}</button>
                <div class="seg" role="group" aria-label=${tr("媒體類型")}>
                  ${MEDIA.map(([k, name]) => html`
                    <label key=${k} class="seg-opt" title=${k === "video" && !videosEnabled ? tr("影片索引未啟用") : null}>
                      <input type="radio" name="comp-pick-media" checked=${media === k}
                             disabled=${k === "video" && !videosEnabled} onChange=${() => setMedia(k)} />${name}</label>`)}
                </div>
              </form>
              ${reuse.length ? html`
                <div class="comp-reuse" role="group" aria-label=${tr("複用其他槽的參考")}>
                  <span class="mutetext">${tr("複用其他槽的參考:")}</span>
                  ${reuse.map(r => html`
                    <button key=${refKey(r.ref)} type="button" class="comp-reuse-chip" title=${tr("{axes}槽用的 {label}", { axes: r.axes.join(LIST_SEP), label: r.label })}
                            onClick=${() => onPick(r.ref)}>
                      <img src=${refThumb(r.ref, r.meta)} alt="" />
                      <span>${r.label}</span><small>${r.axes.join(LIST_SEP)}</small>
                    </button>`)}
                </div>` : null}
              ${error ? html`<div class="notice err">${error}</div>` : null}
              ${!items ? html`<div class="loading-page"><span class="loading-indicator"><i></i>${tr("讀取中…")}</span></div>`
                : !items.length ? html`<div class="empty"><strong>${tr("沒有符合的媒體")}</strong><span>${tr("換個字詞,或把媒體類型切回「全部」。")}</span></div>`
                : html`
                  <div class="grid media-grid dens-comfy comp-pick-grid">
                    ${items.map(item => item.type === "video" ? html`
                      <button key=${`v${item.video_id}`} type="button" class="card comp-pick-card" title=${tr("{name}:挑一個抽樣幀", { name: item.name })}
                              onClick=${() => chooseVideo(item)}>
                        ${item.rep_ts != null
                          ? html`<${VideoThumbnail} videoId=${item.video_id} ts=${item.rep_ts} alt=${item.name} />`
                          : html`<div class="media-placeholder">▶</div>`}
                        <div class="card-badges"><span class="media-type-badge">▶ ${fmtTime(item.duration)}</span></div>
                        <div class="meta"><span class="name">${item.name}</span></div>
                      </button>` : html`
                      <button key=${`i${item.id}`} type="button" class="card comp-pick-card" title=${item.name}
                              onClick=${() => onPick({ kind: "image", image_id: item.id })}>
                        <img src=${imageThumbUrl(item.id, item)} loading="lazy" alt=${item.name} />
                        <div class="meta"><span class="name">${item.name}</span></div>
                      </button>`)}
                  </div>
                  ${items.length < total ? html`
                    <div class="comp-more">
                      <button type="button" class="btn-secondary" disabled=${loading} onClick=${() => search(items.length)}>
                        ${loading ? tr("讀取中…") : tr("再載入 60 筆({shown} / {total})", { shown: items.length.toLocaleString(), total: total.toLocaleString() })}
                      </button>
                    </div>` : null}`}
            </div>`}
        </div>
      </div>`;
  }

  // ---------- 搜尋條件 & 找法 ----------
  const conditionsOf = (d) => AXES.filter(axis => d.slots[axis]).map(axis => {
    const s = d.slots[axis];
    const reference = { ...s.ref };
    if (s.version) reference.version = s.version;
    if (AXIS[axis].needs === "subject" && s.subject_id != null) reference.subject_id = s.subject_id;
    if (AXIS[axis].needs === "face" && s.face_id != null) reference.face_id = s.face_id;
    return { axis, priority: s.priority, mode: s.mode || "similar", weight: s.weight || 1, reference };
  });
  const signatureOf = (d) => JSON.stringify({ c: conditionsOf(d), b: d.binding, m: d.media, f: d.filters || null, library: d.libraryQueries, excludeVideos: d.excludeReferenceVideos });
  const fmtN = (n) => (Number(n) || 0).toLocaleString();

  const requestRecipeName = () => new Promise(resolve => window.dispatchEvent(new CustomEvent("lis:recipe-name", { detail: { resolve } })));
  window.SearchRecipeNameDialog = function SearchRecipeNameDialog() {
    const [request, setRequest] = useState(null);
    const [name, setName] = useState("");
    const previousFocus = useRef(null);
    const formRef = useRef(null);
    const input = useRef(null);
    useEffect(() => {
      const show = e => { previousFocus.current = document.activeElement; setName(""); setRequest(e.detail); };
      window.addEventListener("lis:recipe-name", show);
      return () => window.removeEventListener("lis:recipe-name", show);
    }, []);
    const finish = value => { request.resolve(value); setRequest(null); previousFocus.current?.focus(); };
    useDialogFocus({
      open: Boolean(request),
      containerRef: formRef,
      initialFocusRef: input,
      onClose: () => finish(null),
      restoreFocus: false,
    });
    if (!request) return null;
    return html`<div class="modal-backdrop comp-picker-backdrop" role="dialog" aria-modal="true" aria-labelledby="recipe-name-title"
      onClick=${e => { if (e.target === e.currentTarget) finish(null); }}>
      <form ref=${formRef} class="comp-picker recipe-name-dialog" onSubmit=${e => { e.preventDefault(); if (name.trim()) finish(name.trim()); }}>
        <header class="comp-picker-head"><strong id="recipe-name-title">保存這個找法</strong></header>
        <div class="comp-picker-body"><label for="recipe-name-input">找法名稱</label>
          <input id="recipe-name-input" ref=${input} value=${name} maxLength="200" onInput=${e => setName(e.target.value)} />
          <p>保存參考、方向與篩選；重開時用目前資料庫重新搜尋。</p>
          <div class="sim-recipe-actions"><button type="button" class="btn-ghost" onClick=${() => finish(null)}>取消</button>
            <button type="submit" class="btn-primary" disabled=${!name.trim()}>確認保存</button></div>
        </div>
      </form></div>`;
  };
  async function saveCurrentRecipe(toast, reference = null, library = undefined) {
    const name = await requestRecipeName();
    if (name == null) return;
    if (reference) {
      // A simple current-frame search starts with one explicit overall axis.
      // Existing multi-axis recipes keep their own references.
      AXES.forEach(removeSlot);
      if (reference.kind === "frame") await window.compositionAddFrame("overall", reference.video_id, reference.ts);
      else await window.compositionAddReference("overall", reference);
    }
    const snapshot = window.compositionSnapshot();
    if (reference) snapshot.excludeReferenceVideos = reference.kind === "frame";
    if (lastMedia) snapshot.media = lastMedia;
    const out = await request("/api/search-recipes", { name, draft: snapshot, library: library === undefined ? lastLibrary : library });
    toast && toast(`已保存找法「${out.name}」；重開時使用目前的資料庫搜尋。`);
    window.dispatchEvent(new Event("lis:recipes"));
  }
  window.compositionSaveRecipe = saveCurrentRecipe;
  function RecipeControls({ toast }) {
    const { draft } = useStore();
    const [recipes, setRecipes] = useState([]);
    const [selected, setSelected] = useState("");
    const [busy, setBusy] = useState(false);
    const [message, setMessage] = useState("");
    const refresh = () => api("/api/search-recipes").then(r => setRecipes(r.items || [])).catch(e => setMessage(e.message));
    useEffect(() => { refresh(); window.addEventListener("lis:recipes", refresh); return () => window.removeEventListener("lis:recipes", refresh); }, []);
    const action = async fn => {
      setBusy(true); setMessage("");
      try { await fn(); } catch (e) { setMessage(e.message); } finally { setBusy(false); }
    };
    const restore = async () => {
      const result = await request(`/api/search-recipes/${selected}/restore`, {});
      previousSnapshot = window.compositionSnapshot();
      window.compositionRestore({ ...result.draft, libraryQueries: result.library, recipeScoped: true, applied: true });
      originSnapshot = window.compositionSnapshot();
      setMessage(`${result.explanation}${result.rules_changed ? " 模型／規則已更新。" : ""}${result.rebuilt_axes.length ? " 已由原檔重建暫存參考。" : ""}`);
      window.dispatchEvent(new Event("lis:composition-run"));
    };
    const direction = () => {
      if (!draft.slots.pose || !draft.slots.scene || runtime.pose?.status !== "ready" || runtime.scene?.status !== "ready") {
        setMessage("先在姿勢與場景兩格放入可用參考，並明確選好人物。缺少的軸不會自動補選。"); return;
      }
      if (!originSnapshot) originSnapshot = window.compositionSnapshot();
      previousSnapshot = window.compositionSnapshot();
      setSlot("pose", { mode: "lock" }); setSlot("scene", { mode: "differ" });
      setDraft({ applied: true });
      setMessage("保留姿勢前 20% 的已知候選，場景按差異排序；條件不會自動放寬。");
      window.dispatchEvent(new Event("lis:composition-run"));
    };
    const removeRecipe = async () => {
      const target = recipes.find(r => String(r.id) === String(selected));
      if (!target) return;
      if (!await window.v2Confirm({
        title: tr("刪除已保存的找法"),
        message: tr("刪除找法「{name}」？此操作無法復原。", { name: target.name }),
        confirmLabel: tr("刪除"),
        danger: true,
      })) return;
      await del(`/api/search-recipes/${selected}`);
      setSelected("");
      toast && toast(tr("已刪除找法「{name}」", { name: target.name }));
      window.dispatchEvent(new Event("lis:recipes"));
    };
    const mediaLabel = (MEDIA.find(([k]) => k === draft.media) || [null, draft.media])[1];
    const originRef = originSnapshot && Object.values(originSnapshot.slots || {})[0]?.ref;
    return html`<div class="sim-recipes">
      <div class="sim-recipe-actions">
        <button type="button" class="btn-secondary small" disabled=${busy || !Object.keys(draft.slots).length} onClick=${() => action(() => saveCurrentRecipe(toast))}>保存這個找法</button>
        <button type="button" class="btn-secondary small" disabled=${busy || !draft.slots.pose || !draft.slots.scene || runtime.pose?.status !== "ready" || runtime.scene?.status !== "ready"}
          title="須先指定可用的姿勢、場景及人物；缺少的軸不會自動補選" onClick=${direction}>保持姿勢，換場景</button>
        ${originSnapshot ? html`<button type="button" class="btn-ghost small" onClick=${() => { window.compositionRestore(originSnapshot); window.dispatchEvent(new Event("lis:composition-run")); }}>回原點</button>` : null}
        ${previousSnapshot ? html`<button type="button" class="btn-ghost small" onClick=${() => { window.compositionRestore(previousSnapshot); window.dispatchEvent(new Event("lis:composition-run")); }}>上一跳</button>` : null}
      </div>
      ${originRef ? html`<div class="sim-recipe-origin"><img src=${refThumb(originRef)} alt="最初參考" /><span>最初參考${originRef.kind === "frame" ? ` · ${Number(originRef.ts).toFixed(3)} 秒` : ""}</span></div>` : null}
      <label class="sim-recipe-picker"><span>已保存的找法</span>
        <select value=${selected} onChange=${e => setSelected(e.target.value)}>
          <option value="">${recipes.length ? "選擇找法…" : "尚未保存任何找法"}</option>
          ${recipes.map(r => html`<option key=${r.id} value=${r.id}>${r.name}</option>`)}
        </select>
      </label>
      <div class="sim-recipe-actions">
        <button type="button" class="btn-secondary small" disabled=${busy || !selected} onClick=${() => action(restore)}>重新搜尋這個找法</button>
        ${selected ? html`<button type="button" class="btn-ghost small danger" disabled=${busy} onClick=${() => action(removeRecipe)}>刪除</button>` : null}
      </div>
      ${draft.recipeScoped ? html`<div class="sim-recipe-scope"><span>使用保存時的搜尋範圍 · ${mediaLabel}</span> <button type="button" class="btn-ghost small" onClick=${() => setDraft({ libraryQueries: undefined, recipeScoped: false })}>改用目前範圍</button></div>` : null}
      ${message ? html`<p class="sim-recipe-msg" role="status">${message}</p>` : null}
    </div>`;
  }

  // ---------- V2 圖庫右側「以圖找 · 微調」抽屜(design_handoff v2 §1) ----------
  // 抽屜只管草稿(參考、主要／次要、人物綁定);實際的組合查詢由圖庫呼叫
  // compositionSearch() 取結果,排進自己的時間軸。完整的槽位設定仍在 #composition。
  // opts.library:圖庫目前條件的查詢字串(每個比對範圍一段);有給就只在圖庫篩得出
  // 來的媒體裡排序,媒體類型也跟圖庫走,裸露篩選已經在查詢字串裡。
  window.compositionSearch = async (limit = LIMIT_STEP, opts = {}) => {
    const filled = AXES.filter(axis => draft.slots[axis]);
    if (!filled.length) throw compError("empty", tr("還沒有參考圖。"));
    const bad = filled.find(axis => !runtime[axis] || runtime[axis].status !== "ready");
    if (bad) {
      const rt = runtime[bad];
      if (!rt) resolveSlot(bad);
      const name = AXIS[bad].name;
      throw compError("not_ready",
        !rt || rt.status === "resolving" ? tr("{name}還在讀取,到「更多條件 › 圖片相似」處理。", { name })
        : rt.status === "needs_subject" ? tr("{name}還沒選人,到「更多條件 › 圖片相似」處理。", { name })
        : tr("{name}的參考用不了,到「更多條件 › 圖片相似」處理。", { name }), bad);
    }
    if (!originSnapshot) originSnapshot = JSON.parse(JSON.stringify(draft));
    const library = Array.isArray(draft.libraryQueries) ? draft.libraryQueries
      : Array.isArray(opts.library) && opts.library.length ? opts.library : null;
    lastLibrary = library;
    lastMedia = draft.recipeScoped ? draft.media : opts.media || draft.media;
    const searched = JSON.parse(JSON.stringify(draft));
    searched.media = lastMedia; searched.libraryQueries = library; searched.recipeScoped = true;
    const data = await request("/api/composition/search", {
      conditions: conditionsOf(draft), person_binding: draft.binding,
      media: lastMedia,
      filters: library ? null : filtersActive(draft.filters) ? draft.filters : null,
      library: library ? { queries: library } : null,
      exclude_reference_videos: draft.excludeReferenceVideos === true,
      limit: Math.min(LIMIT_MAX, Math.max(1, limit)),
    });
    if (lastExplorationSnapshot && signatureOf(lastExplorationSnapshot) !== signatureOf(searched)) previousSnapshot = lastExplorationSnapshot;
    lastExplorationSnapshot = searched; persistExploration();
    return data;
  };
  // 重整頁面後 runtime 是空的:圖庫一掛上就把有參考的槽 resolve 一次。
  window.compositionEnsureResolved = () => {
    AXES.forEach(axis => { if (draft.slots[axis] && !runtime[axis]) resolveSlot(axis); });
  };
  // 「套用」開著且至少有一槽都準備好了,圖庫才改用相似排序。
  window.compositionReady = () => {
    const filled = AXES.filter(axis => draft.slots[axis]);
    return filled.length > 0 && filled.every(axis => runtime[axis] && runtime[axis].status === "ready");
  };
  window.compositionSignature = () => signatureOf(draft);
  window.compositionClear = () => { AXES.forEach(removeSlot); };

  // 圖庫的上一頁:套用中的相似條件算一頁。key 只看使用者放了什麼(參考、主次、綁定、
  // 篩選),resolve 回來補上的 subject/version 不算 —— 否則讀取完成也會多出一頁。
  window.compositionHistoryKey = () => {
    if (!draft.applied || !AXES.some(axis => draft.slots[axis])) return null;
    const slots = {};
    AXES.forEach(axis => {
      const s = draft.slots[axis];
      if (s) slots[axis] = refKey(s.ref) + "|" + s.priority + "|" + (s.mode || "similar") + "|" + (s.weight || 1);
    });
    return JSON.stringify({ slots, b: draft.binding, m: draft.media, f: draft.filters || null, library: draft.libraryQueries, excludeVideos: draft.excludeReferenceVideos });
  };
  window.compositionSnapshot = () => JSON.parse(JSON.stringify(draft));
  // 按返回/前進時把草稿換回那一頁的樣子。換掉的參考幀不 release:前進時可能又要用到。
  window.compositionRestore = (snap) => {
    if (!snap || !snap.slots) return;
    const before = draft.slots;
    draft = { ...draft, slots: { ...snap.slots }, binding: snap.binding || "same",
              media: snap.media || "all", filters: cleanFilters(snap.filters), applied: snap.applied === true,
              libraryQueries: snap.libraryQueries, recipeScoped: snap.recipeScoped === true, excludeReferenceVideos: snap.excludeReferenceVideos === true };
    persist();
    AXES.forEach(axis => {
      const was = before[axis], now = draft.slots[axis];
      if (!now) { delete runtime[axis]; return; }
      if (!was || refKey(was.ref) !== refKey(now.ref) || was.version !== now.version ||
          was.subject_id !== now.subject_id || was.face_id !== now.face_id || !runtime[axis]) resolveSlot(axis);
    });
    notify();
  };

  // ---------- 詳細檢視的「找相似」(design_handoff_image_viewer_similar) ----------
  // 整張 vs 挑元素互斥。整張 = overall 軸、參考永遠是目前這張,不寫進草稿,按
  // 「在圖庫看全部結果」才放進 overall 槽。挑元素 = 草稿裡 person/pose/clothing/scene
  // 四槽只存在這次詳細檢視中；關閉或從圖庫換張就重新開始。
  // 在相似結果列裡繼續探索時仍可組合不同照片，按「在圖庫看全部結果」才寫入共用草稿。
  const PART_AXES = ["person", "pose", "clothing", "scene"];
  const PART_BLURB = {
    person: tr("同一張臉"), pose: tr("身體姿態"), clothing: tr("上／下半身穿著"), scene: tr("地點與背景，人物已排除"),
  };
  const DIRS = [
    ["similar", tr("接近"), tr("越像排越前面")],
    ["lock", tr("保留"), tr("這一項要在前 20% 像才留下")],
    ["differ", tr("改變"), tr("這一項要不像")],
  ];
  const dirName = (mode) => (DIRS.find(d => d[0] === mode) || DIRS[0])[1];
  const PREVIEW_LIMIT = 24;
  const isImageRef = (ref, imageId) => ref && ref.kind === "image" && Number(ref.image_id) === Number(imageId);

  // 這張圖裡的人:姿勢/衣著認人物(subject),人物軸認臉;連得上的臉算同一位。
  // 編號照姿態偵測的順序,只有臉的人排最後。三根人物軸都用不了的不列。
  function viewerPeople(resolved) {
    if (!resolved) return [];
    const ax = resolved.axes || {};
    const usable = (axis, p) => {
      const a = ax[axis];
      if (!a || !a.available) return false;
      return AXIS[axis].needs === "face" ? p.face_id != null && (a.faces || []).includes(p.face_id)
        : p.subject_id != null && (a.subjects || []).includes(p.subject_id);
    };
    const people = [...(resolved.subjects || [])].sort((a, b) => a.person_idx - b.person_idx)
      .map(s => ({ subject_id: s.subject_id, face_id: s.face_id == null ? null : s.face_id, bbox: s.bbox }));
    (resolved.faces || []).filter(f => f.subject_id == null)
      .forEach(f => people.push({ subject_id: null, face_id: f.face_id, bbox: f.bbox }));
    return people
      .map(p => ({ ...p, ok: { person: usable("person", p), pose: usable("pose", p), clothing: usable("clothing", p) } }))
      .filter(p => p.ok.person || p.ok.pose || p.ok.clothing)
      .map((p, i) => ({ ...p, n: i + 1 }));
  }
  const unitOf = (axis, p) => AXIS[axis].needs === "face" ? p.face_id : p.subject_id;
  const slotUnit = (axis, slot) => !slot ? null : AXIS[axis].needs === "face" ? slot.face_id : slot.subject_id;

  window.useViewerSimilar = function useViewerSimilar({ imageId, sessionId = imageId, open, scope, say }) {
    const session = useRef(null);
    const [, redraw] = useState(0);
    if (!session.current || session.current.id !== sessionId) {
      session.current = { id: sessionId, draft: blankDraft(), runtime: {}, active: true };
    }
    const store = session.current;
    const { draft, runtime } = store;
    const change = (fn) => {
      if (session.current !== store || !store.active) return;
      fn(); redraw(n => n + 1);
    };
    const setSlot = (axis, patch) => change(() => {
      store.draft = { ...store.draft, slots: { ...store.draft.slots,
        [axis]: { ...(store.draft.slots[axis] || {}), ...patch } } };
    });
    const setRuntime = (axis, patch) => change(() => {
      store.runtime = { ...store.runtime, [axis]: { ...store.runtime[axis], ...patch } };
    });
    const removeSlot = (axis) => change(() => {
      const slots = { ...store.draft.slots }, nextRuntime = { ...store.runtime };
      delete slots[axis]; delete nextRuntime[axis];
      store.draft = { ...store.draft, slots }; store.runtime = nextRuntime;
    });
    const restoreParts = (saved) => change(() => {
      store.draft = { ...store.draft, slots: { ...store.draft.slots, ...saved.slots } };
      store.runtime = { ...store.runtime, ...saved.runtime };
    });
    useEffect(() => {
      store.active = true;
      return () => { store.active = false; };
    }, [store]);
    const [resolveResult, setResolveResult] = useState(null);
    const resolved = resolveResult && resolveResult.imageId === imageId ? resolveResult.value : null;
    const resolveError = resolveResult && resolveResult.imageId === imageId ? resolveResult.error : null;
    const [mode, setModeState] = useState("whole");
    const [scopeOn, setScopeOn] = useState(true);
    const [pickFocus, setPickFocus] = useState(null);     // 剛按「用這張」而要選人的那一列
    const [pickSkip, setPickSkip] = useState(() => new Set());  // Esc 取消等待選人的列
    const [dirOpen, setDirOpen] = useState(null);
    const [preview, setPreview] = useState(null);         // { key, items, total }
    const [previewLoading, setPreviewLoading] = useState(false);
    const [previewError, setPreviewError] = useState(null);

    useEffect(() => {
      setModeState("whole"); setScopeOn(true);
      setPreview(null); setPreviewLoading(false); setPreviewError(null);
    }, [store]);
    useEffect(() => {
      let alive = true;
      setResolveResult(null);
      setPickFocus(null); setPickSkip(new Set()); setDirOpen(null);
      request("/api/composition/resolve", { kind: "image", image_id: Number(imageId) })
        .then(r => { if (alive) setResolveResult({ imageId, value: r }); })
        .catch(e => { if (alive) setResolveResult({ imageId, error: e.message || tr("無法讀取這個參考。") }); });
      return () => { alive = false; };
    }, [imageId]);

    const people = viewerPeople(resolved);
    const filled = PART_AXES.filter(axis => draft.slots[axis]);
    const statusOf = (axis) => draft.slots[axis] ? (runtime[axis] ? runtime[axis].status : "resolving") : null;
    const pending = filled.filter(axis => statusOf(axis) === "needs_subject");
    const thisPending = pending.filter(axis => isImageRef(draft.slots[axis].ref, imageId) && !pickSkip.has(axis));
    const pickFor = !open || mode !== "parts" ? null
      : thisPending.includes(pickFocus) ? pickFocus : (thisPending[0] || null);

    const overall = resolved && resolved.axes && resolved.axes.overall;
    const wholeOk = Boolean(overall && overall.available);
    const broken = filled.filter(axis => ["unusable", "stale"].includes(statusOf(axis)));
    const resolving = filled.some(axis => statusOf(axis) === "resolving");
    const valid = mode === "whole" ? wholeOk
      : filled.length > 0 && !pending.length && !broken.length && !resolving;
    const blocker = mode === "whole"
      ? (resolveError || (resolved && !wholeOk ? (overall && overall.reason) || tr("這張還沒有整體特徵。") : ""))
      : pending.length ? tr("{names}還沒選人 · {how}", {
          names: pending.map(a => AXIS[a].name).join(LIST_SEP),
          how: pending.some(a => isImageRef(draft.slots[a].ref, imageId)) ? tr("在圖上點一位") : tr("回到那張或換成這張") })
      : broken.length ? tr("{names}的參考用不了 · 換成這張或移除", { names: broken.map(a => AXIS[a].name).join(LIST_SEP) })
      : "";

    // 送出去的條件:挑元素只送四槽(草稿裡可能還有圖庫用過的 overall)。
    const wholeCondition = () => {
      const reference = { kind: "image", image_id: Number(imageId) };
      if (resolved && resolved.version) reference.version = resolved.version;
      return [{ axis: "overall", priority: "primary", mode: "similar", weight: 1, reference }];
    };
    const conditions = !valid ? null : mode === "whole" ? wholeCondition()
      : conditionsOf(draft).filter(c => PART_AXES.includes(c.axis));
    const scoped = scopeOn && Boolean(scope);
    const library = scoped && Array.isArray(scope.queries) && scope.queries.length ? scope.queries : null;
    const media = (scoped && scope.media) || "all";
    const previewKey = conditions ? JSON.stringify({ conditions, b: draft.binding, library, media }) : null;

    // 條件一改就重查(debounce),結果列與「在圖庫看全部結果」的張數都用這一次。
    useEffect(() => {
      if (!open || !previewKey) return;
      let alive = true;
      setPreviewLoading(true); setPreviewError(null);
      const timer = setTimeout(() => {
        request("/api/composition/search", {
          conditions, person_binding: draft.binding,
          media,
          filters: library ? null : filtersActive(draft.filters) ? draft.filters : null,
          library: library ? { queries: library } : null,
          exclude_reference_videos: false, limit: PREVIEW_LIMIT,
        }).then(data => { if (alive) setPreview({ key: previewKey, items: data.items || [], total: data.total || 0 }); })
          .catch(e => { if (alive) { setPreview(null); setPreviewError(e.message || tr("比對失敗")); } })
          .finally(() => { if (alive) setPreviewLoading(false); });
      }, 250);
      return () => { alive = false; clearTimeout(timer); };
    }, [open, previewKey]); // eslint-disable-line

    // ---- 動作 ----
    const usePart = async (axis) => {
      if (!resolved || !store.active || session.current !== store) return;
      const before = draft.slots[axis];
      const slot = { ref: { kind: "image", image_id: Number(imageId) }, priority: "primary",
        mode: before?.mode || "similar", weight: before?.weight || 1 };
      const [next, rt] = slotFromResolved(axis, slot, resolved);
      change(() => {
        store.draft = { ...store.draft, slots: { ...store.draft.slots, [axis]: next } };
        store.runtime = { ...store.runtime, [axis]: rt };
      });
      setPickSkip(s => { const n = new Set(s); n.delete(axis); return n; });
      if (rt && rt.status === "needs_subject") setPickFocus(axis);
      else if (rt && (rt.status === "unusable" || rt.status === "stale")) say(addedMessage(axis, rt));
      if (before && !isImageRef(before.ref, imageId)) say(tr("「{name}」換成這張", { name: AXIS[axis].name }));
    };
    const removePart = (axis) => { removeSlot(axis); if (dirOpen === axis) setDirOpen(null); };
    const choosePerson = (axis, person) => {
      const id = unitOf(axis, person);
      if (id == null || !person.ok[axis]) {
        say(axis === "person" ? tr("這一位看不到臉，人物用不了") : tr("這一位的{name}用不了", { name: AXIS[axis].name }));
        return;
      }
      setSlot(axis, AXIS[axis].needs === "face" ? { face_id: id } : { subject_id: id });
      setRuntime(axis, { status: "ready", message: null, code: null });
      if (pickFocus === axis) setPickFocus(null);
    };
    const pickBox = (person) => { if (pickFor) choosePerson(pickFor, person); };
    const cancelPick = () => {
      if (!pickFor) return false;
      setPickSkip(s => new Set(s).add(pickFor));
      return true;
    };
    const setMode = (next) => {
      if (next === mode) return;
      setModeState(next);
      if (next !== "whole") return;
      const cleared = PART_AXES.filter(axis => draft.slots[axis]);
      if (!cleared.length) return;
      const saved = { slots: { ...draft.slots }, runtime: { ...runtime } };
      PART_AXES.forEach(axis => { if (draft.slots[axis]) removeSlot(axis); });
      setDirOpen(null);
      say(tr("已清掉 {n} 項元素條件", { n: cleared.length }), () => {
        if (!store.active || session.current !== store) return;
        restoreParts(saved);
        setModeState("parts");
      });
    };
    const clearParts = () => {
      const cleared = PART_AXES.filter(axis => draft.slots[axis]);
      if (!cleared.length) return;
      const saved = { slots: { ...draft.slots }, runtime: { ...runtime } };
      cleared.forEach(removeSlot);
      setDirOpen(null);
      say(tr("已清空條件"), () => restoreParts(saved));
    };
    // 「在圖庫看全部結果」:草稿換成這次的條件、打開套用,圖庫接手(在別頁時 App 跳回圖庫)。
    const apply = async () => {
      if (!valid || !store.active || session.current !== store) return false;
      // 先清圖庫篩選(它會順手關掉套用),再放條件、打開套用。
      if (!scopeOn && scope && scope.clear) scope.clear();
      const slots = mode === "whole" ? { overall: slotFromResolved("overall", {
        ref: { kind: "image", image_id: Number(imageId) }, priority: "primary", mode: "similar", weight: 1,
      }, resolved)[0] } : { ...draft.slots };
      window.compositionRestore({ ...draft, slots, applied: true,
        libraryQueries: undefined, recipeScoped: false, excludeReferenceVideos: false });
      window.dispatchEvent(new Event("lis:composition-run"));
      return true;
    };

    // ---- 給畫面用的列 ----
    const rows = PART_AXES.map(axis => {
      const meta = AXIS[axis];
      const slot = draft.slots[axis];
      const status = statusOf(axis);
      const rt = runtime[axis];
      const isThis = Boolean(slot) && isImageRef(slot.ref, imageId);
      const isOther = Boolean(slot) && !isThis;
      const ax = resolved && resolved.axes && resolved.axes[axis];
      const unavailable = Boolean(resolved) && !(ax && ax.available);
      const chosenId = slotUnit(axis, slot);
      const chosen = meta.needs && chosenId != null ? people.find(p => unitOf(axis, p) === chosenId) : null;
      const otherMeta = isOther && rt && rt.resolved;
      const otherName = isOther ? refLabel(slot.ref, otherMeta) : "";
      const otherIdx = isOther && meta.needs && chosenId != null && otherMeta
        ? (meta.needs === "face"
            ? (otherMeta.faces || []).findIndex(f => f.face_id === chosenId)
            : [...(otherMeta.subjects || [])].sort((a, b) => a.person_idx - b.person_idx).findIndex(s => s.subject_id === chosenId))
        : -1;
      let note;
      if (!slot) note = unavailable ? (ax && ax.reason) || (axis === "person" ? tr("這張看不到臉") : tr("這張用不了")) : PART_BLURB[axis];
      else if (status === "resolving") note = tr("讀取中…");
      else if (status === "unusable" || status === "stale") note = (rt && rt.message) || tr("用不了，請換一張。");
      else if (isThis) note = !meta.needs || people.length <= 1 ? tr("這張")
        : chosen ? tr("這張 · 第 {n} 位", { n: chosen.n }) : tr("在圖上點一位，或從下面選");
      else note = tr("來自 {name}", { name: otherName }) + (otherIdx >= 0 ? " · " + tr("第 {n} 位", { n: otherIdx + 1 }) : "")
        + (status === "needs_subject" ? " · " + tr("還沒選人") : "");
      const dir = slot ? slot.mode || "similar" : "similar";
      return {
        axis, name: meta.name, icon: meta.icon, note, slot, status, isThis, isOther,
        filled: Boolean(slot), picking: pickFor === axis,
        warn: status === "needs_subject" || status === "unusable" || status === "stale",
        off: !slot && (unavailable || !resolved),
        thumb: isOther ? refThumb(slot.ref, otherMeta) : null,
        otherName,
        chips: isThis && meta.needs && people.length > 1 ? people.map(p => ({
          person: p, n: p.n, on: chosenId != null && unitOf(axis, p) === chosenId, off: !p.ok[axis],
          label: tr("第 {n} 位", { n: p.n }) + (!p.ok[axis] ? " · " + (axis === "person" ? tr("看不到臉") : tr("用不了")) : ""),
        })) : [],
        dir, dirOpen: Boolean(slot) && (dirOpen === axis || dir !== "similar"),
        dirLabel: tr("比對方式：{mode}", { mode: dirName(dir) }), canSwap: Boolean(ax && ax.available),
      };
    });

    // 舞台上的人物框:挑元素、而且有需要人物的列用的是這張時才出現。
    const showBoxes = open && mode === "parts" && people.length > 0
      && rows.some(r => r.isThis && AXIS[r.axis].needs);
    const boxes = !showBoxes ? [] : people.filter(p => Array.isArray(p.bbox) && p.bbox.length === 4).map(p => ({
      person: p, n: p.n,
      chosen: rows.some(r => r.isThis && AXIS[r.axis].needs && slotUnit(r.axis, r.slot) === unitOf(r.axis, p)),
      disabled: Boolean(pickFor) && !p.ok[pickFor],
    }));

    const fresh = preview && preview.key === previewKey ? preview : null;
    const stripLabel = mode === "whole" ? tr("整張") : filled.map(axis => {
      const s = draft.slots[axis];
      const other = !isImageRef(s.ref, imageId);
      const m = s.mode || "similar";
      return AXIS[axis].name
        + (other ? `（${refLabel(s.ref, runtime[axis] && runtime[axis].resolved)}）` : "")
        + (m === "lock" ? "・" + tr("保留") : m === "differ" ? "・" + tr("改變") : "");
    }).join(" ＋ ");

    return {
      mode, setMode, valid, blocker, rows, people, pickFor, boxes, resolved, resolveError,
      usePart, removePart, choosePerson, pickBox, cancelPick,
      setDir: (axis, m) => setSlot(axis, { mode: m }), openDir: setDirOpen,
      clearParts, canClear: mode === "parts" && filled.length > 0, filledCount: filled.length,
      scopeOn, toggleScope: () => setScopeOn(v => !v),
      scopeAvailable: Boolean(scope && scope.label), scopeLabel: scope ? scope.label : "",
      apply,
      preview: fresh, previewLoading, previewError, stripLabel,
      stripOn: open && valid,
    };
  };

  // 實心勾:圓/方底 + 透出底色的勾。Icon 只有線條,這兩個另外畫。
  const CheckFill = ({ size = 17, square = false }) => html`
    <svg width=${size} height=${size} viewBox="0 0 24 24" aria-hidden="true">
      ${square ? html`<rect x="3" y="3" width="18" height="18" rx="4" fill="currentColor" />`
        : html`<circle cx="12" cy="12" r="10" fill="currentColor" />`}
      <path d="M7.5 12.2l3 3 6-6.4" fill="none" stroke="var(--panel)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" />
    </svg>`;

  window.ViewerSimilarPanel = function ViewerSimilarPanel({ sim, imageId, fileName, onClose, onApplied }) {
    const countLabel = sim.preview ? fmtN(sim.preview.total) : sim.previewLoading ? "…" : "—";
    return html`
      <aside class="vw-panel" aria-label=${tr("找相似")}>
        <div class="vw-panel-head">
          <span class="vw-panel-title">${tr("找相似")}</span>
          <span class="grow"></span>
          <button type="button" class="vw-panel-x" title=${tr("收起 (Esc)")} aria-label=${tr("收起")} onClick=${onClose}>
            <${Icon} name="close" size=${14} /></button>
        </div>
        <div class="vw-panel-body vw-sim-body">
          <div class="vw-modes" role="radiogroup" aria-label=${tr("比對方式")}>
            ${[["whole", tr("整張"), "image"], ["parts", tr("挑元素"), "grid"]].map(([k, label, icon]) => html`
              <button key=${k} type="button" role="radio" aria-checked=${sim.mode === k}
                      class=${"vw-mode" + (sim.mode === k ? " on" : "")} onClick=${() => sim.setMode(k)}>
                <${Icon} name=${icon} size=${14} />${label}</button>`)}
          </div>

          ${sim.mode === "whole" ? html`
            <div class="vw-whole">
              <div class="vw-whole-card">
                <img src=${imageThumbUrl(imageId)} alt="" />
                <span class="vw-whole-text">
                  <span>${tr("整張看起來像這張")}</span>
                  <span class="vw-sub">${fileName}</span>
                </span>
                <span class="vw-accent"><${CheckFill} /></span>
              </div>
            </div>` : html`
            <div class="vw-parts">
              <p class="vw-help">${tr("各項可使用不同照片作為參考。")}</p>
              ${sim.rows.map(r => html`
                <div key=${r.axis} class=${"vw-row" + (r.filled ? " filled" : "") + (r.picking ? " picking" : "") + (r.off ? " off" : "") + (r.warn ? " warn" : "")}>
                  <button type="button" class="vw-row-main" disabled=${r.off} aria-pressed=${r.isThis}
                          title=${r.off ? r.note : r.isThis ? tr("不用這張的{name}", { name: r.name }) : r.isOther ? "" : tr("用這張的{name}", { name: r.name })}
                          onClick=${() => { if (r.isOther) return; if (r.isThis) sim.removePart(r.axis); else sim.usePart(r.axis); }}>
                    <span class="vw-row-icon"><${Icon} name=${r.icon} size=${16} /></span>
                    <span class="vw-row-text">
                      <span class="vw-row-name">${r.name}</span>
                      <span class="vw-row-note">${r.note}</span>
                    </span>
                    ${r.isOther ? html`<img class="vw-row-src" src=${r.thumb} alt=${r.otherName} />`
                      : r.isThis ? html`<span class="vw-accent"><${CheckFill} size=${18} /></span>`
                      : html`<span class="vw-row-empty"><${Icon} name="circle" size=${18} /></span>`}
                  </button>
                  ${r.isOther ? html`
                    <div class="vw-row-sub">
                      <button type="button" class="vw-swap" disabled=${!r.canSwap} title=${r.canSwap ? "" : tr("這張用不了這一項")}
                              onClick=${() => sim.usePart(r.axis)}><${Icon} name="swap" size=${12} />${tr("換成這張")}</button>
                      <button type="button" class="vw-ghost-sm" onClick=${() => sim.removePart(r.axis)}>${tr("移除")}</button>
                    </div>` : null}
                  ${r.chips.length ? html`
                    <div class="vw-row-sub wrap" role="group" aria-label=${tr("選一位")}>
                      ${r.chips.map(c => html`
                        <button key=${c.n} type="button" class=${"vw-chip" + (c.on ? " on" : "")} disabled=${c.off}
                                aria-pressed=${c.on} title=${c.off ? (r.axis === "person" ? tr("背影或臉太小") : tr("這一位在這一項量不到")) : ""}
                                onClick=${() => sim.choosePerson(r.axis, c.person)}>${c.label}</button>`)}
                    </div>` : null}
                  ${r.filled && !r.dirOpen ? html`
                    <button type="button" class="vw-dir-toggle" title=${tr("調整這一項怎麼比對")} onClick=${() => sim.openDir(r.axis)}>
                      <${Icon} name="more" size=${14} />${r.dirLabel}</button>` : null}
                  ${r.dirOpen ? html`
                    <div class="vw-row-sub vw-dir">
                      <span>${tr("這一項要")}</span>
                      <div class="vw-dir-seg">
                        ${DIRS.map(([k, label, title]) => html`
                          <button key=${k} type="button" aria-pressed=${r.dir === k} title=${title}
                                  class=${r.dir === k ? "on" : ""} onClick=${() => sim.setDir(r.axis, k)}>${label}</button>`)}
                      </div>
                    </div>` : null}
                </div>`)}
            </div>`}

          ${sim.scopeAvailable ? html`
            <button type="button" class="vw-scope" aria-pressed=${sim.scopeOn} onClick=${sim.toggleScope}>
              <span class=${sim.scopeOn ? "vw-accent" : "vw-dim"}>
                ${sim.scopeOn ? html`<${CheckFill} square />` : html`<${Icon} name="square" size=${17} />`}</span>
              <span class="vw-scope-text">
                <span>${tr("只在圖庫目前的篩選內找")}</span>
                <span class="vw-sub">${sim.scopeLabel}</span>
              </span>
            </button>` : null}
        </div>
        <div class="vw-panel-foot">
          ${sim.blocker ? html`<span class="vw-blocker"><${Icon} name="hand" size=${13} />${sim.blocker}</span>` : null}
          <div class="vw-foot-row">
            ${sim.canClear ? html`<button type="button" class="vw-ghost" onClick=${sim.clearParts}>${tr("清空")}</button>` : null}
            <button type="button" class="vw-apply" disabled=${!sim.valid}
                    onClick=${async () => { if (await sim.apply()) onApplied && onApplied(); }}>
              <span>${tr("在圖庫看全部結果")}</span><span class="vw-apply-n">${sim.valid ? countLabel : ""}</span>
            </button>
          </div>
        </div>
      </aside>`;
  };

  // 舞台上的人物框(疊在圖片框裡,bbox 是 0–1 正規化座標)。
  window.ViewerSubjectBoxes = function ViewerSubjectBoxes({ sim }) {
    if (!sim.boxes.length) return null;
    const pickName = sim.pickFor ? AXIS[sim.pickFor].name : "";
    return html`
      ${sim.boxes.map(b => {
        const [x0, y0, x1, y1] = b.person.bbox;
        const style = {
          left: `${Math.max(0, x0) * 100}%`, top: `${Math.max(0, y0) * 100}%`,
          width: `${Math.max(0.02, Math.min(1, x1) - Math.max(0, x0)) * 100}%`,
          height: `${Math.max(0.02, Math.min(1, y1) - Math.max(0, y0)) * 100}%`,
        };
        return html`
          <button key=${b.n} type="button" style=${style}
                  class=${"vw-box" + (b.chosen ? " chosen" : "") + (sim.pickFor ? " picking" : "") + (b.disabled ? " disabled" : "")}
                  title=${sim.pickFor ? tr("用第 {n} 位的{name}", { n: b.n, name: pickName }) : tr("第 {n} 位", { n: b.n })}
                  onClick=${() => sim.pickBox(b.person)}>
            <span>${tr("第 {n} 位", { n: b.n })}</span>
          </button>`;
      })}
      ${sim.pickFor ? html`<span class="vw-pick-hint">${tr("點一位，用他的{name}", { name: pickName })}</span>` : null}`;
  };

  // 舞台下方的相似結果列。點一張 = 以它為新起點。
  window.ViewerSimilarStrip = function ViewerSimilarStrip({ sim, onOpen }) {
    if (!sim.stripOn) return null;
    let showScores = false;
    try { showScores = localStorage.getItem("lis.showSearchScores") === "true"; } catch (e) {}
    const p = sim.preview;
    const items = p ? p.items : [];
    const scoreOf = (it) => {
      const axes = Object.values(it.axes || {});
      if (axes.length === 1 && axes[0].score != null) return Number(axes[0].score).toFixed(2);
      return it.weakest && it.weakest.state === "ok" ? Number(it.weakest.percentile).toFixed(2) : null;
    };
    return html`
      <div class="vw-strip">
        <div class="vw-strip-head">
          <span class="vw-kicker">${tr("相似結果")}</span>
          <span class="vw-strip-label">${sim.stripLabel}</span>
          <span class="grow"></span>
          ${sim.previewLoading ? html`<span class="loading-indicator"><i></i>${tr("比對中…")}</span>` : null}
          <span class="vw-strip-count">${p ? tr("{n} 張 · 點一張以它為新起點", { n: fmtN(p.total) }) : ""}</span>
        </div>
        <div class="vw-strip-row">
          ${items.map(it => {
            const key = it.type === "video" ? `v${it.video_id}:${it.rep_ts}` : `i${it.id}`;
            const score = scoreOf(it);
            return html`
              <button key=${key} type="button" class="vw-tile" title=${it.name} onClick=${() => onOpen(it)}>
                ${it.type === "video"
                  ? html`<${VideoThumbnail} videoId=${it.video_id} ts=${it.rep_ts} alt=${it.name} />`
                  : html`<img src=${imageThumbUrl(it.id, it)} loading="lazy" alt=${it.name} />`}
                ${showScores && score != null ? html`<span class="vw-tile-score">${score}</span>` : null}
                ${it.type === "video" ? html`<span class="vw-tile-play">▶ ${fmtTime(it.rep_ts)}</span>` : null}
              </button>`;
          })}
          ${sim.previewError ? html`<span class="vw-strip-empty">${sim.previewError}</span>`
            : p && !items.length ? html`<span class="vw-strip-empty">${tr("沒有找到相似的項目")}</span>` : null}
        </div>
      </div>`;
  };
})();

