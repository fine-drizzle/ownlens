/* OwnLens - React UI (no build step; React UMD + htm). */
const { useState, useEffect, useLayoutEffect, useRef, useCallback, useMemo } = React;
const html = htm.bind(React.createElement);

// ---------- UI scale ----------
// Dimensions across the app use fixed px (per the design), so scaling uses body zoom:
// fonts, buttons, spacing, and icons scale proportionally without rewriting 1600 lines of CSS to rem.
// The one caveat with zoom is that it does NOT scale vh/vw; styles.css defines --vh/--dvh/--vw
// divided back by the zoom factor, so new styles must use those variables instead of raw vh.
// Stored in localStorage because this is a per-device display preference unrelated to library data;
// a phone connecting over LAN should have its own scale.
const UI_SCALE_KEY = "lis.uiScale";
const UI_SCALES = [1, 1.1, 1.2, 1.3, 1.5];
// Desktop defaults to 1.2 (the original layout looks small on typical monitors); mobile is already
// narrow, so enlarging it further only cramps it—start at 1 there. User choice always wins.
const UI_SCALE_DEFAULT = () => (window.matchMedia("(max-width: 980px)").matches ? 1 : 1.2);
function readUiScale() {
  try {
    const saved = Number(localStorage.getItem(UI_SCALE_KEY));
    if (UI_SCALES.includes(saved)) return saved;
  } catch (e) {}
  return UI_SCALE_DEFAULT();
}
function applyUiScale(scale) {
  document.documentElement.style.setProperty("--ui-scale", String(scale));
}
function writeUiScale(scale) {
  applyUiScale(scale);
  try { localStorage.setItem(UI_SCALE_KEY, String(scale)); } catch (e) {}
}
applyUiScale(readUiScale());

// ---------- icons ----------
function IconSearch({ size = 14, style }) {
  return html`<svg width=${size} height=${size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
    stroke-width="1.8" style=${style} aria-hidden="true"><circle cx="11" cy="11" r="6" /><path d="M15.5 15.5L20 20" /></svg>`;
}
function IconLock({ size = 13, style }) {
  return html`<svg width=${size} height=${size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
    stroke-width="1.7" style=${style} aria-hidden="true"><rect x="4" y="10" width="16" height="10" rx="2" /><path d="M8 10V7a4 4 0 018 0v3" /></svg>`;
}
function IconFavorite({ size = 15, filled, style }) {
  return html`<svg width=${size} height=${size} viewBox="0 0 24 24" fill=${filled ? "currentColor" : "none"} stroke="currentColor"
    stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" style=${style} aria-hidden="true">
    <path d="M12 20s-7-4.6-7-9.4A3.9 3.9 0 0112 8a3.9 3.9 0 017 2.6c0 4.8-7 9.4-7 9.4z" /></svg>`;
}

// Labeling thresholds. These mirror MIN_PER_CLASS / CV_MIN_LABELS in app/classifiers.py;
// the UI must not invent prettier numbers, or it would block training the backend can run,
// or promise quality it cannot deliver. tests/test_labeler_thresholds.py guards parity.
const MIN_PER_CLASS = 2;
const CV_MIN_LABELS = 30;

// Total labels accumulated for a tag. Counts photos and video frames together, matching
// classifiers._label_count() for training thresholds and active-learning phase switches. Showing
// only n_pos would make the count appear frozen after labeling a batch of video frames.
const fmtCount = (n) => n == null ? "" : n.toLocaleString();

const labelCounts = (t) => ({
  pos: (t.n_pos || 0) + (t.n_pos_frames || 0),
  neg: (t.n_neg || 0) + (t.n_neg_frames || 0),
  unsure: (t.n_uncertain || 0) + (t.n_uncertain_frames || 0),
});

// Three ordering strategies for the labeling queue, reported via `mode` from /api/tags/{id}/queue.
const QUEUE_MODE = {
  uncertain: { label: "不確定度優先", why: "分類器最猶豫的先給你 —— 這些標了對模型幫助最大。" },
  likely: { label: "先推最可能命中的", why: "標記還少(不到 10 筆),先幫你把正例湊起來,之後才會換成不確定度優先。" },
  recent: { label: "依檔案時間", why: "這個標籤還沒有任何分數可以排序,先依檔案時間由新到舊。" },
};

// Match count = number of PHOTOS currently scoring above threshold (n_matching from /api/tags).
// Video frames are scored at query time and are not in the scores table, so videos are excluded—
// make that clear so it is not mistaken for the whole library. Null (unscored) renders as "—",
// not 0 ("unknown" and "zero matches" are different states).
const matchCountTitle = (t) => {
  const c = labelCounts(t);
  const marks = `人工標記 ${c.pos}+ / ${c.neg}− / ${c.unsure}?（含影片幀）`;
  if (t.n_matching == null) return `這個標籤還沒有打過分，所以還不知道有幾張符合。\n${marks}`;
  const th = t.n_matching_threshold;
  return `${t.n_matching} 張照片的分數達到門檻${th == null ? "" : ` ${th.toFixed(2)}`}`
    + `（影片幀是查詢時才算分，不算在內）。\n${marks}`;
};

// ---------- Similarity axes (neighborhood) ----------
// Similarity is a set of axes, not a single button. These six axes map to /api/neighborhood:
// w_overall / w_pose / w_scene / w_person / w_clothing / w_interaction.
const AXES = [
  { k: "overall", name: "整體", icon: "similar", blurb: "整張圖看起來像", space: "visual" },
  { k: "pose", name: "姿勢", icon: "pose", blurb: "身體姿態像", space: "pose2d" },
  { k: "scene", name: "場景", icon: "scene", blurb: "同一個地方,人物已被排除", space: "scene_dino_patch" },
  { k: "person", name: "人物", icon: "person", blurb: "同一個人(人臉)", space: "face" },
  { k: "clothing", name: "衣著", icon: "clothing", blurb: "上／下半身穿著像", space: "clothing" },
  { k: "interaction", name: "互動", icon: "interaction", blurb: "兩個人的關係像", space: "pair_union_dino", exp: true },
];
// Reasons in search.axis_availability: only these two have an actionable button (build index or
// enable feature in Settings). image / empty mean the index is healthy but this item has nothing
// to compare, so showing a rebuild button there would be misleading.
const AXIS_FIXABLE_REASONS = ["off", "index"];

// The justified media grid sizes each card from its own aspect ratio so that
// portraits are not centre-cropped into a landscape box. Extremes are clamped
// so a panorama or a tall screenshot cannot dominate an entire row.
const AR_FALLBACK = 1.333;
const cardStyle = (item) => {
  const w = Number(item && item.width);
  const h = Number(item && item.height);
  const ar = w > 0 && h > 0 ? w / h : AR_FALLBACK;
  return { "--ar": Math.min(2.4, Math.max(0.55, ar)).toFixed(3) };
};
function pruneLucky(data, removed) {
  if (!data || !removed.size) return data;
  const items = data.items.filter(it => !removed.has(itemKey(it)));
  return items.length === data.items.length ? data : { ...data, items };
}

// Model license badge. Every action that downloads model weights onto the user's machine should
// show one, since that is when the user decides whether to proceed. The backend determines which
// licenses need attention (needs_attention -> license.attention in app/licenses.py); the frontend
// only renders it so all four model-selection screens share the same rule without drifting.
// These chips often sit inside a <label>, so clicks must call preventDefault to avoid toggling
// the enclosing radio button when expanding details.
function LicenseChip({ license }) {
  const [open, setOpen] = useState(false);
  if (!license || !license.label) return null;
  const { label, caveat, attention, doc } = license;
  return html`
    <span class="lic">
      <button type="button" class=${`badge lic-chip${attention ? " warn" : ""}`}
              title=${caveat || "授權允許一般使用"}
              aria-expanded=${caveat ? open : undefined}
              onClick=${(event) => {
                event.preventDefault();      // Prevent the outer <label> from selecting the radio button
                event.stopPropagation();
                if (caveat) setOpen(o => !o);
              }}>
        ${attention ? "⚠ " : ""}授權：${label}${caveat ? (open ? " ▾" : " ▸") : ""}
      </button>
      ${open && caveat ? html`
        <span class="lic-note">${caveat}<em>出處與查證過程見 ${doc}</em></span>` : null}
    </span>`;
}

// ---------- shared bits ----------
function useToast() {
  const [msg, setMsg] = useState(null);
  const timer = useRef(null);
  const current = useRef(null);
  const show = useCallback((text, undoItems = [], retry = false) => {
    clearTimeout(timer.current);
    const next = undoItems.length ? { text, undoItems, retry } : text;
    current.current = next;
    setMsg(next);
    if (text) timer.current = setTimeout(() => {
      current.current = null;
      setMsg(null);
    }, undoItems.length ? 12000 : Math.min(10000, Math.max(4500, String(text).length * 90)));
  }, []);
  const undo = async () => {
    if (!msg?.undoItems || current.current !== msg) return;
    const entries = msg.undoItems;
    const pending = { text: tr("正在還原…") };
    clearTimeout(timer.current);
    current.current = pending;
    setMsg(pending);
    try {
      const expected = Object.fromEntries(entries.map(item => [item.id, item.stored_name]));
      const result = await post("/api/trash/restore", { ids: entries.map(item => item.id), expected_names: expected });
      if (result.restored.length) {
        const restoredIds = new Set(result.restored);
        const keys = entries.filter(item => restoredIds.has(item.id)).map(item => `${item.kind}:${item.ref_id}`);
        window.dispatchEvent(new CustomEvent("media-restored", { detail: keys }));
      }
      if (current.current !== pending) return;
      const failed = result.failed || [];
      const retryIds = new Set(failed.filter(item => item.retryable !== false).map(item => item.id));
      const message = tr("已還原 {n} 個項目", { n: result.restored.length });
      show(failed.length ? message + " · " + tr("{failed} 個失敗{error}", {
        failed: failed.length, error: failed[0].error ? "：" + failed[0].error : "" }) : message,
        entries.filter(item => retryIds.has(item.id)), true);
    } catch (e) {
      if (current.current === pending) show(e.message, entries, true);
    }
  };
  useEffect(() => () => { clearTimeout(timer.current); current.current = null; }, []);
  return [msg, show, undo];
}

// Tag filters are binary: selected (must match; AND across multiple tags) or unselected.
// Legacy "or" entries in saved filters/presets map to selected; "not" (exclude) is dropped on load.
function normalizeTagFilters(filters) {
  const out = {};
  Object.entries(filters || {}).forEach(([id, st]) => {
    if (st === "and" || st === "or") out[id] = "and";
  });
  return out;
}

// Tags are flat and parallel; group_name is only a display heading.
function groupTags(tags) {
  const groups = {};
  tags.forEach(t => {
    const g = t.group_name || "(未分組)";
    (groups[g] = groups[g] || []).push(t);
  });
  return groups;
}

// Tag row: full-row clickable and tinted, 9px monospace symbol on the left, count on the right.
// Right count shows matching photos (n_matching); unscored tags fall back to the positive
// label count with a `+` suffix and muted style so the two are not confused.
function TagFilterTree({ tags, filters, onToggle }) {
  const groups = groupTags(tags);
  return html`<div class="tagtree">
    ${Object.keys(groups).sort().map(g => html`
      <div key=${g}>
        <div class="tag-group-label">${g}</div>
        <ul class="tagtree">
          ${groups[g].map(t => {
            const on = !!filters[t.id];
            return html`
            <li key=${t.id}>
              <button type="button" class=${"tagrow" + (on ? " and" : "")}
                      aria-pressed=${on}
                      title=${on ? "點一下取消" : "點一下選取（多個標籤要同時符合）"}
                      onClick=${() => onToggle(t.id)}>
                <span class="fstate">${on ? "✓" : ""}</span>
                <span class="tname">${t.name}</span>
                ${t.classifier ? html`<span class="badge trained">model</span>` : null}
                ${t.n_matching != null
                  ? html`<span class="tag-count" title=${matchCountTitle(t)}>${fmtCount(t.n_matching)}</span>`
                  : labelCounts(t).pos
                    ? html`<span class="tag-count dim" title=${matchCountTitle(t)}>${labelCounts(t).pos}+</span>`
                    : null}
              </button>
            </li>`;
          })}
        </ul>
      </div>`)}
  </div>`;
}

// Ranking explanation: show per-channel rank and weight. The fused score comes from weighted RRF;
// it is not a percentage and cannot be compared across queries—keep this note visible in the panel.
function WhyPanel({ entry, weights = {}, axisState, advMode = false, verdict = 0, onVerdict = null, onIterate, onClose }) {
  const it = entry.item;
  const explain = it.explain || {};
  let showSearchScores = false;
  try { showSearchScores = localStorage.getItem("lis.showSearchScores") === "true"; } catch (e) {}
  const isNeighborhood = explain.space === "neighborhood"
    || AXES.some(a => explain[`${a.k}_rank`] != null);
  return html`
    <aside class="why-panel" aria-label="為什麼這張排在這裡">
      <div class="why-head">
        <span class="grow">
          <span class="kicker">為什麼排在這裡</span>
          <span title=${it.name}>${it.name}</span>
        </span>
        <button class="btn-icon btn-quiet" style=${{ width: 24, height: 24, minHeight: 24 }}
                aria-label="關閉" onClick=${onClose}><${Icon} name="close" size=${13} /></button>
      </div>
      <div class="why-thumb">
        ${it.type === "video"
          ? html`<${VideoThumbnail} videoId=${it.video_id} ts=${it.rep_ts} alt="" />`
          : html`<img src=${imageThumbUrl(it.id, it)} alt="" />`}
        ${showSearchScores ? html`<span>
          <span class="why-score">${isNeighborhood ? "融合分數" : "分數"} ${it.score != null ? Number(it.score).toFixed(3) : "—"}</span>
          <span class="why-disclaimer">${isNeighborhood
            ? "由多路名次融合而來，不是百分比，也不能跨查詢比較。"
            : "這是這次查詢內部的排序分數，不是百分比，也不能跨查詢比較。"}</span>
        </span>` : null}
      </div>
      <div class="why-body">
        ${isNeighborhood
          ? AXES.map(a => {
            const w = weights[a.k] || 0;
            const st = axisState ? axisState(a.k) : { avail: true };
            const rank = explain[`${a.k}_rank`];
            const score = explain[`${a.k}_score`];
            const inList = rank != null;
            // "This axis has no video-frame embeddings yet" is different from "it scored lower";
            // conflating the two makes users think the index is broken or the video looks dissimilar.
            const blindHere = (explain.axes_without_frames || []).includes(a.k);
            return html`
              <div key=${a.k} class=${"why-route" + (inList ? "" : " miss")}>
                <div class="why-route-head">
                  <b>${a.name}</b>
                  <em>權重 ${Math.round(w * 100)}%</em>
                  ${inList ? html`<span>#${rank}${showSearchScores && score != null ? ` · ${Number(score).toFixed(2)}` : ""}</span>` : null}
                </div>
                ${inList && showSearchScores ? html`
                  <span class="direction-bar"><span style=${{ width: `${Math.max(4, Math.min(100, Math.round((score != null ? score : 0.5) * 100)))}%` }}></span></span>` : null}
                ${!inList ? html`<small>${w === 0 ? "這個方向關著"
                  : blindHere ? "這個方向還看不到影片幀"
                  : !st.avail ? "這個方向沒有資料" : "它不在這個方向的名單內"}</small>` : null}
              </div>`;
          })
          // For non-neighborhood results, display the actual signals used for this ranking
          // instead of rendering an empty six-axis table.
          : html`
            <div class="why-route">
              <div class="why-route-head"><b>這次的排序</b>
                <span>${explain.fusion === "weighted_rrf" ? "CLIP + DINO 加權 RRF"
                  : explain.fusion === "dino_only" ? "只有 DINO"
                  : explain.space === "by_image" ? "以圖搜圖"
                  : explain.pose_distance != null ? "姿態距離"
                  : "CLIP 語意"}</span>
              </div>
              ${showSearchScores && explain.semantic != null ? html`<small>語意分數 ${Number(explain.semantic).toFixed(3)}</small>` : null}
              ${showSearchScores && explain.similarity != null ? html`<small>相似度 ${Number(explain.similarity).toFixed(3)}</small>` : null}
              ${showSearchScores && explain.pose_distance != null ? html`<small>姿態距離 ${Number(explain.pose_distance).toFixed(3)} · 命中 ${explain.matched_bones}/14 骨骼</small>` : null}
              ${explain.low_confidence ? html`<small>低於門檻但可能相關（探索模式保留）</small>` : null}
            </div>
            ${showSearchScores && explain.ocr ? html`
              <div class="why-route">
                <div class="why-route-head"><b>圖中文字</b><span>${Number(explain.ocr.score).toFixed(2)}</span></div>
                <small>對到：${(explain.ocr.lines || []).join("　／　")}${explain.ocr.ts != null ? ` · 影片 ${Math.floor(explain.ocr.ts / 60)}:${String(Math.floor(explain.ocr.ts % 60)).padStart(2, "0")}` : ""}</small>
              </div>` : null}
            ${showSearchScores && explain.tags ? Object.entries(explain.tags).map(([name, v]) => html`
              <div class="why-route" key=${name}>
                <div class="why-route-head"><b>${name}</b><span>${Number(v).toFixed(2)}</span></div>
                <span class="direction-bar"><span style=${{ width: `${Math.round(Math.max(0, Math.min(1, v)) * 100)}%` }}></span></span>
              </div>`) : null}`}
      </div>
      <div class="why-foot">
        ${it.type !== "video" ? html`
          <button class="btn-primary" style=${{ fontSize: 12 }} onClick=${onIterate}>
            ${isNeighborhood ? tr("以這張為新的起點（權重延續）") : tr("以這張為參考開啟圖片相似")}</button>` : null}
        ${isNeighborhood && advMode && onVerdict ? html`
          <div style=${{ display: "flex", gap: 6 }}>
            <button class=${"btn-secondary" + (verdict === 1 ? " active-pos" : "")} style=${{ flex: 1, fontSize: 12 }}
                    onClick=${() => onVerdict(1)}>✓ 算相關</button>
            <button class=${"btn-secondary" + (verdict === -1 ? " active-neg" : "")} style=${{ flex: 1, fontSize: 12 }}
                    onClick=${() => onVerdict(-1)}>✕ 不相關</button>
          </div>` : null}
      </div>
    </aside>`;
}

// Mirrors BONES in app/pose.py (Halpe-26 indices). Order must match the backend because
// per-bone error tables map names by index; a mismatch silently mislabels body parts.
const POSE_BONE_JOINTS = [
  [19, 18], [5, 6], [11, 12], [18, 0],
  [5, 7], [7, 9], [6, 8], [8, 10],
  [11, 13], [13, 15], [12, 14], [14, 16],
  [15, 20], [16, 21],
];

const ORIENTATION_LABELS = {
  front: "正面",
  three_quarter: "半側面",
  side: "側面",
  back_three_quarter: "半背面",
  back: "背面",
  back_candidate: "背面",   // Legacy pipeline label; only appears in older data
  unknown: "未知",
};
const FACING_LABELS = { toward: "面向鏡頭", away: "背對鏡頭", unknown: "不確定" };
const orientationLabel = (value) => ORIENTATION_LABELS[value] || "未知";
const facingLabel = (value) => FACING_LABELS[value] || "不確定";
const orientationConfidence = (item) => Math.round((item && item.orientation_confidence || 0) * 100);
const dinoComparisonUnavailable = (meta) => Boolean(meta && (
  meta.available === false || meta.enabled === false || meta.dino_available === false));
const dinoComparisonAvailable = (meta, items) => !dinoComparisonUnavailable(meta)
  && (items || []).some(item => item && item.dino_available !== false
    && (item.dino_similarity != null || item.hybrid_score != null));
const dinoComparisonMessage = (meta) => meta && (meta.message || meta.reason || meta.warning)
  || "DINO 尚未建立或已關閉";

function poseBonePoints(points, index) {
  if (!points || !points.length) return null;
  // Halpe-26 has real neck (18) and hip-centre (19) joints, so unlike the
  // BlazePose version this never has to synthesize a midpoint.
  const get = (i) => points[i] && [points[i][0], points[i][1], points[i][2] || 0];
  const pair = POSE_BONE_JOINTS[index];
  return pair ? [get(pair[0]), get(pair[1])] : null;
}

function poseLineColor(metric, mode) {
  if (mode === "query" || !metric) {
    return metric && metric.confidence < 0.5 ? "#59666d" : "#62b3a3";
  }
  if (!metric.matched) return "#59666d";
  if (metric.error <= 0.08) return "#62b3a3";
  if (metric.error <= 0.18) return "#d4a85e";
  return "#d97782";
}

function poseImageContentRect(image, boxWidth, boxHeight, sourceWidth, sourceHeight) {
  const width = Number(sourceWidth) || image.naturalWidth;
  const height = Number(sourceHeight) || image.naturalHeight;
  if (!width || !height || !boxWidth || !boxHeight) return null;
  const scale = Math.min(boxWidth / width, boxHeight / height);
  const contentWidth = width * scale;
  const contentHeight = height * scale;
  return {
    left: (boxWidth - contentWidth) / 2,
    top: (boxHeight - contentHeight) / 2,
    width: contentWidth,
    height: contentHeight,
  };
}

function PoseOverlay({ src, alt, keypoints, bbox, bones, imageWidth, imageHeight,
  mode = "query", label }) {
  const imageRef = useRef(null);
  const canvasRef = useRef(null);
  useEffect(() => {
    const image = imageRef.current;
    const canvas = canvasRef.current;
    const figure = canvas && canvas.parentElement;
    if (!image || !canvas || !figure) return undefined;
    const draw = () => {
      const width = figure.clientWidth;
      const height = figure.clientHeight;
      if (!width || !height) return;
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = width + "px";
      canvas.style.height = height + "px";
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);
      if (!keypoints) return;
      const imageRect = image.getBoundingClientRect();
      const figureRect = figure.getBoundingClientRect();
      const content = poseImageContentRect(
        image,
        imageRect.width,
        imageRect.height,
        imageWidth,
        imageHeight,
      );
      if (!content) return;
      const imageLeft = imageRect.left - figureRect.left - figure.clientLeft;
      const imageTop = imageRect.top - figureRect.top - figure.clientTop;
      const point = (p) => [
        imageLeft + content.left + p[0] * content.width,
        imageTop + content.top + p[1] * content.height,
      ];
      const metrics = {};
      (bones || []).forEach(b => { metrics[b.index] = b; });
      POSE_BONE_JOINTS.forEach((_, index) => {
        const pair = poseBonePoints(keypoints, index);
        if (!pair || !pair[0] || !pair[1]) return;
        const [a, b] = pair;
        const confidence = Math.min(a[2] || 0, b[2] || 0);
        const metric = metrics[index];
        ctx.globalAlpha = Math.max(.35, Math.min(1, confidence + .2));
        ctx.strokeStyle = poseLineColor(metric, mode);
        ctx.lineWidth = index === 0 || index === 8 || index === 10 ? 3 : 2;
        ctx.beginPath();
        ctx.moveTo(...point(a));
        ctx.lineTo(...point(b));
        ctx.stroke();
      });
      ctx.globalAlpha = .9;
      keypoints.forEach((p) => {
        if (!p || (p[2] || 0) < 0.2) return;
        ctx.fillStyle = (p[2] || 0) >= .5 ? "#e8edef" : "#59666d";
        ctx.beginPath();
        const [x, y] = point(p);
        ctx.arc(x, y, 2.3, 0, Math.PI * 2);
        ctx.fill();
      });
      if (bbox) {
        ctx.globalAlpha = 1;
        ctx.strokeStyle = "#78c7b7";
        ctx.lineWidth = 1;
        ctx.setLineDash([5, 4]);
        const [x1, y1] = point(bbox);
        const [x2, y2] = point([bbox[2], bbox[3]]);
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.setLineDash([]);
      }
    };
    image.addEventListener("load", draw);
    window.addEventListener("resize", draw);
    draw();
    let observer = null;
    if (typeof ResizeObserver !== "undefined") {
      observer = new ResizeObserver(draw);
      observer.observe(image);
    }
    return () => {
      image.removeEventListener("load", draw);
      window.removeEventListener("resize", draw);
      if (observer) observer.disconnect();
    };
  }, [keypoints, bbox, bones, imageWidth, imageHeight, mode]);
  return html`
    <div class=${"pose-debug-figure " + mode}>
      <img ref=${imageRef} src=${src} alt=${alt || ""} />
      <canvas ref=${canvasRef} aria-hidden="true"></canvas>
      ${label ? html`<span class="pose-debug-figure-label">${label}</span>` : null}
      ${!keypoints ? html`<span class="pose-debug-no-data">索引沒有保存關鍵點</span>` : null}
    </div>`;
}

function BoneScoreTable({ bones }) {
  return html`
    <div class="pose-bone-table">
      <div class="pose-bone-head"><span>部位</span><span>角度誤差</span><span>信心</span><span>權重</span></div>
      ${(bones || []).map(b => {
        const value = b.error == null ? 0 : Math.round(b.error * 100);
        const state = !b.matched ? "missing" : value <= 8 ? "good" : value <= 18 ? "warn" : "bad";
        return html`
          <div class=${"pose-bone-row " + state} key=${b.index}>
            <span class="pose-bone-name"><b>${b.name}</b><small>${b.group}</small></span>
            <span class="pose-bone-meter"><i style=${{ width: Math.max(2, value) + "%" }}></i></span>
            <span class="pose-bone-value">${b.error == null ? "缺少" : b.error.toFixed(3)}</span>
            <span class="pose-bone-confidence">${Math.round(b.confidence * 100)}% · ×${b.weight}</span>
          </div>`;
      }) || html`<div class="mutetext">尚無逐骨骼資料。</div>`}
    </div>`;
}

function PoseDebugView({ imageId, onBack, toast }) {
  const space = "pose2d";
  const [strictness, setStrictness] = useState("寬");
  const [comparisonMode, setComparisonMode] = useState("skeleton");
  const [data, setData] = useState(null);
  const [selectedIndex, setSelectedIndex] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams({
        space, strictness, limit: "32",
      });
      const result = await api("/api/pose/debug/" + imageId + "?" + params);
      setData(result);
      setComparisonMode("skeleton");
      setSelectedIndex(0);
      if (result.message) setError(result.message);
    } catch (e) {
      setError(e.message);
      setData(null);
      if (toast) toast(e.message);
    } finally {
      setLoading(false);
    }
  }, [imageId, space, strictness, toast]);
  useEffect(() => { load(); }, [load]);

  if (loading && !data) {
    return html`<main class="main pose-debug-main"><div class="pose-debug-loading">
      <span class="loading-indicator"><i></i>正在建立姿態比較資料…</span>
      <div class="pose-debug-loading-grid"><i></i><i></i><i></i></div>
    </div></main>`;
  }
  if (!data || error) {
    return html`<main class="main pose-debug-main">
      <div class="pose-debug-topbar"><button class="small" onClick=${onBack}>← 回到圖庫</button></div>
      <div class="empty pose-debug-empty"><div class="empty-icon">姿態</div>
        <strong>${error || "沒有可用的姿態資料"}</strong>
        <span>請重新建立姿態索引，或改用品質較高的查詢圖片。</span>
        <button class="small" onClick=${load}>重新載入</button>
      </div>
    </main>`;
  }

  const skeletonCandidates = data.candidates || [];
  const hybridCandidates = data.hybrid_candidates || [];
  const dinoMeta = data.dino_comparison || null;
  const dinoReady = dinoComparisonAvailable(dinoMeta, hybridCandidates);
  const dinoUnavailable = dinoComparisonUnavailable(dinoMeta);
  const mode = comparisonMode === "hybrid" && dinoReady ? "hybrid" : "skeleton";
  const candidates = mode === "hybrid" ? hybridCandidates : skeletonCandidates;
  const hybridById = new Map(hybridCandidates.map(candidate => [candidate.id, candidate]));
  const skeletonRankById = new Map(skeletonCandidates.map((candidate, index) => [candidate.id, index + 1]));
  const selected = candidates[selectedIndex] || null;
  const selectedComparison = selected && (hybridById.get(selected.id) || selected);
  const selectedSkeletonRank = selectedComparison && (selectedComparison.skeleton_rank
    || skeletonRankById.get(selected.id));
  const selectedHybridRank = selectedComparison && (selectedComparison.hybrid_rank
    || hybridCandidates.findIndex(candidate => candidate.id === selected.id) + 1);
  const selectedDinoSimilarity = selectedComparison && selectedComparison.dino_similarity;
  const selectedHybridScore = selectedComparison && selectedComparison.hybrid_score;
  const query = data.query;
  const queryInstance = selected
    ? (query.instances || []).find(x => x.person_idx === selected.query_person_idx)
    : (query.instances || [])[0];
  const querySrc = imageFileUrl(query.id, query);
  const candidateSrc = selected ? imageFileUrl(selected.id, selected) : "";
  const cutoff = data.threshold.max_distance;
  return html`
    <main class="main pose-debug-main">
      <div class="pose-debug-topbar">
        <div>
          <button class="small" onClick=${onBack}>← 回到圖庫</button>
          <div class="page-context">姿態檢查台</div>
          <h1>看懂這次為什麼相似</h1>
          <p>優先比對軀幹、大腿、雙腿開合與膝蓋彎曲，再看手臂細節。左右鏡像視為相似；遮擋與可信的視角差異另計。多人圖片取最像的一對人物，未比較整組相對位置。</p>
        </div>
        <div class="pose-debug-controls">
          <label>嚴格度
            <select value=${strictness} onChange=${e => setStrictness(e.target.value)}>
              <option value="嚴">嚴</option><option value="中">中</option><option value="寬">寬</option><option value="更寬">更寬</option>
            </select>
          </label>
${(dinoMeta || hybridCandidates.length) ? html`
            <label>排序比較
              <select value=${mode} onChange=${e => setComparisonMode(e.target.value)}>
                <option value="skeleton">純骨架</option>
                <option value="hybrid" disabled=${!dinoReady}>骨架＋DINO</option>
              </select>
            </label>` : null}
        </div>
      </div>

      <div class="pose-debug-context">
        <span class="badge">${mode === "hybrid" ? "骨架＋DINO" : "純骨架"}</span>
        <span class="badge">${strictness}模式 · 距離 ≤ ${cutoff.toFixed(2)} 才算通過</span>
        <span class="mutetext">${loading ? "正在更新…" : "候選 " + candidates.length + " 筆，包含門檻外最近結果"}</span>
        ${dinoUnavailable ? html`<span class="mutetext">${dinoComparisonMessage(dinoMeta)}</span>` : null}
      </div>

      ${selected ? html`
        <section class="pose-debug-compare">
          <div class="pose-debug-section-head">
            <div><div class="eyebrow">PAIR INSPECTION</div><h2>查詢人物與命中人物</h2></div>
            <div class=${"pose-debug-decision " + (selected.accepted ? "accepted" : "rejected")}>
              ${selected.accepted ? "通過門檻" : "門檻外"} · ${mode === "hybrid" && selectedHybridScore != null
                ? "融合 " + Number(selectedHybridScore).toFixed(3)
                : "d " + selected.distance.toFixed(3)}
            </div>
          </div>
          <div class="pose-debug-figures">
            <div><div class="pose-debug-figure-head"><b>查詢圖 #${query.id}</b><span>人物 ${(queryInstance && queryInstance.person_idx != null) ? queryInstance.person_idx + 1 : "?"}</span></div>
              <${PoseOverlay} src=${querySrc} alt="查詢姿態" imageWidth=${query.width} imageHeight=${query.height}
                keypoints=${queryInstance && queryInstance.kp2d}
                bbox=${queryInstance && queryInstance.bbox} bones=${selected.bones} mode="query" label="查詢" /></div>
            <div><div class="pose-debug-figure-head"><b>候選圖 #${selected.id}</b><span>人物 ${selected.person_idx + 1}</span></div>
              <${PoseOverlay} src=${candidateSrc} alt="候選姿態" imageWidth=${selected.width} imageHeight=${selected.height}
                keypoints=${selected.kp2d}
                bbox=${selected.bbox} bones=${selected.bones} mode="candidate" label=${selected.accepted ? "命中" : "門檻外"} /></div>
          </div>
          <div class="pose-debug-metrics">
            <div><span>純骨架距離</span><b>d ${selected.distance.toFixed(3)}</b></div>
            ${dinoReady && selectedComparison ? html`
              <div><span>融合排序分</span><b>${selectedHybridScore == null ? "—" : Number(selectedHybridScore).toFixed(3)}</b></div>
              <div><span>DINO CLS 相似</span><b>${selectedDinoSimilarity == null ? "—" : Number(selectedDinoSimilarity).toFixed(3)}</b></div>
              <div><span>排序</span><b>骨架 #${selectedSkeletonRank || "—"} · 融合 #${selectedHybridRank || "—"}</b></div>` : null}
            <div><span>原始角度 RMS</span><b>${selected.raw_distance.toFixed(3)}</b></div>
            <div><span>關節差異懲罰</span><b>+${Number(selected.joint_penalty || 0).toFixed(3)}</b></div>
            <div><span>有效關節關係</span><b>${selected.matched_relations || 0}/${(selected.relations || []).length}</b></div>
            <div><span>查詢骨骼覆蓋</span><b>${Math.round(selected.coverage * 100)}%</b></div>
            <div><span>有效骨骼</span><b>${selected.matched_bones}/14</b></div>
            <div><span>查詢信心</span><b>${Math.round(selected.query_quality * 100)}%</b></div>
            <div><span>鏡像</span><b>${selected.mirrored ? "以鏡像比較" : "正常方向"}</b></div>
            <div><span>方向</span><b>${orientationLabel(selected.query_orientation)} → ${orientationLabel(selected.orientation)}</b></div>
            <div><span>方向信心</span><b>${orientationConfidence({ orientation_confidence: selected.query_orientation_confidence })}% / ${orientationConfidence(selected)}%</b></div>
            <div title="頭與髖可以不一致 —— 回頭看鏡頭就是這種姿勢">
              <span>候選面向</span><b>頭${facingLabel(selected.head_facing)} · 髖${facingLabel(selected.hip_facing)}</b></div>
          </div>
          ${selected.orientation_conflict ? html`
            <div class="pose-orientation-warning">⚠ 查詢與候選的視角級別不同，距離已加 ${selected.orientation_penalty.toFixed(3)} 懲罰。</div>` : null}
          <div class="pose-orientation-reason">
            <span>方向依據</span>
            <span>查詢：${queryInstance && queryInstance.orientation_reason || "無"}</span>
            <span>候選：${selected.orientation_reason || "無"}</span>
          </div>
          <div class="pose-debug-table-head"><div><h3>逐骨骼誤差</h3><span>寬度代表角度誤差，顏色代表嚴重程度；權重越高，越影響總距離。</span></div>
            <span class="mutetext">遮擋懲罰 ${Number(selected.occlusion_penalty || 0).toFixed(3)}</span></div>
          <${BoneScoreTable} bones=${selected.bones} />
          ${(selected.relations || []).length ? html`
            <div class="pose-debug-table-head"><div><h3>關節關係差異</h3><span>影像平面的夾角差，越小越像；缺少任一骨骼即標為不可比，不代表相同。</span></div></div>
            <div class="pose-bone-table">
              <div class="pose-bone-head"><span>關係</span><span>角度差</span><span>度數</span><span>信心／權重</span></div>
              ${selected.relations.map(r => html`
                <div class=${"pose-bone-row " + (!r.matched ? "missing" : r.error_degrees > 45 ? "bad" : "good")} key=${r.index}>
                  <span class="pose-bone-name"><b>${r.name}</b></span>
                  <span class="pose-bone-meter"><i style=${{ width: (r.error_degrees == null ? 0 : r.error_degrees / 180 * 100) + "%" }}></i></span>
                  <span class="pose-bone-value">${r.error_degrees == null ? "不可比" : r.error_degrees.toFixed(1) + "°"}</span>
                  <span class="pose-bone-confidence">${Math.round(r.confidence * 100)}% · ×${r.weight}</span>
                </div>`)}
            </div>` : null}
        </section>` : html`
        <div class="empty pose-debug-empty"><strong>沒有可比較的候選</strong><span>目前只有查詢圖本身，或所有姿態都無法通過最低可比骨骼數。</span></div>`}

      <section class="pose-debug-candidate-section">
        <div class="pose-debug-section-head"><div><div class="eyebrow">NEAREST CANDIDATES</div><h2>最近候選</h2></div>
          <span class="mutetext">${mode === "hybrid" ? "DINO 融合排序；點擊候選查看逐骨骼差異" : "點擊候選查看逐骨骼差異"}</span></div>
        ${candidates.length ? html`
          <div class="pose-debug-candidate-grid">
            ${candidates.map((candidate, index) => html`
              <button class=${"pose-candidate-card " + (index === selectedIndex ? "selected" : "")}
                      onClick=${() => setSelectedIndex(index)}>
                <img src=${imageThumbUrl(candidate.id, candidate)} alt="" loading="lazy" />
                <span class=${"pose-candidate-status " + (candidate.accepted ? "accepted" : "rejected")}>
                  ${candidate.accepted ? "通過" : "門檻外"}
                </span>
                <span class="pose-candidate-info"><b>#${candidate.id}</b><span>${mode === "hybrid" && candidate.hybrid_score != null
                  ? "融合 " + Number(candidate.hybrid_score).toFixed(3)
                  : "d " + candidate.distance.toFixed(3)}</span></span>
                <small>${orientationLabel(candidate.orientation)} · ${candidate.matched_bones}/14 骨 · 覆蓋 ${Math.round(candidate.coverage * 100)}%
                  ${mode === "hybrid" && candidate.skeleton_rank != null
                    ? " · 純骨架 #" + candidate.skeleton_rank + " · 融合 #" + (candidate.hybrid_rank || index + 1)
                    : ""}</small>
              </button>`)}
          </div>` : html`<div class="mutetext">沒有找到可比候選。</div>`}
      </section>
      <div class="pose-debug-legend">
        <span><i class="good"></i>低誤差</span><span><i class="warn"></i>中誤差</span><span><i class="bad"></i>高誤差</span><span><i class="missing"></i>遮擋或不可比</span>
      </div>
    </main>`;
}

// Shared by DetailModal and VideoPlayerModal: measure open dwell time and send one view event
// on close. sentRef prevents duplicate sends from pagehide and unmount; resets when the effect
// reruns (id/source change). getTs returns current playback position (always null for images).
//
// Dwell accumulates only while the tab is visible. Wall-clock time would count backgrounded tabs,
// locked screens, and idle windows as viewing, skewing engagement for a briefly glanced item—
// and "I'm feeling lucky" uses dwell as its preference signal.
function useViewRecorder(media, id, source, getTs, shouldRecord = () => true) {
  const sentRef = useRef(false);
  useEffect(() => {
    sentRef.current = false;
    let visibleMs = 0;
    let since = document.hidden ? null : Date.now();
    const settle = () => {
      if (since !== null) visibleMs += Date.now() - since;
      since = null;
    };
    const onVisibility = () => {
      if (document.hidden) settle();
      else if (since === null) since = Date.now();
    };
    const send = () => {
      if (sentRef.current) return;
      sentRef.current = true;
      settle();
      if (!id || visibleMs < 500 || !shouldRecord()) return;
      const body = { media, media_id: id, ts: getTs(), dwell_ms: Math.round(visibleMs), source };
      // After pagehide the page may be torn down before fetch completes, so prefer sendBeacon;
      // if it returns false (usually payload too large to queue), fall back to fetch—
      // on unmount the page is still alive, so fetch will still finish.
      const queued = navigator.sendBeacon
        && navigator.sendBeacon("/api/views",
          new Blob([JSON.stringify(body)], { type: "application/json" }));
      if (!queued) recordView(media, id, { ts: body.ts, dwellMs: visibleMs, source });
    };
    document.addEventListener("visibilitychange", onVisibility);
    window.addEventListener("pagehide", send);
    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      window.removeEventListener("pagehide", send);
      send();
    };
  }, [media, id, source]);
}

// ---------- Direction compass ----------
// Renders a directional map rather than a flat list:
// The four-direction map is not a new ranking mode; it surfaces four existing retrieval paths at once.
// It intentionally calls each axis's existing endpoint directly so semantics match "View all"
// without subtly altering RRF or video handling for the UI.
const MAP_DIRECTIONS = [
  { k: "clothing", name: "衣著", arrow: "↑", pos: "north" },
  { k: "pose", name: "姿勢", arrow: "←", pos: "west" },
  { k: "scene", name: "場景", arrow: "→", pos: "east" },
  { k: "person", name: "人物", arrow: "↓", pos: "south" },
];

const mapCenterKey = (center) => center && center.type === "video"
  ? `video:${center.video_id}:${center.ts}` : `image:${center && center.id}`;

function NeighborhoodMapCard({ item, onCenter, onOpen }) {
  const isVideo = item.type === "video";
  const ts = isVideo ? item.rep_ts : null;
  const label = isVideo ? `${item.name} · ${fmtTime(ts)}` : item.name;
  return html`
    <article class="nb-map-card" style=${itemCardStyle(item)}>
      <button type="button" class="nb-map-card-main" onClick=${() => onCenter(item)}
              aria-label=${`以 ${label} 為中心繼續探索`} title="以這張為中心繼續探索">
        ${isVideo
          ? html`<${VideoThumbnail} videoId=${item.video_id} ts=${ts} alt=${label} />`
          : html`<img src=${imageThumbUrl(item.id)} alt=${label} loading="lazy" />`}
        ${isVideo ? html`<span class="nb-map-video">▶ ${fmtTime(ts)}</span>` : null}
      </button>
      <button type="button" class="nb-map-open" onClick=${(e) => { e.stopPropagation(); onOpen(item); }}
              aria-label=${isVideo ? "播放影片" : "檢視圖片"} title=${isVideo ? "播放影片" : "檢視圖片"}>
        <${Icon} name=${isVideo ? "play" : "more"} size=${13} />
      </button>
    </article>`;
}

function NeighborhoodMap({ initialCenter, strictness, media, onClose, onOpenItem, onViewAll, toast }) {
  const [center, setCenter] = useState(initialCenter);
  const [history, setHistory] = useState([initialCenter]);
  const [at, setAt] = useState(0);
  const [groups, setGroups] = useState({});
  const [loading, setLoading] = useState(true);
  const [failure, setFailure] = useState(null);
  const requestRef = useRef(0);

  const centerFromItem = (item) => item.type === "video"
    ? { type: "video", video_id: item.video_id, ts: item.rep_ts, name: item.name }
    : { type: "image", id: item.id, name: item.name };
  const sourceUrl = (axis) => {
    const suffix = `strictness=${encodeURIComponent(strictness)}&media=${encodeURIComponent(media)}&limit=12`;
    if (center.type === "video") {
      return `/api/neighborhood/video/${center.video_id}?ts=${encodeURIComponent(center.ts)}&${axis === "overall" ? "w_overall=1" : `w_${axis}=1`}&${suffix}`;
    }
    return `/api/neighborhood/${center.id}?${axis === "overall" ? "w_overall=1" : `w_${axis}=1`}&${suffix}`;
  };

  useEffect(() => {
    const request = ++requestRef.current;
    let cancelled = false;
    setLoading(true); setFailure(null);
    Promise.all(["overall", ...MAP_DIRECTIONS.map(d => d.k)].map(axis =>
      api(sourceUrl(axis)).then(data => [axis, data])))
      .then(rows => {
        if (cancelled || request !== requestRef.current) return;
        const next = {};
        rows.forEach(([axis, data]) => { next[axis] = data; });
        setGroups(next);
      })
      .catch(error => {
        if (!cancelled && request === requestRef.current) setFailure(error.message || "無法載入這個探索位置。");
      })
      .finally(() => { if (!cancelled && request === requestRef.current) setLoading(false); });
    return () => { cancelled = true; };
  }, [center, strictness, media]); // eslint-disable-line react-hooks/exhaustive-deps

  const dialogRef = useRef(null);
  useDialogFocus({
    open: true,
    containerRef: dialogRef,
    initialSelector: "button:not(:disabled)",
    onClose,
    restoreFocus: true,
    onKeyDown: (event) => {
      if (event.altKey && event.key === "ArrowLeft" && at > 0) {
        event.preventDefault(); setAt(i => i - 1); setCenter(history[at - 1]); return true;
      }
      if (event.altKey && event.key === "ArrowRight" && at < history.length - 1) {
        event.preventDefault(); setAt(i => i + 1); setCenter(history[at + 1]); return true;
      }
      return false;
    },
  });

  const moveTo = (item) => {
    const next = centerFromItem(item);
    if (mapCenterKey(next) === mapCenterKey(center)) return;
    const branch = history.slice(0, at + 1);
    branch.push(next);
    setHistory(branch); setAt(branch.length - 1); setCenter(next);
  };
  const step = (delta) => {
    const next = at + delta;
    if (next < 0 || next >= history.length) return;
    setAt(next); setCenter(history[next]);
  };
  const centerLabel = center.type === "video" ? `${center.name || "影片幀"} · ${fmtTime(center.ts)}` : (center.name || "這張圖片");
  const centerThumb = center.type === "video"
    ? html`<${VideoThumbnail} videoId=${center.video_id} ts=${center.ts} alt=${centerLabel} />`
    : html`<img src=${imageThumbUrl(center.id)} alt=${centerLabel} />`;

  const group = (axis) => groups[axis];
  const renderGroup = (axis, name, pos) => {
    const data = group(axis);
    const items = (data && data.items || []).filter(item => mapCenterKey(centerFromItem(item)) !== mapCenterKey(center)).slice(0, 6);
    const unavailable = data && data.message;
    return html`
      <section class=${`nb-map-arm ${pos}`} aria-label=${`${name}方向`}>
        <div class="nb-map-arm-head"><span>${name}</span>
          <button type="button" class="btn-quiet" disabled=${!data || !data.items || !data.items.length}
                  onClick=${() => onViewAll(axis, center)}>查看全部 →</button>
        </div>
        ${loading ? html`<div class="nb-map-skeleton" aria-label="載入中"></div>`
          : items.length ? html`<div class="nb-map-strip">${items.map(item => html`
              <${NeighborhoodMapCard} key=${mapCenterKey(centerFromItem(item))} item=${item}
                onCenter=${moveTo} onOpen=${onOpenItem} />`)}</div>`
          : html`<div class="nb-map-empty">${unavailable || "這個方向沒有可用的鄰居。"}</div>`}
      </section>`;
  };

  return html`
    <div ref=${dialogRef} class="nb-map-backdrop" role="dialog" aria-modal="true" aria-label="四方向探索">
      <header class="nb-map-head">
        <button type="button" class="btn-secondary" onClick=${onClose}>← 回到媒體庫</button>
        <div class="nb-map-title"><span class="kicker">Visual neighborhood</span><strong>四方向探索</strong></div>
        <div class="nb-map-history" aria-label="探索歷史">
          <button type="button" class="btn-icon btn-secondary" disabled=${at === 0} onClick=${() => step(-1)} aria-label="上一站">←</button>
          <span>${at + 1} / ${history.length}</span>
          <button type="button" class="btn-icon btn-secondary" disabled=${at >= history.length - 1} onClick=${() => step(1)} aria-label="下一站">→</button>
        </div>
      </header>
      <main class="nb-map-stage">
        ${failure ? html`<div class="nb-map-failure"><strong>載入失敗</strong><span>${failure}</span><button class="btn-secondary" onClick=${() => setCenter({ ...center })}>重試</button></div>` : null}
        ${renderGroup("clothing", "衣著", "north")}
        ${renderGroup("pose", "姿勢", "west")}
        ${renderGroup("scene", "場景", "east")}
        ${renderGroup("person", "人物", "south")}
        <section class="nb-map-center" aria-label="目前中心">
          <div class="nb-map-center-media">${centerThumb}</div>
          <span>目前中心</span><strong title=${centerLabel}>${centerLabel}</strong>
        </section>
        <section class="nb-map-overall" aria-label="整體相近">
          <div class="nb-map-overall-head">整體相近</div>
          ${loading ? null : (group("overall") && group("overall").items || []).filter(item => mapCenterKey(centerFromItem(item)) !== mapCenterKey(center)).slice(0, 4).map(item => html`
            <${NeighborhoodMapCard} key=${mapCenterKey(centerFromItem(item))} item=${item} onCenter=${moveTo} onOpen=${onOpenItem} />`)}
        </section>
      </main>
      <footer class="nb-map-foot">點任何媒體繼續探索；每個方向都保留自己的相似原因。</footer>
    </div>`;
}

// ---------- image detail modal ----------
function useImageDetail(imageId) {
  const [result, setResult] = useState(null);
  const request = useRef(0);
  const currentId = useRef(imageId);
  currentId.current = imageId;
  const load = useCallback(async () => {
    const generation = ++request.current;
    try {
      const detail = await api(`/api/images/${imageId}`);
      if (generation === request.current && currentId.current === imageId)
        setResult({ id: imageId, detail, error: null });
    } catch (e) {
      if (generation === request.current && currentId.current === imageId)
        setResult({ id: imageId, detail: null, error: e.message || tr("無法載入這個項目") });
    }
  }, [imageId]);
  useEffect(() => {
    load();
    return () => { ++request.current; };
  }, [load]);
  const isCurrent = Boolean(result && result.id === imageId);
  return {
    detail: isCurrent ? result.detail : null,
    error: isCurrent ? result.error : null,
    loading: !isCurrent,
    load,
  };
}

// Always open the detail view with the default panel instead of carrying over "Find similar";
// preserve the current panel state (e.g. collapsed or similarity) while paging within the same session.
const defaultViewerPanel = () => null;
const readViewerFilmstrip = () => {
  if (window.matchMedia("(max-width: 820px)").matches) return false;
  try { return localStorage.getItem("lis.viewerFilmstrip") !== "false"; } catch (e) { return true; }
};
function formatAspectLabel(w, h) {
  if (!w || !h) return "";
  const r = w / h;
  const known = [
    [1, "1:1"], [4 / 3, "4:3"], [3 / 4, "3:4"], [3 / 2, "3:2"], [2 / 3, "2:3"],
    [16 / 9, "16:9"], [9 / 16, "9:16"], [16 / 10, "16:10"], [10 / 16, "10:16"],
    [5 / 4, "5:4"], [4 / 5, "4:5"], [21 / 9, "21:9"],
  ];
  for (const [ratio, label] of known) {
    if (Math.abs(r - ratio) / ratio < 0.025) return label;
  }
  return r >= 1 ? `${r.toFixed(2)}:1` : `1:${(1 / r).toFixed(2)}`;
}
function formatMtimeLabel(mtime) {
  if (!mtime) return "";
  const d = new Date(mtime * 1000);
  if (isNaN(d.getTime())) return "";
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}

function ViewerHeader({ name, path, meta, onClose, titleExtra, similar, album, favorite,
                        downloadHref, view, info, more, onTrash }) {
  return html`
    <header class="detail-head vw-head">
      <button type="button" class="vw-ibtn" aria-label=${tr("關閉（Esc）")} title=${tr("關閉 (Esc)")}
              onClick=${onClose}><${Icon} name="close" size=${16} /></button>
      <div class="vw-title">
        <span class="vw-fname" title=${path || name}>${name}</span>
        ${meta ? html`<span class="vw-meta">${meta}</span>` : null}
        ${titleExtra}
      </div>
      <div class="vw-actions">
        ${similar}
        <${ViewerAlbumMenu} ...${album} />
        <button type="button" class=${"vw-ibtn" + (favorite.active ? " fav" : "")} aria-pressed=${favorite.active}
                aria-label=${favorite.label} title=${favorite.title} onClick=${favorite.toggle}>
          <${IconFavorite} size=${17} filled=${favorite.active} />
        </button>
        <a class="vw-ibtn vw-dl" href=${downloadHref} download=${name}
           aria-label=${tr("下載")} title=${tr("下載")}><${Icon} name="download" size=${17} /></a>
        <span class="vw-sep"></span>
        <button type="button" class="vw-ibtn vw-imm-btn" aria-pressed=${view.active}
                aria-label=${view.label} title=${view.title} onClick=${view.toggle}>
          <${Icon} name="maximize" size=${16} />
        </button>
        <button type="button" class=${"vw-ibtn" + (info.active ? " on" : "")} aria-pressed=${info.active}
                aria-controls=${info.active ? info.controls : undefined}
                aria-label=${tr("資訊")} title=${tr("資訊 (I)")} onClick=${info.toggle}>
          <${Icon} name="info" size=${17} />
        </button>
        ${more}
        <span class="vw-sep vw-sep-danger"></span>
        <button type="button" class="vw-ibtn vw-trash" aria-label=${tr("移到回收桶")} title=${tr("移到回收桶（30 天內可還原）")}
                onClick=${onTrash}><${Icon} name="trash" size=${17} /></button>
      </div>
    </header>`;
}

function ViewerAlbumMenu({ open, onToggle, onClose, collections, onPick, onCreate }) {
  return html`
    <div class="vw-album">
      <button type="button" class=${"vw-ibtn" + (open ? " on" : "")} aria-haspopup="menu" aria-expanded=${open}
              aria-label=${tr("加到相簿")} title=${tr("加到相簿")} onClick=${onToggle}>
        <${Icon} name="folderPlus" size=${17} />
        ${collections.some(c => c.all_selected) ? html`<span class="vw-ibtn-dot" aria-hidden="true"></span>` : null}
      </button>
      ${open ? html`
        <div class="vw-pop-mask" onClick=${onClose}></div>
        <div class="vw-pop" role="menu" aria-label=${tr("加到相簿")}>
          <span class="vw-pop-title">${tr("加到相簿")}</span>
          ${collections.map(c => {
            const cover = (c.covers || [])[0];
            return html`
              <button key=${c.id} type="button" role="menuitemcheckbox" aria-checked=${Boolean(c.all_selected)}
                      class="vw-pop-item" onClick=${() => onPick(c)}>
                <span class="vw-pop-thumb">${cover ? (cover.type === "video"
                  ? html`<img src=${videoThumbUrl(cover.video_id, cover.ts)} alt="" />`
                  : html`<img src=${imageThumbUrl(cover.id)} alt="" />`) : null}</span>
                <span class="vw-pop-name">${c.name}</span>
                ${c.all_selected ? html`<span class="vw-pop-check"><${Icon} name="check" size=${14} /></span>` : null}
              </button>`;
          })}
          ${collections.length ? html`<div class="vw-pop-sep"></div>` : null}
          <button type="button" role="menuitem" class="vw-pop-item dim" onClick=${onCreate}>
            <${Icon} name="plus" size=${14} />${tr("新相簿…")}</button>
        </div>` : null}
    </div>`;
}

function ViewerPanelHead({ label, badge, onClose }) {
  return html`<div class="vw-panel-head">
    <span class="vw-panel-title">${label}</span>
    ${badge ? html`<span class="vw-ext-badge">${badge}</span>` : null}
    <span class="grow"></span>
    <button type="button" class="vw-panel-x" title=${tr("收起 (Esc)")} aria-label=${tr("收起")} onClick=${onClose}>
      <${Icon} name="close" size=${14} />
    </button>
  </div>`;
}

function ViewerStats({ items }) {
  return html`<section class="vw-info-sec">
    <div class="vw-stat-grid">
      ${items.map(({ label, value, sub, wide }) => html`
        <div class=${"vw-stat-card" + (wide ? " wide" : "")} key=${label}>
          <span class="vw-stat-k">${label}</span>
          <span class="vw-stat-v">${value || "—"}</span>
          ${sub ? html`<span class="vw-stat-sub">${sub}</span>` : null}
        </div>`)}
    </div>
  </section>`;
}

function ViewerLocation({ path, loading, onCopy }) {
  return html`<section class="vw-info-sec">
    <div class="vw-sec-head">
      <span class="vw-kicker">${tr("位置")}</span>
      ${onCopy ? html`
        <button type="button" class="vw-copy-btn" onClick=${onCopy} title=${tr("複製檔案路徑")}>
          <${Icon} name="copy" size=${12} /><span>${tr("複製")}</span>
        </button>` : null}
    </div>
    <div class="vw-path-box" title=${path}>${path || (loading ? tr("載入中…") : "—")}</div>
  </section>`;
}

function ViewerAlbums({ albums, onRemove, onAdd }) {
  return html`<section class="vw-info-sec">
    <div class="vw-sec-head">
      <span class="vw-kicker">${tr("相簿")}${albums.length ? ` · ${albums.length}` : ""}</span>
    </div>
    <div class="v2-dt-chips">
      ${albums.map(c => html`
        <span class="vw-album-chip" key=${c.id}>
          <${Icon} name="folder" size=${12} />
          <span>${c.name}</span>
          <button type="button" aria-label=${tr("從「{name}」移除", { name: c.name })}
                  onClick=${() => onRemove(c)}>×</button>
        </span>`)}
      <button type="button" class="v2-dt-addtag" onClick=${onAdd}>${tr("＋ 加到相簿")}</button>
    </div>
  </section>`;
}

async function copyViewerPath(path, container) {
  try {
    await navigator.clipboard.writeText(path);
    return true;
  } catch (_) {
    const active = document.activeElement;
    const field = document.createElement("textarea");
    field.value = path;
    field.style.position = "fixed";
    field.style.opacity = "0";
    container.appendChild(field);
    field.select();
    try { return document.execCommand("copy"); }
    catch (_) { return false; }
    finally { field.remove(); active?.focus({ preventScroll: true }); }
  }
}

function ViewerPeekFrame({ item }) {
  const ar = item.width && item.height ? (item.width / item.height).toFixed(4) : "1.5";
  const thumbSrc = imageThumbUrl(item.id, item);
  const fullSrc = imageFileUrl(item.id, item);
  const imgRef = useRef(null);
  const [fullReady, setFullReady] = useState(false);
  React.useLayoutEffect(() => {
    const img = imgRef.current;
    setFullReady(Boolean(img && img.complete && img.naturalWidth > 0));
  }, [item.id, fullSrc]);
  return html`
    <div class="pose-overlay-wrap vw-frame vw-frame-ghost" style=${{ "--ar": ar }}>
      <img class="vw-img-thumb" src=${thumbSrc} alt="" draggable="false" />
      <img ref=${imgRef} class=${"vw-img-full" + (fullReady ? " ready" : "")}
           src=${fullSrc} alt="" draggable="false"
           onLoad=${() => setFullReady(true)} />
    </div>`;
}

function DetailModal({ imageId: imageIdProp, tags, onClose, onLabeled, onTrashed,
                      axisState, items, onStep, toast, viewSource = "library",
                      onPlayVideo, libraryScope }) {
  const SLIDE_GAP = 28;
  const SLIDE_DUR_MS = 280;
  const dialogRef = useRef(null);
  const stageRef = useRef(null);
  const wrapRef = useRef(null);
  const fullImgRef = useRef(null);
  const dragRef = useRef(null);
  const touchSwipeRef = useRef(null);
  const suppressCloseRef = useRef(false);
  const immTimerRef = useRef(null);
  const slideSeqRef = useRef(0);
  const slideTimerRef = useRef(null);
  const swipeSettleTimerRef = useRef(null);
  const stepToRef = useRef(null);
  const [slide, setSlide] = useState(null);
  const [swipe, setSwipe] = useState(null);
  const clearSlide = useCallback((seq) => {
    clearTimeout(slideTimerRef.current);
    slideTimerRef.current = null;
    setSlide(cur => (cur && (seq == null || cur.seq === seq)) ? null : cur);
  }, []);

  React.useLayoutEffect(() => {
    const dialog = dialogRef.current;
    const opener = document.activeElement;
    dialog.showModal();
    return () => {
      dialog.close();
      if ((!opener?.isConnected || opener === document.body) && document.activeElement === document.body) {
        document.getElementById("main-content")?.focus({ preventScroll: true });
      }
    };
  }, []);
  // Changing photos, retrying, or collapsing a panel can remove its focused control.
  React.useLayoutEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog.contains(document.activeElement) || dialog === document.activeElement) {
      dialog.querySelector("button")?.focus({ preventScroll: true });
    }
  });
  // Clicking a similar result swaps inside the modal (innerId); resets when the outer selection changes.
  const [innerId, setInnerId] = useState(null);
  const [originName, setOriginName] = useState("");
  useEffect(() => {
    const restoreViewer = () => {
      const saved = (window.history.state || {}).similarViewer;
      const matches = saved && saved.baseId === imageIdProp;
      clearSlide();
      clearTimeout(swipeSettleTimerRef.current);
      setSwipe(null);
      setInnerId(matches ? saved.imageId : null);
      setOriginName(matches ? saved.originName : "");
    };
    restoreViewer();
    window.addEventListener("popstate", restoreViewer);
    return () => window.removeEventListener("popstate", restoreViewer);
  }, [imageIdProp]);
  const imageId = innerId != null ? innerId : imageIdProp;
  useViewRecorder("image", imageId, viewSource, () => null);
  const { detail, error: detailError, loading: detailLoading, load } = useImageDetail(imageId);
  const [showAllTags, setShowAllTags] = useState(false);
  const [tagFilter, setTagFilter] = useState("");
  // At most one side panel is open at a time: "sim", "info", or null.
  const [panel, setPanel] = useState(defaultViewerPanel);
  const [albumOpen, setAlbumOpen] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [immersive, setImmersive] = useState(false);
  const [immChromeVisible, setImmChromeVisible] = useState(true);
  const [filmstripOn, setFilmstripOn] = useState(readViewerFilmstrip);
  const [idxExpanded, setIdxExpanded] = useState(false);
  const togglePanel = (p) => {
    setAlbumOpen(false);
    setShortcutsOpen(false);
    setImmersive(false);
    setPanel(prev => prev === p ? null : p);
  };
  const toggleFilmstrip = () => {
    setFilmstripOn(prev => {
      const next = !prev;
      try { localStorage.setItem("lis.viewerFilmstrip", String(next)); } catch (e) {}
      return next;
    });
  };
  const toggleImmersive = () => {
    setAlbumOpen(false);
    setShortcutsOpen(false);
    setImmersive(prev => !prev);
  };
  const [membership, setMembership] = useState(null);
  const collectionRequest = useRef(0);
  const collections = membership && membership.id === imageId ? membership.collections : [];
  const [tagAddOpen, setTagAddOpen] = useState(false);
  // Per-image axis availability (not whether the index is built). The scene index may be complete
  // while a close-up still has no scene vector—there is no fix button for that, so explain it clearly.
  const [imageAxes, setImageAxes] = useState(null);
  // Rendered aspect ratio. The DB stores raw file dimensions, which may be swapped after browser
  // EXIF rotation; prefer loaded naturalWidth/Height and use detail dimensions only initially.
  const [natural, setNatural] = useState(null);
  const [fullLoadedId, setFullLoadedId] = useState(null);
  // Zoom and pan state (1 = fit stage, max 5x)
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  // Viewer-local toast (optionally with undo): 2.4s default, 5s with undo action.
  const [vToast, setVToast] = useState(null);
  const toastTimer = useRef(null);
  const say = useCallback((msg, undo) => {
    clearTimeout(toastTimer.current);
    setVToast({ msg, undo: undo || null });
    toastTimer.current = setTimeout(() => setVToast(null), undo ? 5000 : 2400);
  }, []);
  useEffect(() => () => {
    clearTimeout(toastTimer.current);
    clearTimeout(immTimerRef.current);
    clearTimeout(slideTimerRef.current);
    clearTimeout(swipeSettleTimerRef.current);
  }, []);
  const sim = window.useViewerSimilar({ imageId, sessionId: imageIdProp, open: panel === "sim" && !immersive, scope: libraryScope, say });

  const mediaList = useMemo(() => (items || []).filter(Boolean), [items]);
  const posIdx = useMemo(() => mediaList.findIndex(x => x.type !== "video" && Number(x.id) === Number(imageId)), [mediaList, imageId]);
  const listItem = posIdx >= 0 ? mediaList[posIdx] : null;
  const canStep = Boolean(onStep && innerId == null && mediaList.length > 1);

  const loadCollections = useCallback(() => {
    const generation = ++collectionRequest.current;
    post("/api/collections/membership", { image_ids: [imageId], video_ids: [] })
      .then(data => {
        if (generation === collectionRequest.current)
          setMembership({ id: imageId, collections: data.collections || [] });
      }).catch(() => {});
  }, [imageId]);
  useEffect(() => {
    loadCollections();
    return () => { ++collectionRequest.current; };
  }, [loadCollections]);

  // Reset zoom and transient overlays on photo switch; keep thumbnail visible to avoid flash.
  useEffect(() => {
    setNatural(null);
    setAlbumOpen(false);
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setDragging(false);
    setTagFilter("");
  }, [imageId]);

  // Preload full-resolution previous/next images in the background for smoother paging.
  useEffect(() => {
    if (!canStep || posIdx < 0) return;
    const timer = setTimeout(() => {
      const len = mediaList.length;
      const neighbors = [
        mediaList[(posIdx + 1) % len],
        mediaList[(posIdx - 1 + len) % len],
      ];
      neighbors.forEach(it => {
        if (!it || it.type === "video" || Number(it.id) === Number(imageId)) return;
        const preloadThumb = new Image();
        preloadThumb.src = imageThumbUrl(it.id, it);
        const preload = new Image();
        preload.src = imageFileUrl(it.id, it);
      });
    }, 120);
    return () => clearTimeout(timer);
  }, [canStep, posIdx, mediaList, imageId]);

  // In clean view, fade out hint controls after brief pointer inactivity and restore on move.
  useEffect(() => {
    if (!immersive) {
      clearTimeout(immTimerRef.current);
      setImmChromeVisible(true);
      return;
    }
    setImmChromeVisible(true);
    clearTimeout(immTimerRef.current);
    immTimerRef.current = setTimeout(() => setImmChromeVisible(false), 2200);
  }, [immersive]);
  const pokeImmersiveChrome = useCallback(() => {
    if (!immersive) return;
    setImmChromeVisible(true);
    clearTimeout(immTimerRef.current);
    immTimerRef.current = setTimeout(() => setImmChromeVisible(false), 2200);
  }, [immersive]);

  const showFilmstrip = Boolean(!immersive && filmstripOn && canStep);

  // Zoom and pan math helpers
  const clampPan = useCallback((z, x, y) => {
    if (z <= 1) return { x: 0, y: 0 };
    const stage = stageRef.current;
    const wrap = wrapRef.current;
    if (!stage || !wrap) return { x, y };
    const sr = stage.getBoundingClientRect();
    const baseW = wrap.offsetWidth || sr.width;
    const baseH = wrap.offsetHeight || sr.height;
    const maxX = Math.max(0, (baseW * z - sr.width) / 2 + 24);
    const maxY = Math.max(0, (baseH * z - sr.height) / 2 + 24);
    return {
      x: Math.max(-maxX, Math.min(maxX, x)),
      y: Math.max(-maxY, Math.min(maxY, y)),
    };
  }, []);

  const zoomTo = useCallback((nextZoom, clientX = null, clientY = null) => {
    const clampedZ = Math.max(1, Math.min(5, Number(nextZoom.toFixed(3))));
    if (clampedZ <= 1.02) {
      setZoom(1);
      setPan({ x: 0, y: 0 });
      return;
    }
    const stage = stageRef.current;
    if (stage && clientX != null && clientY != null) {
      const sr = stage.getBoundingClientRect();
      const ox = clientX - (sr.left + sr.width / 2);
      const oy = clientY - (sr.top + sr.height / 2);
      setPan(prev => {
        const ix = (ox - prev.x) / zoom;
        const iy = (oy - prev.y) / zoom;
        return clampPan(clampedZ, ox - ix * clampedZ, oy - iy * clampedZ);
      });
    } else {
      setPan(prev => clampPan(clampedZ, (prev.x / zoom) * clampedZ, (prev.y / zoom) * clampedZ));
    }
    setZoom(clampedZ);
  }, [zoom, clampPan]);

  const resetZoom = useCallback(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, []);

  const stepZoom = useCallback((factor) => {
    zoomTo(zoom * factor);
  }, [zoom, zoomTo]);

  // Wheel / trackpad pinch zoom on the stage (non-passive to prevent browser zoom and warnings).
  const wheelZoomRef = useRef(null);
  wheelZoomRef.current = (e) => {
    const t = e.target;
    if (t instanceof Element && t.closest(".vw-strip, .vw-filmstrip, .vw-hud, .vw-shortcuts-pop")) return;
    if (!e.deltaY) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
    zoomTo(zoom * factor, e.clientX, e.clientY);
  };
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const handler = (e) => wheelZoomRef.current && wheelZoomRef.current(e);
    el.addEventListener("wheel", handler, { passive: false });
    return () => el.removeEventListener("wheel", handler);
  }, []);

  // If a preloaded full image is already cached and decoded on mount, mark it ready immediately.
  React.useLayoutEffect(() => {
    const img = fullImgRef.current;
    if (img && img.complete && img.naturalWidth > 0) {
      setNatural({ w: img.naturalWidth, h: img.naturalHeight });
      setFullLoadedId(imageId);
    }
  }, [imageId]);

  // Double-click toggles quickly between 2.4x zoom and fit-to-stage
  const onPhotoDoubleClick = (e) => {
    const t = e.target;
    if (t instanceof Element && t.closest(".vw-box, button")) return;
    e.stopPropagation();
    if (zoom > 1.05) resetZoom();
    else zoomTo(2.4, e.clientX, e.clientY);
  };

  // Drag to pan when zoomed in; when fit, support touch swipe left/right to navigate
  const onStagePointerDown = (e) => {
    const t = e.target;
    if (t instanceof Element && t.closest("button, a, .vw-box, .vw-strip, .vw-filmstrip, .vw-hud, .vw-shortcuts-pop")) return;
    if (swipeSettleTimerRef.current) {
      clearTimeout(swipeSettleTimerRef.current);
      swipeSettleTimerRef.current = null;
    }
    if (swipe?.settling) setSwipe(null);
    if (zoom > 1.02 && e.button === 0) {
      e.preventDefault();
      e.currentTarget.setPointerCapture?.(e.pointerId);
      dragRef.current = {
        pointerId: e.pointerId,
        startX: e.clientX,
        startY: e.clientY,
        originX: pan.x,
        originY: pan.y,
        moved: false,
      };
      setDragging(true);
    } else if (e.pointerType === "touch" && canStep) {
      touchSwipeRef.current = {
        pointerId: e.pointerId,
        startX: e.clientX,
        startY: e.clientY,
        lastX: e.clientX,
        lastTime: Date.now(),
        vx: 0,
        locked: null,
      };
    }
  };
  const onStagePointerMove = (e) => {
    pokeImmersiveChrome();
    const d = dragRef.current;
    if (d && d.pointerId === e.pointerId) {
      const dx = e.clientX - d.startX;
      const dy = e.clientY - d.startY;
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) d.moved = true;
      setPan(clampPan(zoom, d.originX + dx, d.originY + dy));
      return;
    }
    const s = touchSwipeRef.current;
    if (!s || s.pointerId !== e.pointerId) return;
    const dx = e.clientX - s.startX;
    const dy = e.clientY - s.startY;
    if (s.locked === null) {
      if (Math.abs(dx) > 8 && Math.abs(dx) > Math.abs(dy) * 1.15) {
        s.locked = "x";
        e.currentTarget.setPointerCapture?.(e.pointerId);
        clearSlide();
      } else if (Math.abs(dy) > 12) {
        s.locked = "y";
      }
    }
    if (s.locked === "x") {
      const now = Date.now();
      const dt = Math.max(1, now - s.lastTime);
      s.vx = (e.clientX - s.lastX) / dt;
      s.lastX = e.clientX;
      s.lastTime = now;
      setSwipe({ dx, side: dx < 0 ? 1 : -1, settling: false });
    }
  };
  const onStagePointerUp = (e) => {
    const d = dragRef.current;
    if (d && d.pointerId === e.pointerId) {
      if (d.moved) {
        suppressCloseRef.current = true;
        setTimeout(() => { suppressCloseRef.current = false; }, 120);
      }
      dragRef.current = null;
      setDragging(false);
      return;
    }
    const s = touchSwipeRef.current;
    if (s && s.pointerId === e.pointerId) {
      touchSwipeRef.current = null;
      if (s.locked === "x") {
        suppressCloseRef.current = true;
        setTimeout(() => { suppressCloseRef.current = false; }, 160);
        const dx = e.clientX - s.startX;
        const stageW = stageRef.current?.clientWidth || 360;
        const commit = e.type !== "pointercancel"
          && (Math.abs(dx) > Math.min(stageW * 0.22, 96) || (Math.abs(s.vx) > 0.35 && Math.abs(dx) > 24));
        if (commit) {
          stepToRef.current?.(dx < 0 ? 1 : -1, dx);
        } else {
          setSwipe({ dx: 0, side: dx < 0 ? 1 : -1, settling: true });
          clearTimeout(swipeSettleTimerRef.current);
          swipeSettleTimerRef.current = setTimeout(() => setSwipe(null), 230);
        }
      }
    }
  };

  // Album popover: single click adds/removes.
  const toggleAlbum = async (c) => {
    try {
      if (c.all_selected) {
        await post(`/api/collections/${c.id}/remove`, { image_ids: [imageId], video_ids: [] });
        say(tr("已從「{name}」移除", { name: c.name }));
      } else {
        await post(`/api/collections/${c.id}/add`, { image_ids: [imageId] });
        say(tr("已加到「{name}」", { name: c.name }));
      }
      loadCollections();
    } catch (e) { say(e.message); }
  };
  const newAlbum = async () => {
    setAlbumOpen(false);
    const name = await window.v2Prompt({ title: tr("新相簿"), message: tr("請輸入新相簿名稱："), confirmLabel: tr("建立並加入") });
    if (!name || !name.trim()) return;
    try {
      const r = await post("/api/collections", { name: name.trim() });
      await post(`/api/collections/${r.id}/add`, { image_ids: [imageId] });
      say(tr("已加到「{name}」", { name: name.trim() }));
      loadCollections();
    } catch (e) { say(e.message); }
  };
  // Favorite maps to the default Favorites album (auto-created if missing); pressing again toggles it off.
  const favoriteCol = collections.find(c => c.name === "收藏");
  const isFavorite = Boolean(favoriteCol && favoriteCol.all_selected);
  const toggleFavorite = async () => {
    try {
      if (isFavorite) {
        await post(`/api/collections/${favoriteCol.id}/remove`, { image_ids: [imageId], video_ids: [] });
        say(tr("已取消最愛"));
      } else {
        const id = favoriteCol ? favoriteCol.id : (await post("/api/collections", { name: "收藏" })).id;
        await post(`/api/collections/${id}/add`, { image_ids: [imageId] });
        say(tr("已標為最愛"));
      }
      loadCollections();
    } catch (e) { say(e.message); }
  };

  const copyPath = async () => {
    if (!detail?.path) return;
    const copied = await copyViewerPath(detail.path, dialogRef.current);
    say(copied ? tr("已複製檔案路徑") : tr("無法複製檔案路徑"));
  };

  useEffect(() => {
    let cancelled = false;
    setImageAxes(null);
    api(`/api/neighborhood/${imageId}/axes`)
      .then(d => { if (!cancelled) setImageAxes(d.axes || {}); })
      .catch(() => { if (!cancelled) setImageAxes(null); });
    return () => { cancelled = true; };
  }, [imageId]);

  // Esc order: shortcuts sheet -> album popover -> exit clean view -> reset zoom -> cancel person pick -> collapse panel -> close viewer.
  const dismiss = (e) => {
    e.preventDefault();
    if (shortcutsOpen) setShortcutsOpen(false);
    else if (albumOpen) setAlbumOpen(false);
    else if (immersive) setImmersive(false);
    else if (zoom > 1.02) resetZoom();
    else if (detail && sim.cancelPick()) { /* canceled pending person pick */ }
    else if (detail && panel) setPanel(null);
    else onClose();
  };
  const onViewerKey = (e) => {
    if (e.key === "Tab") {
      const controls = [...dialogRef.current.querySelectorAll("button, a[href], input, select, textarea, [tabindex]")]
        .filter(el => el.tabIndex >= 0 && !el.matches(":disabled") && el.getClientRects().length);
      const first = controls[0], last = controls[controls.length - 1];
      if (first && last && e.target === (e.shiftKey ? first : last)) {
        e.preventDefault();
        (e.shiftKey ? last : first).focus();
      }
      return;
    }
    if (e.key === "Escape") { e.stopPropagation(); dismiss(e); return; }
    const k = e.key.toLowerCase();
    if ((e.ctrlKey || e.metaKey) && k === "k") { e.preventDefault(); e.stopPropagation(); return; }
    if (/input|textarea|select/i.test(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "?" || (e.shiftKey && e.key === "/")) { e.preventDefault(); setShortcutsOpen(v => !v); return; }
    if (k === "f") { e.preventDefault(); toggleImmersive(); return; }
    if (k === "g" && canStep) { e.preventDefault(); toggleFilmstrip(); return; }
    if (e.key === "+" || e.key === "=") { e.preventDefault(); stepZoom(1.3); return; }
    if (e.key === "-" || e.key === "_") { e.preventDefault(); stepZoom(1 / 1.3); return; }
    if (e.key === "0") { e.preventDefault(); resetZoom(); return; }
    if (k === "l") { e.preventDefault(); toggleFavorite(); return; }
    if (detail) {
      if (k === "s") { e.preventDefault(); togglePanel("sim"); return; }
      if (k === "i") { e.preventDefault(); togglePanel("info"); return; }
    }
    if (!canStep) return;
    if (e.key === "ArrowRight") { e.preventDefault(); stepToRef.current?.(1); }
    if (e.key === "ArrowLeft") { e.preventDefault(); stepToRef.current?.(-1); }
  };
  const dialogProps = { ref: dialogRef, onKeyDown: onViewerKey, onCancel: dismiss };

  const labelsByTag = {};
  const scoresByTag = {};
  if (detail) {
    [...(detail.confirmed || []), ...(detail.suggested || []), ...(detail.pending || [])]
      .forEach(t => {
        labelsByTag[t.tag_id] = t.label;
        scoresByTag[t.tag_id] = t.score;
      });
  }

  const setLabel = async (tagId, value) => {
    if (labelsByTag[tagId] === value) {
      await del(`/api/labels/${imageId}/${tagId}`);
    } else {
      await post("/api/labels", { image_id: imageId, tag_id: tagId, value });
    }
    load();
    onLabeled && onLabeled();
  };

  const trashImage = async () => {
    if (!await window.v2Confirm({ title: tr("移到回收桶"), message: tr("把這張圖移到回收桶？（30 天內可以還原）"), confirmLabel: tr("移到回收桶"), danger: true })) return;
    try {
      const result = await post("/api/trash", { image_ids: [imageId], include_undo: true });
      if (result.failed && result.failed.length) {
        say(tr("移除失敗:") + result.failed[0].error);
        return;
      }
      onTrashed && onTrashed(imageId);
      toast?.(trashSummary(result.trashed.length), result.undo_items);
      onClose();
    } catch (e) {
      say(e.message);
    }
  };

  const rawPath = detail?.path || listItem?.path || "";
  const fileName = rawPath ? rawPath.split(/[\\/]/).pop() : (listItem?.name || `#${imageId}`);
  const fileExt = fileName.includes(".") ? fileName.split(".").pop().toUpperCase().slice(0, 6) : "";
  // Contain-fit frame sized to the image aspect ratio against the stage bounds so the image fills
  // it exactly; person boxes overlay this same frame, so it must exclude letterbox margins.
  const arSource = natural
    || (detail && detail.width && detail.height ? { w: detail.width, h: detail.height } : null)
    || (listItem && listItem.width && listItem.height ? { w: listItem.width, h: listItem.height } : null);
  const aspectRatio = arSource && arSource.w > 0 && arSource.h > 0
    ? (arSource.w / arSource.h).toFixed(4) : "1.5";
  const dispW = natural?.w || detail?.width || listItem?.width || 0;
  const dispH = natural?.h || detail?.height || listItem?.height || 0;
  const megapixels = dispW && dispH && (dispW * dispH >= 100000)
    ? `${((dispW * dispH) / 1e6).toFixed(1)} MP` : "";
  const aspectText = formatAspectLabel(dispW, dispH);
  const confirmedPositive = (detail?.confirmed || []).filter(t => t.label === 1);
  const facesOf = (detail?.face && detail.face.faces) || [];
  const joinedAlbums = collections.filter(c => c.all_selected);
  const takenLabel = detail?.taken_at ? String(detail.taken_at).replace("T", " ").slice(0, 16)
    : (listItem?.taken_at ? String(listItem.taken_at).replace("T", " ").slice(0, 16) : "");
  const mtimeLabel = !takenLabel ? formatMtimeLabel(detail?.mtime || listItem?.mtime) : "";
  const timeDisplay = takenLabel || mtimeLabel;
  const posText = posIdx >= 0 && innerId == null
    ? `${(posIdx + 1).toLocaleString()} / ${mediaList.length.toLocaleString()}` : "";
  const metaLine = [timeDisplay, posText].filter(Boolean).join(" · ");
  // Per-item index status: report exact axis states when axisState is available; otherwise
  // (shared modal in albums, etc.) fall back to what this image itself supports.
  const indexRows = AXES.map(a => {
    const st = axisState ? axisState(a.k) : { avail: true, fixable: true };
    const mine = imageAxes && imageAxes[a.k];
    let avail = true, fixable = true;
    if (!st.avail) { avail = false; fixable = st.fixable !== false; }
    else if (mine && !mine.available) { avail = false; fixable = AXIS_FIXABLE_REASONS.includes(mine.reason); }
    return { k: a.k, label: a.name, avail, note: avail ? tr("可比對") : (fixable ? tr("還沒建立") : tr("這張沒有")) };
  });
  const readyAxesCount = indexRows.filter(r => r.avail).length;

  const suggestBlock = detail ? html`
    <div class="v2-dt-suggest">
      <div class="vw-tag-search">
        <${IconSearch} size=${13} />
        <input type="search" value=${tagFilter} placeholder=${tr("篩選標籤…")}
               aria-label=${tr("篩選標籤")}
               onInput=${(e) => setTagFilter(e.target.value)} />
      </div>
      ${(() => {
            // Hide already-labeled tags; sort unlabeled tags by value to the model:
            // early tags (<10 labels) surface likely positives, later ones surface uncertain items; tuck the rest under "More…".
            const q = tagFilter.trim().toLowerCase();
            const unlabeled = tags.filter(t => labelsByTag[t.id] == null
              && (!q || t.name.toLowerCase().includes(q)));
            const valueOf = (t) => {
              const s = scoresByTag[t.id];
              if (s == null) return -1;
              const c = labelCounts(t);
              return (c.pos + c.neg) < 10 ? s : 1 - Math.abs(s - 0.5) * 2;
            };
            const ranked = [...unlabeled].sort((a, b) => valueOf(b) - valueOf(a));
            const suggested = q ? ranked : ranked.slice(0, 3).filter(t => valueOf(t) >= 0);
            const rest = q ? [] : ranked.filter(t => !suggested.includes(t));
            const row = (t, reason) => html`
              <div key=${t.id} class="vw-tag-sug-item">
                <div class="taglabelrow">
                  <span class="tname">${t.name}
                    ${reason ? html` <span class="vw-tag-reason">${reason}</span>` : null}
                  </span>
                  <div class="vw-tag-acts">
                    <button type="button" class="small pos" title=${tr("符合")} aria-label=${tr("標記為符合")} onClick=${() => setLabel(t.id, 1)}>✓</button>
                    <button type="button" class="small neg" title=${tr("不符合")} aria-label=${tr("標記為不符合")} onClick=${() => setLabel(t.id, -1)}>✗</button>
                    <button type="button" class="small unc" title=${tr("不確定")} aria-label=${tr("標記為不確定")} onClick=${() => setLabel(t.id, 0)}>?</button>
                  </div>
                </div>
                ${scoresByTag[t.id] != null ? html`
                  <div class="confbar"><div style=${{ width: (scoresByTag[t.id] * 100).toFixed(1) + "%" }}></div></div>
                  <div class="conftext">${tr("信心度 {pct}%", { pct: (scoresByTag[t.id] * 100).toFixed(1) })}</div>` : null}
              </div>`;
            return html`
              ${!q && suggested.length ? html`<span class="vw-kicker">${tr("建議標記（最多 3 個）")}</span>` : null}
              ${suggested.map(t => row(t,
                !q ? ((labelCounts(t).pos + labelCounts(t).neg) < 10 ? tr("可能符合") : tr("不確定,值得標")) : null))}
              ${!q && !suggested.length && unlabeled.length ? html`
                <div class="mutetext">${tr("尚無分數可建議(先建索引/重打分)。")}</div>` : null}
              ${q && !unlabeled.length ? html`<div class="mutetext">${tr("沒有符合的標籤。")}</div>` : null}
              ${!q && !unlabeled.length ? html`<div class="mutetext">${tr("全部標籤都已標記過。")}</div>` : null}
              ${rest.length ? html`
                <button type="button" class="vw-ghost-sm vw-tag-more"
                        onClick=${() => setShowAllTags(v => !v)}>
                  ${showAllTags ? tr("收合") : tr("更多…({n})", { n: rest.length })}
                </button>
                ${showAllTags ? rest.map(t => row(t, null)) : null}` : null}`;
          })()}
      ${!tags.length ? html`<div class="mutetext">${tr("先到 整理 › 標籤 建立標籤。")}</div>` : null}
    </div>` : null;

  // Clicking a similar result pivots to it; remember the initial origin so the header offers "Back to …".
  const openSimItem = (it) => {
    if (it.type === "video") {
      if (onPlayVideo) onPlayVideo(it);
      else say(tr("影片請到圖庫開啟（在圖庫看全部結果）"));
      return;
    }
    if (it.id === imageId) return;
    const origin = innerId == null ? fileName : originName;
    // Each similar-result pivot is a history entry; save outer search and modal snapshots for back/forward.
    const current = window.history.state || {};
    const depth = current.similarViewer ? current.similarViewer.depth : 0;
    window.history.replaceState({ ...current, similarViewer: {
      baseId: imageIdProp, imageId: innerId, originName, depth,
    } }, "", window.location.href);
    window.history.pushState({ ...current, similarViewer: {
      baseId: imageIdProp, imageId: it.id, originName: origin, depth: depth == null ? null : depth + 1,
    } }, "", window.location.href);
    clearSlide();
    clearTimeout(swipeSettleTimerRef.current);
    setSwipe(null);
    if (innerId == null) setOriginName(fileName);
    setInnerId(it.id);
  };
  const downloadHref = `/api/file/${imageId}`;
  const badge = sim.mode === "parts" && sim.filledCount > 0 ? sim.filledCount : 0;
  const isFullReady = fullLoadedId === imageId;
  const zoomPct = Math.round(zoom * 100);

  const stepTo = (delta, fromPx = 0) => {
    if (!canStep || !delta) return;
    clearTimeout(swipeSettleTimerRef.current);
    swipeSettleTimerRef.current = null;
    clearTimeout(slideTimerRef.current);
    slideTimerRef.current = null;
    const len = mediaList.length;
    const targetItem = (posIdx >= 0 && len > 1)
      ? mediaList[((posIdx + delta) % len + len) % len]
      : null;
    const isTargetVideo = Boolean(targetItem && targetItem.type === "video");
    const expectedToId = !isTargetVideo && targetItem ? targetItem.id : null;
    if (!isTargetVideo && expectedToId != null && Number(expectedToId) === Number(imageId)) return;
    const reducedMotion = Boolean(
      window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches
    );
    setSwipe(null);
    setNatural(null);
    setAlbumOpen(false);
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setDragging(false);
    setTagFilter("");
    if (reducedMotion || isTargetVideo) {
      setSlide(null);
      onStep(delta);
      return;
    }
    const dir = delta > 0 ? 1 : -1;
    const stageW = stageRef.current?.clientWidth || 600;
    const span = Math.max(1, stageW + SLIDE_GAP);
    const rem = fromPx ? Math.max(0.28, Math.min(1, 1 - Math.abs(fromPx) / span)) : 1;
    const durationMs = Math.round(Math.max(150, Math.min(SLIDE_DUR_MS, SLIDE_DUR_MS * rem)));
    const outgoing = {
      id: imageId,
      thumbSrc: imageThumbUrl(imageId, detail || listItem),
      fullSrc: imageFileUrl(imageId, detail || listItem),
      fullReady: isFullReady,
      aspectRatio,
      alt: fileName,
    };
    const seq = ++slideSeqRef.current;
    setSlide({ seq, fromId: imageId, toId: expectedToId, dir, fromPx, durationMs, outgoing });
    slideTimerRef.current = setTimeout(() => clearSlide(seq), durationMs + 90);
    onStep(delta);
  };
  stepToRef.current = stepTo;

  const slideActive = Boolean(
    slide && slide.fromId !== imageId && (slide.toId == null || slide.toId === imageId)
  );
  const swipeNeighbor = (() => {
    if (!swipe || !canStep || posIdx < 0 || mediaList.length <= 1) return null;
    const side = swipe.side;
    const item = mediaList[(posIdx + side + mediaList.length) % mediaList.length];
    return item && item.type !== "video" && Number(item.id) !== Number(imageId) ? { item, side } : null;
  })();
  const shortcutItems = [
    ["← / →", tr("上一個 / 下一個媒體")],
    ["S", tr("找相似面板")],
    ["I", tr("資訊面板")],
    ["L", tr("標為最愛 / 取消")],
    ["F", tr("純淨檢視模式")],
    ["G", tr("顯示 / 隱藏縮圖列")],
    ["+ / − / 0", tr("放大 / 縮小 / 符合畫面")],
    [tr("雙擊 / 滾輪"), tr("依游標位置縮放")],
    ["Esc", tr("依序收起浮層、還原縮放或關閉")],
  ];

  return html`
    <dialog ...${dialogProps}
            class=${"modal-backdrop v2-detail" + (immersive ? " is-immersive" : "") + (zoom > 1.02 ? " is-zoomed" : "")}
            aria-modal="true" aria-label=${tr("詳細檢視")} aria-busy=${detailLoading && !detailError}
            onClick=${(e) => e.target === e.currentTarget && onClose()}>
      ${!immersive ? html`
        <${ViewerHeader} name=${fileName} path=${rawPath} meta=${metaLine} onClose=${onClose}
          titleExtra=${innerId != null ? html`
              <button type="button" class="vw-origin" onClick=${() => {
                const current = window.history.state || {};
                window.history.replaceState({ ...current, similarViewer: {
                  ...current.similarViewer, imageId: null, originName: "",
                } }, "", window.location.href);
                clearSlide();
                clearTimeout(swipeSettleTimerRef.current);
                setSwipe(null);
                setInnerId(null); setOriginName("");
              }}>
                <${Icon} name="undo" size=${13} />${tr("回到 {name}", { name: originName })}</button>` : null}
          similar=${html`<button type="button" class=${"vw-sim-btn" + (panel === "sim" ? " on" : "")} aria-pressed=${panel === "sim"}
                    disabled=${!detail} title=${tr("找相似 (S)")} onClick=${() => togglePanel("sim")}>
              <${IconSearch} size=${15} /><span>${tr("找相似")}</span>${badge ? html`<span class="vw-badge">${badge}</span>` : null}
            </button>`}
          album=${{ open: albumOpen, onToggle: () => { setShortcutsOpen(false); setAlbumOpen(v => !v); },
            onClose: () => setAlbumOpen(false), collections, onPick: toggleAlbum, onCreate: newAlbum }}
          favorite=${{ active: isFavorite, label: isFavorite ? tr("取消最愛") : tr("標為最愛"),
            title: isFavorite ? tr("取消最愛 (L)") : tr("標為最愛 (L)"), toggle: toggleFavorite }}
          downloadHref=${downloadHref} onTrash=${trashImage}
          view=${{ active: immersive, label: tr("純淨檢視"), title: tr("純淨檢視 (F)"), toggle: toggleImmersive }}
          info=${{ active: panel === "info", toggle: () => togglePanel("info") }} />` : null}

      <div class="modal vw-main">
        <div class=${"imgpane vw-stagecol" + (canStep ? " has-nav" : "") + (dragging ? " is-dragging" : "")}
             onPointerMove=${pokeImmersiveChrome}
             onClick=${(e) => {
               if (suppressCloseRef.current || zoom > 1.02) return;
               const t = e.target;
               if (t instanceof Element && t.closest(".pose-overlay-wrap, button, a, .vw-strip, .vw-filmstrip, .vw-hud, .vw-shortcuts-pop, .vw-error-banner")) return;
               if (immersive) setImmersive(false);
               else onClose();
             }}>
          ${immersive ? html`
            <div class=${"vw-imm-bar" + (immChromeVisible ? " show" : "")}>
              ${posText ? html`<span class="vw-imm-pos">${posText}</span>` : null}
              <button type="button" class="vw-imm-exit" onClick=${() => setImmersive(false)} title=${tr("退出純淨檢視 (F / Esc)")}>
                <${Icon} name="minimize" size=${14} /><span>${tr("退出純淨檢視")}</span>
              </button>
            </div>` : null}

          <div ref=${stageRef} class="imgstage vw-stage"
               onPointerDown=${onStagePointerDown}
               onPointerMove=${onStagePointerMove}
               onPointerUp=${onStagePointerUp}
               onPointerCancel=${onStagePointerUp}>
            ${detailError ? html`
              <div class="vw-error-banner" role="alert">
                <span>${detailError}</span>
                <button type="button" class="vw-swap" onClick=${load}>${tr("重試")}</button>
              </div>` : null}
            ${canStep ? html`
              <button type="button" class=${"vw-nav prev" + (immersive && !immChromeVisible ? " ghost" : "")}
                      aria-label=${tr("上一個（←）")} title=${tr("上一個 (←)")} onClick=${() => stepTo(-1)}>
                <${Icon} name="chevronLeft" size=${18} /></button>
              <button type="button" class=${"vw-nav next" + (immersive && !immChromeVisible ? " ghost" : "")}
                      aria-label=${tr("下一個（→）")} title=${tr("下一個 (→)")} onClick=${() => stepTo(1)}>
                <${Icon} name="chevronRight" size=${18} /></button>` : null}
            ${slideActive ? html`
              <div key=${"out-" + slide.seq}
                   class=${"vw-slide is-exiting " + (slide.dir > 0 ? "is-dir-next" : "is-dir-prev")}
                   style=${{ "--vw-from": `${slide.fromPx}px`, "--vw-dur": `${slide.durationMs}ms` }}
                   aria-hidden="true">
                <div class="pose-overlay-wrap vw-frame vw-frame-ghost"
                     style=${{ "--ar": slide.outgoing.aspectRatio }}>
                  <img class="vw-img-thumb" src=${slide.outgoing.thumbSrc} alt="" draggable="false" />
                  ${slide.outgoing.fullReady ? html`
                    <img class="vw-img-full ready" src=${slide.outgoing.fullSrc} alt="" draggable="false" />` : null}
                </div>
              </div>` : null}
            ${!slideActive && swipeNeighbor ? html`
              <div key=${"peek-" + swipeNeighbor.item.id}
                   class=${"vw-slide is-peek" + (swipe.settling ? " is-settling" : " is-swiping")}
                   style=${{
                     transform: `translate3d(calc(${swipe.dx}px + ${swipeNeighbor.side > 0 ? "100% + var(--vw-slide-gap, 28px)" : "-100% - var(--vw-slide-gap, 28px)"}), 0, 0)`,
                   }}
                   aria-hidden="true">
                <${ViewerPeekFrame} item=${swipeNeighbor.item} />
              </div>` : null}
            <div key=${"cur-" + imageId}
                 class=${"vw-slide is-active"
                   + (slideActive ? (" is-entering " + (slide.dir > 0 ? "is-dir-next" : "is-dir-prev")) : "")
                   + (!slideActive && swipe ? (swipe.settling ? " is-settling" : " is-swiping") : "")}
                 style=${slideActive
                   ? { "--vw-from": `${slide.fromPx}px`, "--vw-dur": `${slide.durationMs}ms` }
                   : (swipe ? { transform: `translate3d(${swipe.dx}px, 0, 0)` } : undefined)}
                 onAnimationEnd=${(e) => {
                   if (e.target === e.currentTarget && (e.animationName === "vwSlideInNext" || e.animationName === "vwSlideInPrev")) {
                     clearSlide(slide?.seq);
                   }
                 }}>
              <div ref=${wrapRef}
                   class=${"pose-overlay-wrap vw-frame" + (dragging ? " dragging" : "") + (zoom > 1.02 ? " zoomed" : "")}
                   style=${{
                     "--ar": aspectRatio,
                     transform: zoom > 1.001 || pan.x || pan.y
                       ? `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${zoom})` : undefined,
                   }}
                   onDoubleClick=${onPhotoDoubleClick}>
                <img class="vw-img-thumb" src=${imageThumbUrl(imageId, detail || listItem)} alt="" aria-hidden="true" draggable="false" />
                <img key=${imageId} ref=${fullImgRef}
                     class=${"vw-img-full" + (isFullReady ? " ready" : "")}
                     src=${imageFileUrl(imageId, detail || listItem)} alt=${fileName} draggable="false"
                     onLoad=${(e) => {
                       setNatural({ w: e.target.naturalWidth, h: e.target.naturalHeight });
                       setFullLoadedId(imageId);
                     }}
                     onError=${() => {
                       if (fullLoadedId === imageId) setFullLoadedId(null);
                     }} />
                <${window.ViewerSubjectBoxes} sim=${sim} />
              </div>
            </div>

            ${!sim.pickFor ? html`
              <div class=${"vw-hud" + (immersive && !immChromeVisible ? " ghost" : "")}
                   role="toolbar" aria-label=${tr("檢視控制")}>
                <button type="button" class="vw-hud-btn" disabled=${zoom <= 1.02}
                        aria-label=${tr("縮小")} title=${tr("縮小 (-)")} onClick=${() => stepZoom(1 / 1.3)}>
                  <${Icon} name="zoomOut" size=${14} />
                </button>
                <button type="button" class=${"vw-hud-pct" + (zoom > 1.02 ? " on" : "")}
                        aria-label=${tr("還原符合畫面")} title=${zoom > 1.02 ? tr("還原符合畫面 (0)") : tr("雙擊或滾輪縮放")}
                        onClick=${() => zoom > 1.02 ? resetZoom() : zoomTo(2)}>
                  ${zoomPct}%
                </button>
                <button type="button" class="vw-hud-btn" disabled=${zoom >= 4.98}
                        aria-label=${tr("放大")} title=${tr("放大 (+)")} onClick=${() => stepZoom(1.3)}>
                  <${Icon} name="zoomIn" size=${14} />
                </button>
                ${canStep && !immersive ? html`
                  <span class="vw-hud-sep"></span>
                  <button type="button" class=${"vw-hud-btn" + (filmstripOn ? " on" : "")} aria-pressed=${filmstripOn}
                          aria-label=${tr("縮圖列")} title=${tr("顯示 / 隱藏縮圖列 (G)")} onClick=${toggleFilmstrip}>
                    <${Icon} name="filmstrip" size=${14} />
                  </button>` : null}
                <span class="vw-hud-sep vw-hud-kbd-sep"></span>
                <button type="button" class=${"vw-hud-btn vw-hud-kbd" + (shortcutsOpen ? " on" : "")}
                        aria-expanded=${shortcutsOpen} aria-label=${tr("快捷鍵說明")} title=${tr("快捷鍵 (?)")}
                        onClick=${() => setShortcutsOpen(v => !v)}>
                  <${Icon} name="keyboard" size=${14} />
                </button>
              </div>` : null}

            ${shortcutsOpen ? html`
              <div class="vw-shortcuts-pop" role="dialog" aria-label=${tr("快捷鍵")}>
                <div class="vw-shortcuts-head">
                  <span>${tr("快捷鍵")}</span>
                  <button type="button" class="vw-panel-x" aria-label=${tr("關閉")} onClick=${() => setShortcutsOpen(false)}>
                    <${Icon} name="close" size=${13} />
                  </button>
                </div>
                <div class="vw-shortcuts-list">
                  ${shortcutItems.map(([k, desc]) => html`
                    <div class="vw-shortcut-row" key=${k}>
                      <kbd>${k}</kbd>
                      <span>${desc}</span>
                    </div>`)}
                </div>
              </div>` : null}
          </div>

          ${showFilmstrip ? html`
            <${window.ViewerFilmstrip} items=${mediaList} activeIndex=${posIdx}
              onSelect=${(targetIdx) => stepTo(targetIdx - posIdx)} label=${tr("媒體縮圖列")} />` : null}
        </div>

        ${!immersive && panel === "sim" && detail ? html`
          <${window.ViewerSimilarPanel} sim=${sim} imageId=${imageId} fileName=${fileName}
            onClose=${() => setPanel(null)} onApplied=${onClose} onOpen=${openSimItem} />` : null}

        ${!immersive && panel === "info" ? html`
          <aside class="vw-panel" aria-label=${tr("資訊")}>
            <${ViewerPanelHead} label=${tr("資訊")} badge=${fileExt} onClose=${() => setPanel(null)} />
            <div class="vw-panel-body vw-info-body">
              <${ViewerStats} items=${[
                { label: tr("尺寸"), value: dispW && dispH ? `${dispW} × ${dispH}` : null,
                  sub: [megapixels, aspectText].filter(Boolean).join(" · ") },
                { label: tr("大小"), value: (detail?.size || listItem?.size) ? fmtBytes(detail?.size || listItem?.size) : null,
                  sub: fileExt || tr("影像") },
                { label: takenLabel ? tr("拍攝時間") : tr("修改時間"), value: timeDisplay, wide: true },
              ]} />
              <${ViewerLocation} path=${rawPath} loading=${detailLoading} onCopy=${detail?.path ? copyPath : null} />
              <${ViewerAlbums} albums=${joinedAlbums} onRemove=${toggleAlbum} onAdd=${() => setAlbumOpen(true)} />

              <section class="vw-info-sec">
                <div class="vw-sec-head">
                  <span class="vw-kicker">${tr("標籤")}${confirmedPositive.length ? ` · ${confirmedPositive.length}` : ""}</span>
                </div>
                <div class="v2-dt-chips">
                  ${confirmedPositive.map(t => html`
                    <span class="v2-dt-tag" key=${t.tag_id}>${t.name}
                      <button type="button" aria-label=${tr("移除標籤 {name}", { name: t.name })}
                              onClick=${() => setLabel(t.tag_id, 1)}>×</button>
                    </span>`)}
                  <button type="button" class="v2-dt-addtag" aria-expanded=${tagAddOpen}
                          disabled=${!detail}
                          onClick=${() => setTagAddOpen(v => !v)}>${tr("＋ 加標籤")}</button>
                </div>
                ${tagAddOpen ? suggestBlock : null}
              </section>

              ${facesOf.length ? html`
                <section class="vw-info-sec">
                  <span class="vw-kicker">${tr("人物")} · ${facesOf.length}</span>
                  <div class="v2-dt-chips">
                    ${facesOf.map((f, i) => html`
                      <span class="person-chip vw-person-chip" key=${i}>
                        <${Icon} name="person" size=${12} />
                        ${f.person_name || (f.person_id != null ? tr("人物 #{id}", { id: f.person_id }) : tr("未分群"))}
                      </span>`)}
                  </div>
                </section>` : null}

              <section class="vw-info-sec vw-idx-sec">
                <button type="button" class="vw-idx-toggle" aria-expanded=${idxExpanded}
                        onClick=${() => setIdxExpanded(v => !v)}>
                  <span class=${"v2-dt-idx-dot" + (readyAxesCount === indexRows.length ? " ok" : "")}></span>
                  <span class="vw-kicker">${tr("這個項目的索引")}</span>
                  <span class="grow"></span>
                  <span class="vw-idx-summary">${tr("{ready}/{total} 已就緒", { ready: readyAxesCount, total: indexRows.length })}</span>
                  <${Icon} name="chevronDown" size=${13} className=${idxExpanded ? "rot" : ""} />
                </button>
                ${idxExpanded ? html`
                  <div class="vw-idx-list">
                    ${indexRows.map(r => html`
                      <div class="v2-dt-idx" key=${r.k}>
                        <span class=${"v2-dt-idx-dot" + (r.avail ? " ok" : "")}></span>
                        <span class="grow">${r.label}</span>
                        <span class="v2-dt-idx-note">${r.note}</span>
                      </div>`)}
                  </div>` : null}
              </section>

              <section class="vw-info-sec vw-mobile-danger">
                <div class="vw-mobile-acts">
                  <a class="vw-dl-full" href=${downloadHref} download=${fileName}>
                    <${Icon} name="download" size=${15} /><span>${tr("下載")}</span>
                  </a>
                  <button type="button" class="vw-trash-full" onClick=${trashImage}>
                    <${Icon} name="trash" size=${15} /><span>${tr("移到回收桶")}</span>
                  </button>
                </div>
              </section>
            </div>
          </aside>` : null}
      </div>
      ${vToast ? html`
        <div class="vw-toast" role="status" aria-live="polite">
          <span>${vToast.msg}</span>
          ${vToast.undo ? html`<button type="button" onClick=${() => { const fn = vToast.undo; setVToast(null); fn(); }}>${tr("復原")}</button>` : null}
        </div>` : null}
    </dialog>`;
}

// Video player lives in static/v2-player.js (window.VideoPlayerModal).

// After jumping from a video's "Find similar clips" to the library, Back should reopen the same timestamp.
// App restores playerReturn from the history entry into this prop; views reopen the player when present.
function useRestorePlayer(restorePlayer, onHandled, setPlaying) {
  useEffect(() => {
    if (!restorePlayer || !restorePlayer.video) return;
    setPlaying({ ...restorePlayer.video, startTs: restorePlayer.ts, rep_ts: restorePlayer.ts });
    onHandled && onHandled();
  }, [restorePlayer]); // eslint-disable-line
}

// ---------- Library history / back navigation ----------
// One history entry = an active set of search filters, or a photo/video modal opened over them.
// Unsubmitted text inside the input box does not count (q is excluded from the key).
const SEARCH_HISTORY_FIELDS = [
  "queryUsed", "similarTo", "similarSpace", "strictness",
  "filters", "alpha", "threshold", "matchMode", "media", "sort", "poseLikeFilter",
  "personIds", "personCount", "nudity", "frameSource", "imageQueryKey", "compKey",
  "dateMode", "dateFrom", "dateTo", "dirIds", "albumIds",
];
function stableJson(value) {
  if (Array.isArray(value)) return "[" + value.map(stableJson).join(",") + "]";
  if (value && typeof value === "object") {
    return "{" + Object.keys(value).sort().filter(k => value[k] !== undefined)
      .map(k => JSON.stringify(k) + ":" + stableJson(value[k])).join(",") + "}";
  }
  return JSON.stringify(value ?? null);
}
function searchHistoryKey(snap) {
  const s = snap || {};
  return stableJson(SEARCH_HISTORY_FIELDS.map(f => {
    const v = s[f];
    if (f === "filters") return normalizeTagFilters(v);
    if (f === "nudity") return normalizeNudity(v);
    return v === "" || v === undefined ? null : v;
  }));
}
function modalHistoryKey(snap) {
  if (!snap) return null;
  if (snap.selected != null) return "i" + snap.selected;
  const p = snap.playing;
  return p ? "v" + (p.video_id ?? p.id) : null;
}
// File objects for external image queries cannot live in history state; cache them here for in-tab back/forward.
const imageQueryFiles = new Map();
const IMAGE_QUERY_EXTS = new Set([
  ".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp",
  ".avif", ".heic", ".heif", ".tif", ".tiff", ".jxl", ".jfif",
]);
function isImageQueryFile(file) {
  if (!file) return false;
  if ((file.type || "").toLowerCase().startsWith("image/")) return true;
  const name = String(file.name || "");
  const dot = name.lastIndexOf(".");
  if (dot <= 0 || dot === name.length - 1) return false;
  return IMAGE_QUERY_EXTS.has(name.slice(dot).toLowerCase());
}
function imageFileError(file) {
  if (!isImageQueryFile(file)) {
    return tr("{name} 不是圖片。以圖搜圖只吃單一張圖片檔。", { name: (file && file.name) || tr("這個檔案") });
  }
  if (!file.size) return tr("圖片是空的。");
  if (file.size > 25 * 1024 * 1024) return tr("圖片超過 25MB 上限。");
  return null;
}
// Coalesce rapid updates from continuous controls (e.g. sliders) into a single history entry.
const SEARCH_HISTORY_COALESCE_MS = 1200;

// ---------- Library view ----------
// More filters > Date taken -> backend date_from/date_to. taken_at is a naive ISO string compared
// lexicographically, so end dates are padded to the last second of the day to be inclusive.
function dateRangeOf(mode, from, to) {
  if (mode === "year") return { from: `${new Date().getFullYear()}-01-01`, to: null };
  if (mode === "range") return { from: from || null, to: to ? `${to}T23:59:59` : null };
  return { from: null, to: null };
}

// Reset all library filters (used so "Search in album" starts from a clean slate).
const CLEAR_LIBRARY_CONDITIONS = {
  filters: {}, personIds: [], personCount: null, nudity: { classes: [] }, media: "all",
  dateMode: "any", dateFrom: "", dateTo: "", dirIds: [], albumIds: [], poseLikeFilter: null,
};

// Convert a smart-album rule into library filter state (for "Edit rule"). Fields without a
// library control (filename, OCR text, last N days) are preserved in extra and merged back on save.
function ruleToLibrarySearch(rule) {
  const r = rule || {};
  const date = r.date || {};
  const extra = {};
  if (r.name) extra.name = r.name;
  if (r.text) extra.text = r.text;
  if (date.mode === "last_days") extra.date = date;
  return {
    search: {
      filters: Object.fromEntries((r.tags || []).map(id => [String(id), "and"])),
      personIds: r.persons || [],
      personCount: r.person_count || null,
      nudity: { classes: r.nudity || [] },
      media: r.media || "all",
      dateMode: date.mode === "this_year" ? "year" : date.mode === "range" ? "range" : "any",
      dateFrom: date.mode === "range" ? (date.from || "") : "",
      dateTo: date.mode === "range" ? (date.to || "") : "",
      dirIds: r.dirs || [],
      albumIds: [],     // Rules cannot reference albums (avoids cycles)
    },
    extra,
  };
}

function readSavedLibrarySearch() {
  try { return JSON.parse(sessionStorage.getItem("lis:last-library-search") || "null") || {}; }
  catch (e) { return {}; }
}

function Library({ tags, toast, frameSearch, onFrameSearch, onFrameSearchHandled,
                  restorePlayer, onRestorePlayerHandled, onPoseDebug, onClothingDebug, onGo,
                  onOpenAlbum, scopes, onScopes, onTrashChanged, onOpenUpload }) {
  // Smart album currently being edited: {id, name, extra} | null.
  const [editingAlbum, setEditingAlbum] = useState(() => readSavedLibrarySearch().editingAlbum || null);
  const [q, setQ] = useState(() => (readSavedLibrarySearch().q || "").trim());
  // Match scopes (filename / semantic / OCR text) are owned by App and shared by both search bars.
  const ocrStatus = window.v2UseOcrStatus ? window.v2UseOcrStatus() : null;
  const ocrReady = window.v2OcrIsReady ? window.v2OcrIsReady(ocrStatus) : false;
  // When multiple scopes are enabled, page 1 unions results across scopes; pagination continues the last channel.
  const laneRef = useRef({ multi: false, extraCount: 0, primaryStart: 0, primaryFetched: 0, primaryTotal: 0 });
  const [loadedStart, setLoadedStart] = useState(0);
  const [loadingPrev, setLoadingPrev] = useState(false);
  const loadingPrevRef = useRef(false);
  const prependAnchorRef = useRef(null);
  const lastScrollTopRef = useRef(0);
  // More filters: date taken and folders (backend already supports date_from/date_to/dirs).
  const [dateMode, setDateMode] = useState(() => readSavedLibrarySearch().dateMode || "any");   // any | year | range
  const [dateFrom, setDateFrom] = useState(() => readSavedLibrarySearch().dateFrom || "");
  const [dateTo, setDateTo] = useState(() => readSavedLibrarySearch().dateTo || "");
  const [dirIds, setDirIds] = useState(() => readSavedLibrarySearch().dirIds || []);
  const [dirList, setDirList] = useState([]);
  // More filters > Albums: multi-select union matching both photos and videos; smart albums evaluate rules.
  const [albumIds, setAlbumIds] = useState(() => readSavedLibrarySearch().albumIds || []);
  const [albumList, setAlbumList] = useState([]);
  const [queryUsed, setQueryUsed] = useState(() => (readSavedLibrarySearch().queryUsed || "").trim());
  const [similarTo, setSimilarTo] = useState(() => readSavedLibrarySearch().similarTo ?? null);
  const [similarSpace, setSimilarSpace] = useState(() => readSavedLibrarySearch().similarSpace || "image");
  const [strictness, setStrictness] = useState("寬");   // Pose strictness: strict / medium / loose / looser
  const savedSearch = readSavedLibrarySearch();
  const [filters, setFilters] = useState(normalizeTagFilters(savedSearch.filters));   // tagId -> "and"(D-2)
  const [alpha, setAlpha] = useState(savedSearch.alpha ?? 0.7);
  const [threshold, setThreshold] = useState(savedSearch.threshold ?? 0.35);   // recall-first default (§8.1)
  const [matchMode, setMatchMode] = useState(savedSearch.matchMode || "explore"); // explore soft recall | strict Boolean
  const [media, setMedia] = useState(savedSearch.media || "all");   // all | photo | video | moments
  // "Moments" is the fourth media toggle: maps to media=video plus moments=1 on the backend so
  // searches target only saved frames. Endpoints without moments support treat it as video.
  const mediaApi = media === "moments" ? "video" : media;
  const momentsQs = media === "moments" ? "&moments=1" : "";
  const [poseLikeFilter, setPoseLikeFilter] = useState(savedSearch.poseLikeFilter || null);   // {image_id} | null; combinable filter that preserves text/tags
  const [persons, setPersons] = useState([]);
  const [personIds, setPersonIds] = useState(savedSearch.personIds || []);
  const [personCount, setPersonCount] = useState(savedSearch.personCount || null);
  // NudeNet nudity filter: multi-select {classes} (none / exposed / full); empty = any.
  const [nudity, setNudity] = useState(normalizeNudity(savedSearch.nudity));
  const [showRarePersons, setShowRarePersons] = useState(false);
  const [items, setItems] = useState([]);
  const [poseComparison, setPoseComparison] = useState(null);
  const [poseComparisonMode, setPoseComparisonMode] = useState("skeleton");
  const [total, setTotal] = useState(0);
  const [searchWarnings, setSearchWarnings] = useState([]);
  const [searchError, setSearchError] = useState(null);
  const [searchRetry, setSearchRetry] = useState(0);
  useMediaRestored(() => {
    setSearchRetry(n => n + 1);
    api("/api/stats").then(setStats).catch(() => {});
  });
  const [selected, setSelected] = useState(null);
  const [playing, setPlaying] = useState(null);   // video item currently in the player
  useRestorePlayer(restorePlayer, onRestorePlayerHandled, setPlaying);
  const [frameSource, setFrameSource] = useState(null);
  // External image query (e.g. screenshot lookup). Stores the File so media filter changes can resend it.
  const [imageQuery, setImageQuery] = useState(null);   // {file, name, url} | null
  const [loading, setLoading] = useState(false);
  // Each first-page reload bumps a generation counter; only the latest generation may commit results and clear loading.
  // Otherwise the initial fast unfiltered browse could resolve after a filtered search starts,
  // overwriting results with chronological media and clearing the loading spinner prematurely.
  // refreshing = first page is still in flight; previous results remain on screen.
  const fetchGenRef = useRef(0);
  const [refreshing, setRefreshing] = useState(false);
  const beginFetch = () => {
    const gen = ++fetchGenRef.current;
    if (typeof prependAnchorRef !== "undefined" && prependAnchorRef) prependAnchorRef.current = null;
    if (typeof loadingPrevRef !== "undefined" && loadingPrevRef) loadingPrevRef.current = false;
    if (typeof setLoadingPrev === "function") setLoadingPrev(false);
    if (typeof lastScrollTopRef !== "undefined" && lastScrollTopRef) lastScrollTopRef.current = 0;
    setSearchError(null);
    setSelection(new Set()); setLastSelected(null); setSelMenu(null);
    setLoading(true); setRefreshing(true);
    // New filters produce a new result set—scroll to top instead of keeping the prior scroll position.
    const scroller = scrollRef.current;
    if (scroller) scroller.scrollTop = 0;
    return gen;
  };
  const endFetch = (gen) => {
    if (gen !== fetchGenRef.current) return;
    setLoading(false); setRefreshing(false);
  };
  // Surface cold-start model loading instead of leaving an unexplained "Searching…" spinner.
  const [modelsLoading, setModelsLoading] = useState([]);
  useEffect(() => {
    if (!refreshing) { setModelsLoading([]); return; }
    let stop = false, timer = null;
    const poll = async () => {
      try {
        const data = await api("/api/models/loading");
        if (!stop) setModelsLoading(data.loading || []);
      } catch (e) { /* hint only; fall back to generic searching text */ }
      if (!stop) timer = setTimeout(poll, 800);
    };
    timer = setTimeout(poll, 300);
    return () => { stop = true; clearTimeout(timer); };
  }, [refreshing]);
  const searchingLabel = modelsLoading.length ? "載入模型中…" : "搜尋中…";
  const [filterOpen, setFilterOpen] = useState(false);
  // More filters > Visual similarity: reference slots and the apply toggle live in the composition.js
  // draft (survives reload). When enabled with >=1 slot, results sort via composition search.
  const [compApplied, setCompApplied] = useState(() => (window.compositionApplied ? window.compositionApplied() : false));
  const [compCount, setCompCount] = useState(() => window.compositionSlotCount ? window.compositionSlotCount() : 0);
  const [compSig, setCompSig] = useState(() => window.compositionSignature ? window.compositionSignature() : "");
  const [compReady, setCompReady] = useState(false);
  const [compKey, setCompKey] = useState(() => window.compositionHistoryKey ? window.compositionHistoryKey() : null);
  const compActive = compApplied && compCount > 0;
  // While composition apply is active, the composition effect refetches on changes; normal search must not overwrite it.
  const compActiveRef = useRef(compActive);
  compActiveRef.current = compActive;
  const setCompActive = (on) => { if (window.compositionSetApplied) window.compositionSetApplied(on); };
  useEffect(() => {
    const onChange = () => {
      setCompApplied(window.compositionApplied ? window.compositionApplied() : false);
      setCompCount(window.compositionSlotCount ? window.compositionSlotCount() : 0);
      setCompSig(window.compositionSignature ? window.compositionSignature() : "");
      setCompReady(window.compositionReady ? window.compositionReady() : false);
      setCompKey(window.compositionHistoryKey ? window.compositionHistoryKey() : null);
    };
    window.addEventListener("lis:composition", onChange);
    if (window.compositionEnsureResolved) window.compositionEnsureResolved();
    onChange();
    return () => window.removeEventListener("lis:composition", onChange);
  }, []);
  // Used by Maps exploration.
  const [mapSource, setMapSource] = useState(null);
  // Declared before runSearch to avoid TDZ errors if kept in the layout state section below.
  // Sort order only applies to pure browsing; with queries, similarity anchors, or ranked tags, the backend
  // ranks by relevance. `sortApplied` reports what was actually used so the dropdown disables itself
  // accurately instead of guessing and rendering a no-op control.
  const [sort, setSort] = useState(() => (readSavedLibrarySearch().sort === "added" ? "added" : "taken"));           // taken | added
  const [sortApplied, setSortApplied] = useState(null);
  const [selection, setSelection] = useState(new Set());
  const gridContainerRef = useRef(null);
  const [containerWidth, setContainerWidth] = useState(0);

  useEffect(() => {
    if (!gridContainerRef.current) return;
    const el = gridContainerRef.current;
    // clientWidth is in CSS px; getBoundingClientRect is scaled by body zoom,
    // which would compute justified rows 20% too wide.
    const update = () => {
      const w = el.clientWidth;
      if (w > 0) setContainerWidth(Math.floor(w));
    };
    update();
    let ro = null;
    if (typeof ResizeObserver !== "undefined") {
      ro = new ResizeObserver(update);
      ro.observe(el);
    } else {
      window.addEventListener("resize", update);
    }
    return () => {
      if (ro) ro.disconnect();
      else window.removeEventListener("resize", update);
    };
  }, []);
  const [lastSelected, setLastSelected] = useState(null);
  const [batchCollections, setBatchCollections] = useState([]);
  const [presets, setPresets] = useState([]);   // Saved filter presets (stored in backend settings)
  const [timelineMonths, setTimelineMonths] = useState([]);
  const PAGE = 60;
  const canLoadMore = !frameSearch && !frameSource && !imageQuery
    && !(similarTo != null && ["pose", "pose2d", "face", "caption"].includes(similarSpace));
  const loadMoreRef = useRef(null);
  const loadingMoreRef = useRef(false);

  // Back returns to the previous photo: "Find similar" replaces the entire result set,
  // so store the prior search filters and active photo in history state
  // and restore them on browser back/forward (including reopening the detail modal).
  const [frameRefreshTick, setFrameRefreshTick] = useState(0);
  const [restoreTick, setRestoreTick] = useState(0);
  const restoreRef = useRef(null);

  const snapshotSearch = (overrides = {}) => ({
    q, queryUsed, similarTo, similarSpace,
    strictness, filters, alpha, threshold, matchMode, media, poseLikeFilter,
    personIds, personCount, nudity, frameSource, selected, playing, sort,
    imageQueryKey: imageQuery ? imageQuery.key : null,
    compKey, composition: window.compositionSnapshot ? window.compositionSnapshot() : null,
    dateMode, dateFrom, dateTo, dirIds, albumIds, ...overrides,
  });

  const applySnapshot = (snap) => {
    setQ((snap.q || "").trim());
    setQueryUsed((snap.queryUsed || "").trim());
    setSimilarTo(snap.similarTo ?? null);
    setSimilarSpace(snap.similarSpace || "image");
    setStrictness(snap.strictness || "寬");
    setFilters(normalizeTagFilters(snap.filters));
    setAlpha(snap.alpha ?? 0.7);
    setThreshold(snap.threshold ?? 0.35);
    setMatchMode(snap.matchMode || "explore");
    setMedia(snap.media || "all");
    setPoseLikeFilter(snap.poseLikeFilter || null);
    setPersonIds(snap.personIds || []);
    setPersonCount(snap.personCount || null);
    setNudity(normalizeNudity(snap.nudity));
    setFrameSource(snap.frameSource || null);
    setSelected(snap.selected ?? null);
    setPlaying(snap.playing ?? null);
    setSort(snap.sort || "taken");
    if (snap.composition && window.compositionRestore
        && (snap.compKey ?? null) !== (window.compositionHistoryKey ? window.compositionHistoryKey() : null)) {
      window.compositionRestore(snap.composition);
    }
    const cachedImage = snap.imageQueryKey ? imageQueryFiles.get(snap.imageQueryKey) : null;
    setImageQuery(prev => {
      if (prev && prev.key === snap.imageQueryKey) return prev;
      if (prev && prev.url) URL.revokeObjectURL(prev.url);
      return cachedImage
        ? { ...cachedImage, key: snap.imageQueryKey, url: URL.createObjectURL(cachedImage.file) }
        : null;
    });
    setDateMode(snap.dateMode || "any");
    setDateFrom(snap.dateFrom || "");
    setDateTo(snap.dateTo || "");
    setDirIds(snap.dirIds || []);
    setAlbumIds(snap.albumIds || []);
    persistSearch({
      dateMode: snap.dateMode || "any", dateFrom: snap.dateFrom || "", dateTo: snap.dateTo || "",
      dirIds: snap.dirIds || [], albumIds: snap.albumIds || [],
      q: (snap.q || "").trim(), queryUsed: (snap.queryUsed || "").trim(),
      similarTo: snap.similarTo ?? null, similarSpace: snap.similarSpace || "image",
      filters: snap.filters || {}, alpha: snap.alpha ?? 0.7,
      threshold: snap.threshold ?? 0.35, matchMode: snap.matchMode || "explore",
      media: snap.media || "all", poseLikeFilter: snap.poseLikeFilter || null,
      personIds: snap.personIds || [], personCount: snap.personCount || null,
      nudity: normalizeNudity(snap.nudity),
      frameSource: snap.frameSource || null,
      sort: snap.sort || "taken",
    });
    restoreRef.current = snap;
    setRestoreTick(tick => tick + 1);
  };

  useEffect(() => {
    const snap = restoreRef.current;
    if (!restoreTick || !snap) return;
    // Rerun the restored search so results match the page being navigated back to.
    if (snap.frameSource) setFrameRefreshTick(tick => tick + 1);
    else if (snap.imageQueryKey && imageQueryFiles.has(snap.imageQueryKey)) return;   // by-image effect refetches itself
    else runSearch(0);
  }, [restoreTick]); // eslint-disable-line

  // Updated every render: popstate listener mounts once and reads current filters from this ref.
  const currentSnapRef = useRef(null);
  currentSnapRef.current = snapshotSearch();

  useEffect(() => {
    const onPop = () => {
      const state = window.history.state || {};
      const snap = state.librarySearch;
      if (!snap) return;
      if (searchHistoryKey(snap) === searchHistoryKey(currentSnapRef.current)) {
        // Opening/closing only the modal leaves results, scroll position, and loaded pages intact.
        setSelected(snap.selected ?? null);
        setPlaying(snap.playing ?? null);
      } else {
        applySnapshot(snap);
      }
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []); // eslint-disable-line

  // Sync current filters/modal with history: push an entry on filter change or modal open,
  // replace in place while stepping inside the modal, and go back when the modal closes.
  // After a popstate restore, state already matches history.state so nothing is pushed.
  // Defer comparison to the next task: React renders between popstate listeners
  // (App switches view before Library restores filters), so immediate comparison would push a bogus entry.
  const historyPushRef = useRef({ at: 0, entry: null });
  const frameSearchRef = useRef(frameSearch);
  frameSearchRef.current = frameSearch;
  const searchKey = searchHistoryKey(currentSnapRef.current);
  const modalKey = modalHistoryKey(currentSnapRef.current);
  const syncHistory = () => {
    const cur = window.history.state || {};
    const top = cur.librarySearch;
    const snap = currentSnapRef.current;
    const searchKey = searchHistoryKey(snap);
    const modalKey = modalHistoryKey(snap);
    const replace = (extra = {}) => {
      try { window.history.replaceState({ ...cur, view: "library", librarySearch: snap, ...extra }, "", window.location.href); } catch (e) {}
    };
    const push = (extra = {}) => {
      const entry = Date.now() + Math.random();
      try { window.history.pushState({ view: "library", librarySearch: snap, entry, ...extra }, "", "#library"); } catch (e) {}
      return entry;
    };
    // On initial mount, entries pushed externally (e.g. video "Find similar clips"),
    // or while a frame search is still running: adopt the current entry without pushing.
    const first = !historyPushRef.current.mounted;
    historyPushRef.current.mounted = true;
    if (first || cur.view !== "library" || !top || frameSearchRef.current) { replace({ modal: undefined }); return; }
    // Frame search finished: frameSource is now in filters, so drop frameSearch to avoid rerunning on revisit.
    if (cur.frameSearch) { replace({ frameSearch: undefined }); return; }
    const topSearch = searchHistoryKey(top);
    const topModal = modalHistoryKey(top);
    if (topSearch === searchKey && topModal === modalKey) return;
    if (topSearch !== searchKey) {
      const last = historyPushRef.current;
      const coalesce = !topModal && !modalKey && last.entry && cur.entry === last.entry
        && Date.now() - last.at < SEARCH_HISTORY_COALESCE_MS;
      if (coalesce) { replace(); historyPushRef.current = { ...last, at: Date.now() }; return; }
      historyPushRef.current = { mounted: true, at: Date.now(), entry: push() };
      return;
    }
    if (!topModal && modalKey) { push({ modal: true }); return; }
    const similarDepth = cur.similarViewer ? cur.similarViewer.depth : 0;
    if (topModal && !modalKey && cur.modal && Number.isInteger(similarDepth)) {
      // Skip both the similar-photo entry and the initial modal-open entry.
      try { window.history.go(-1 - similarDepth); } catch (e) {}
      return;
    }
    // Once the modal closes, no need for playerReturn to reopen the video (already saved in snapshot).
    replace(modalKey ? {} : { playerReturn: null, similarViewer: null, modal: undefined });
  };
  useEffect(() => {
    const timer = setTimeout(syncHistory, 0);
    return () => clearTimeout(timer);
  }, [searchKey, modalKey, frameSearch]); // eslint-disable-line

  const persistSearch = (overrides = {}) => {
    try {
      sessionStorage.setItem("lis:last-library-search", JSON.stringify({
        q, queryUsed, similarTo, similarSpace, filters, alpha, threshold,
        matchMode, media, poseLikeFilter, personIds, personCount, nudity, sort,
        dateMode, dateFrom, dateTo, dirIds, albumIds, editingAlbum, ...overrides,
      }));
    } catch (e) {}
  };
  useEffect(() => {
    persistSearch();
  }, [
    q, queryUsed, similarTo, similarSpace, filters, alpha, threshold,
    matchMode, media, poseLikeFilter, personIds, personCount, nudity, sort,
    dateMode, dateFrom, dateTo, dirIds, albumIds, editingAlbum,
  ]);

  const loadPresets = useCallback(async () => {
    try { setPresets(await api("/api/filter-presets")); } catch (e) {}
  }, []);
  useEffect(() => { loadPresets(); }, [loadPresets]);
  useEffect(() => {
    api("/api/persons").then(setPersons).catch(() => setPersons([]));
    api("/api/dirs").then(d => setDirList(Array.isArray(d) ? d : [])).catch(() => setDirList([]));
    api("/api/collections").then(a => setAlbumList(Array.isArray(a) ? a : [])).catch(() => setAlbumList([]));
  }, []);

  const selectedMedia = items.filter(item => selection.has(itemKey(item)));
  const selectedImages = selectedMedia.filter(item => item.type !== "video");
  const selectedVideos = selectedMedia.filter(item => item.type === "video");
  const currentItems = useRef(items);
  currentItems.current = items;
  const removeTrashed = gone => {
    if (!gone.size) return;
    const count = currentItems.current.filter(it => gone.has(itemKey(it))).length;
    setItems(prev => prev.filter(it => !gone.has(itemKey(it))));
    setTotal(prev => Math.max(0, prev - count));
    laneRef.current.primaryFetched = Math.max(
      laneRef.current.primaryStart || 0,
      laneRef.current.primaryFetched - count,
    );
    setSelection(prev => new Set([...prev].filter(k => !gone.has(k))));
    setLastSelected(null);
    onTrashChanged?.();
  };

  const batchMembershipRequest = useRef(0);
  const refreshBatchMembership = useCallback(async () => {
    const generation = ++batchMembershipRequest.current;
    setBatchCollections([]);
    const selectedNow = items.filter(item => selection.has(
      item.type === "video" ? `video:${item.video_id}` : `image:${item.id}`));
    if (!selectedNow.length) {
      setBatchCollections([]);
      return;
    }
    try {
      const result = await post("/api/collections/membership", {
        image_ids: selectedNow.filter(item => item.type !== "video").map(item => item.id),
        video_ids: selectedNow.filter(item => item.type === "video").map(item => item.video_id),
      });
      if (generation === batchMembershipRequest.current) setBatchCollections(result.collections || []);
    } catch (e) {
      if (generation === batchMembershipRequest.current) setBatchCollections([]);
    }
  }, [items, selection]);
  useEffect(() => {
    refreshBatchMembership();
    return () => { ++batchMembershipRequest.current; };
  }, [refreshBatchMembership]);

  const addSelectedToCollection = async (collectionId) => {
    if (!collectionId || !selectedMedia.length) return;
    try {
      const result = await post(`/api/collections/${collectionId}/add`, {
        image_ids: selectedImages.map(item => item.id),
        videos: selectedVideos.map(item => ({
          video_id: item.video_id,
          evidence_ts: item.rep_ts != null
            ? item.rep_ts
            : (item.segments && item.segments.length ? item.segments[0].rep_ts ?? item.segments[0].start : null),
          evidence_source: "search",
        })),
      });
      toast(result.added_count
        ? `已加入 ${result.added_count} 筆媒體${result.already_present_count ? `，${result.already_present_count} 筆原已存在` : ""}`
        : "選取的媒體都已在相簿中");
      await refreshBatchMembership();
    } catch (e) { toast(e.message); }
  };

  const chooseBatchCollection = async (e) => {
    const value = e.target.value;
    e.target.value = "";
    if (!value) return;
    if (value === "__new__") {
      const name = await window.v2Prompt({ title: "新相簿", message: "請輸入新相簿名稱：", confirmLabel: "建立並加入" });
      if (!name || !name.trim()) return;
      try {
        const created = await post("/api/collections", { name: name.trim() });
        await addSelectedToCollection(created.id);
      } catch (err) { toast(err.message); }
      return;
    }
    await addSelectedToCollection(parseInt(value, 10));
  };

  const toggleSelection = (item, index) => {
    const key = itemKey(item);
    const next = new Set(selection);
    if (next.has(key)) next.delete(key); else next.add(key);
    setSelection(next);
    setLastSelected(index);
  };
  const [bindLongPress, consumeLongPress] = useLongPress(toggleSelection);
  // Single selection model: hovering a thumbnail reveals a top-left checkbox to toggle selection;
  // clicking the thumbnail itself always opens the viewer (no separate batch-select mode toggle).
  // Keyboard/touch shortcuts remain: Ctrl/Cmd-click toggles, Shift-click selects range, long-press toggles.
  const selectionMode = selection.size > 0;

  const handleMediaClick = (event, item, index) => {
    // A long press already turned this gesture into a selection; the click the
    // browser fires afterwards must not undo it.
    if (consumeLongPress()) return;
    if (event.shiftKey && lastSelected != null) {
      const start = Math.min(lastSelected, index);
      const end = Math.max(lastSelected, index);
      const next = new Set(selection);
      for (let i = start; i <= end; i++) next.add(itemKey(items[i]));
      setSelection(next);
      setLastSelected(index);
    } else if (event.ctrlKey || event.metaKey || selectionMode) {
      toggleSelection(item, index);
    } else if (item.type === "video") {
      setPlaying(item);
    } else {
      event.currentTarget.querySelector(".v2-tile-open")?.focus({ preventScroll: true });
      setSelected(item.id);
    }
  };
  const clearSelection = useCallback(() => setSelection(new Set()), []);
  const applyBatchLabel = async (value, tagIdArg) => {
    const tagId = tagIdArg || document.getElementById("batchTag")?.value;
    if (!tagId || !selectedImages.length) return;
    try {
      await post("/api/labels/batch", {
        image_ids: selectedImages.map(item => item.id),
        tag_id: parseInt(tagId, 10),
        value,
      });
      toast(`已標記 ${selectedImages.length} 張照片`);
      const labeled = new Set(selectedImages.map(itemKey));
      setSelection(prev => new Set([...prev].filter(k => !labeled.has(k))));
    } catch (e) { toast(e.message); }
  };
  const savePreset = async () => {
    const name = await window.v2Prompt({ title: "儲存常用組合", message: "請輸入這個常用組合的名稱：", confirmLabel: "儲存" });
    if (!name || !name.trim()) return;
    try {
      await post("/api/filter-presets", {
        name: name.trim(), config: { filters, threshold, alpha, media, matchMode, personCount, nudity } });
      loadPresets();
      toast("已儲存常用組合");
    } catch (e) { toast(e.message); }
  };
  const applyPreset = (p) => {
    const c = p.config || {};
    setFilters(normalizeTagFilters(c.filters));
    if (c.threshold != null) setThreshold(c.threshold);
    if (c.alpha != null) setAlpha(c.alpha);
    if (c.media) setMedia(c.media);
    if (c.matchMode) setMatchMode(c.matchMode);
    setPersonCount(["1", "2", "3+"].includes(c.personCount) ? c.personCount : null);
    setNudity(normalizeNudity(c.nudity));
  };
  // Save as smart album: store current filters as a rule evaluated dynamically on each open.
  // Query text, image search, and similarity are ranking signals rather than filters and are not saved.
  const smartRule = () => ({
    tags: Object.keys(filters).map(Number),
    persons: personIds,
    person_count: personCount,
    nudity: nudity.classes,
    media: mediaApi,
    date: dateMode === "year" ? { mode: "this_year" }
      : dateMode === "range" && (dateFrom || dateTo) ? { mode: "range", from: dateFrom || null, to: dateTo || null }
      : { mode: "any" },
    dirs: dirIds,
  });
  // Edit rule: merge current library filters with unsupported fields preserved in extra.
  const editedRule = () => {
    const extra = (editingAlbum && editingAlbum.extra) || {};
    const rule = { ...smartRule(), ...(extra.name ? { name: extra.name } : {}), ...(extra.text ? { text: extra.text } : {}) };
    if (extra.date && rule.date.mode === "any") rule.date = extra.date;
    return rule;
  };
  const saveAlbumRule = async () => {
    if (!editingAlbum) return;
    try {
      const r = await put(`/api/collections/${editingAlbum.id}/rule`, { rule: editedRule() });
      toast(`已更新「${editingAlbum.name}」的規則：${r.rule_text}`);
      const id = editingAlbum.id;
      setEditingAlbum(null);
      persistSearch({ editingAlbum: null });
      onOpenAlbum && onOpenAlbum(id);
    } catch (e) { toast(e.message); }
  };
  const cancelAlbumRule = () => {
    if (!editingAlbum) return;
    const id = editingAlbum.id;
    setEditingAlbum(null);
    persistSearch({ editingAlbum: null });
    onOpenAlbum && onOpenAlbum(id);
  };
  const saveSmartAlbum = async () => {
    let preview;
    try { preview = await post("/api/smart-albums/preview", { rule: smartRule() }); }
    catch (e) { return toast(e.message); }
    const dropped = [queryUsed && `搜尋文字「${queryUsed}」`, imageQuery && "以圖搜圖", similarTo != null && "找相似"]
      .filter(Boolean);
    if (albumIds.length) toast("相簿條件不會存進規則：智慧相簿不能以其他相簿為範圍。");
    const name = await window.v2Prompt({
      title: "存成智慧相簿",
      message: `智慧相簿的規則：${preview.rule_text}\n目前符合 ${preview.count.toLocaleString()} 個項目，之後新增的檔案符合就會自動加入。`
        + (dropped.length ? `\n（${dropped.join("、")} 是排序不是篩選，不會存進規則。）` : "")
        + "\n\n請輸入相簿名稱：",
      confirmLabel: "建立智慧相簿",
    });
    if (!name || !name.trim()) return;
    try {
      await post("/api/collections", { name: name.trim(), rule: smartRule() });
      toast(`已存成智慧相簿「${name.trim()}」`);
      onGo && onGo("albums");
    } catch (e) { toast(e.message); }
  };
  const removePreset = async (p) => {
    if (!await window.v2Confirm({ title: "刪除常用組合", message: `刪除常用組合「${p.name}」？`, confirmLabel: "刪除", danger: true })) return;
    try { await del(`/api/filter-presets/${encodeURIComponent(p.name)}`); loadPresets(); }
    catch (e) { toast(e.message); }
  };

  // Shared filter params (tags, people, nudity, dates, folders…) and scope channels. Reused as
  // library filters by composition search so both paths never diverge.
  const searchLanes = (text, sim) => {
    const base = new URLSearchParams();
    if (sim != null) base.set("similar_to", sim);
    const req = Object.keys(filters);
    if (req.length) base.set("require", req.join(","));
    base.set("alpha", alpha);
    base.set("threshold", threshold);
    base.set("match_mode", matchMode);
    base.set("media", mediaApi);
    if (media === "moments") base.set("moments", "1");
    if (personIds.length) base.set("persons", personIds.join(","));
    if (personCount) base.set("person_count", personCount);
    if (nudity.classes.length) base.set("nudity", nudity.classes.join(","));
    const dr = dateRangeOf(dateMode, dateFrom, dateTo);
    if (dr.from) base.set("date_from", dr.from);
    if (dr.to) base.set("date_to", dr.to);
    if (dirIds.length) base.set("dirs", dirIds.join(","));
    if (albumIds.length) base.set("collections", albumIds.join(","));
    if (poseLikeFilter) {
      // Pose-like is a combinable filter (keeps text/tag filters) sharing the same strictness setting as pose2d/pose.
      base.set("pose_like", poseLikeFilter.image_id);
      base.set("pose_like_space", poseLikeFilter.space || "pose2d");
      base.set("pose_like_strictness", strictness);
    }
    base.set("sort", sort);

    // Match scopes: target filename (name=), OCR text (text=), and/or semantic query (q=).
    // The backend ANDs these params, so query each scope separately and merge; the last channel is
    // the primary one paginated on scroll. Without query text there is only a single channel.
    const act = window.v2ActiveScopes ? window.v2ActiveScopes(scopes || {}, ocrReady)
      : { name: false, semantic: true, ocr: false };
    const lanes = text && sim == null
      ? [act.name && "name", act.ocr && "text", act.semantic && "q"].filter(Boolean)
      : ["q"];
    if (!lanes.length) lanes.push("q");
    return { base, lanes };
  };
  const libraryQueries = () => {
    const scoped = queryUsed || Object.keys(filters).length || personIds.length || personCount || nudity.classes.length
      || dateMode !== "any" || dirIds.length || albumIds.length || poseLikeFilter || media === "moments";
    if (!scoped) return [];
    const { base, lanes } = searchLanes(queryUsed, null);
    return lanes.map(lane => {
      const params = new URLSearchParams(base);
      if (queryUsed) params.set(lane, queryUsed);
      return params.toString();
    });
  };

  const runSearch = useCallback(async (offset = 0, opts = {}) => {
    if (compActiveRef.current) return;
    const text = (("queryText" in opts ? opts.queryText : queryUsed) || "").trim();
    const sim = "similar" in opts ? opts.similar : similarTo;
    const space = "space" in opts ? opts.space : similarSpace;
    // Infinite-scroll pagination reuses the generation ID so stale pages cannot append after a new search or jump.
    const prepend = Boolean(opts.prepend);
    const replace = !prepend && (offset === 0 || Boolean(opts.replace));
    const pageLimit = opts.limit || PAGE;
    const gen = replace ? beginFetch() : fetchGenRef.current;
    if (prepend) {
      if (typeof setLoadingPrev === "function") setLoadingPrev(true);
      setSearchError(null);
    } else if (!replace) {
      setLoading(true); setSearchError(null);
    }
    const stale = () => gen !== fetchGenRef.current;
    try {
      if (sim != null && (space === "pose" || space === "pose2d")) {
        // Similar-pose uses a dedicated endpoint (results include pose_distance and matched bbox).
        // "pose" is the legacy 3D space name; the backend still accepts it and maps it to the same space
        // so old searches in browser history keep working.
        const data = await api(`/api/similar/${sim}?space=${space}&strictness=${encodeURIComponent(strictness)}&limit=200`);
        if (stale()) return;
        if (data.message) toast(data.message);
        setTotal(data.total);
        setPoseComparison(data);
        setPoseComparisonMode("skeleton");
        setItems(data.items);
        return;
      }
      setPoseComparison(null);
      if (sim != null && (space === "face" || space === "caption")) {
        const data = await api(`/api/similar/${sim}?space=${space}&limit=200`);
        if (stale()) return;
        if (data.message) toast(data.message);
        setTotal(data.total);
        setItems(data.items);
        return;
      }
      const { base, lanes } = searchLanes(text, sim);
      const laneParams = (lane, off, lim = pageLimit) => {
        const p = new URLSearchParams(base);
        if (text) p.set(lane, text);
        p.set("limit", lim);
        p.set("offset", off);
        return p;
      };
      const keyOf = (it) => it.type === "video" ? `v${it.video_id}` : `i${it.id}`;
      const primary = lanes[lanes.length - 1];
      const lr = laneRef.current;
      if (replace) {
        const extras = lanes.slice(0, -1);
        const [main, ...extraData] = await Promise.all([
          api("/api/search?" + laneParams(primary, offset, pageLimit)),
          ...extras.map(l => api("/api/search?" + laneParams(l, 0, PAGE)).catch(() => null)),
        ]);
        if (stale()) return;
        const seen = new Set();
        const merged = [];
        let extraCount = 0;
        extraData.forEach((d, i) => ((d && d.items) || []).forEach(it => {
          if (seen.has(keyOf(it))) return;
          seen.add(keyOf(it));
          merged.push({ ...it, lane: extras[i] });
          extraCount++;
        }));
        (main.items || []).forEach(it => {
          if (seen.has(keyOf(it))) return;
          seen.add(keyOf(it));
          merged.push(extras.length ? { ...it, lane: primary } : it);
        });
        const startOffset = extras.length ? 0 : offset;
        laneRef.current = { multi: extras.length > 0, extraCount, primaryStart: startOffset,
                            primaryFetched: main.next_offset ?? (offset + (main.items || []).length), primaryTotal: main.total || 0 };
        if (typeof setLoadedStart === "function") setLoadedStart(startOffset);
        if (typeof lastScrollTopRef !== "undefined" && lastScrollTopRef) lastScrollTopRef.current = 0;
        setSearchWarnings([].concat(main.warnings || [], ...extraData.map(d => (d && d.warnings) || []))
          .filter((w, i, all) => all.indexOf(w) === i));
        setSortApplied(extras.length ? "relevance" : (main.sort || null));
        setTotal(extras.length ? extraCount + (main.total || 0) : (main.total || 0));
        setTimelineMonths(extras.length ? [] : (main.timeline || []));
        setItems(merged);
        if (opts.replace) setSelection(new Set());
      } else if (prepend) {
        const data = await api("/api/search?" + laneParams(primary, offset, pageLimit));
        if (stale()) return;
        const got = data.items || [];
        const cur = laneRef.current;
        const scroller = typeof scrollRef !== "undefined" && scrollRef ? scrollRef.current : null;
        if (scroller && got.length && typeof prependAnchorRef !== "undefined" && prependAnchorRef) {
          prependAnchorRef.current = {
            prevScrollHeight: scroller.scrollHeight,
            prevScrollTop: scroller.scrollTop,
            nudgeUp: Boolean(opts.nudgeUp),
          };
        }
        laneRef.current = { ...cur, primaryStart: offset, primaryTotal: data.total || cur.primaryTotal };
        if (typeof setLoadedStart === "function") setLoadedStart(offset);
        setSearchWarnings(data.warnings || []);
        if (!cur.multi) setSortApplied(data.sort || null);
        setTotal(cur.multi ? cur.extraCount + (data.total || 0) : (data.total || 0));
        setItems(prev => {
          const seen = new Set(got.map(keyOf));
          return got.concat(prev.filter(it => !seen.has(keyOf(it))));
        });
      } else {
        const off = offset;
        const data = await api("/api/search?" + laneParams(primary, off, pageLimit));
        if (stale()) return;
        const got = data.items || [];
        const cur = laneRef.current;
        laneRef.current = { ...cur, primaryStart: cur.primaryStart || 0,
                            primaryFetched: data.next_offset ?? (off + got.length), primaryTotal: data.total || 0 };
        setSearchWarnings(data.warnings || []);
        if (!cur.multi) setSortApplied(data.sort || null);
        setTotal(cur.multi ? cur.extraCount + (data.total || 0) : (data.total || 0));
        setItems(prev => {
          const seen = new Set(prev.map(keyOf));
          return prev.concat(got.filter(it => !seen.has(keyOf(it))));
        });
      }
    } catch (e) {
      if (!stale()) {
        if (replace) setSelection(new Set());
        setSearchError({ message: e.message, offset, replace, prepend, retry: () => runSearch(offset, opts) });
      }
    } finally {
      if (replace) endFetch(gen);
      else if (prepend) { if (!stale() && typeof setLoadingPrev === "function") setLoadingPrev(false); }
      else if (!stale()) setLoading(false);
    }
  }, [queryUsed, similarTo, similarSpace, strictness, filters, alpha, threshold, matchMode, media, sort, poseLikeFilter, personIds, personCount, nudity, dateMode, dateFrom, dateTo, dirIds, albumIds, scopes, ocrReady, toast]);

  // Multi-channel merging deduplicates, so items may never reach total—track whether the primary channel finished.
  const moreAvailable = laneRef.current.primaryFetched < (laneRef.current.multi ? laneRef.current.primaryTotal : total);
  const loadNextPage = useCallback(() => {
    if (!canLoadMore || loading || loadingPrev || searchError || loadingMoreRef.current || loadingPrevRef.current || !moreAvailable) return;
    loadingMoreRef.current = true;
    const request = runSearch(laneRef.current.primaryFetched);
    Promise.resolve(request).finally(() => { loadingMoreRef.current = false; });
  }, [canLoadMore, moreAvailable, loading, loadingPrev, searchError, runSearch]);
  const prevAvailable = canLoadMore && !laneRef.current.multi && loadedStart > 0;
  const loadPrevPage = useCallback((opts = {}) => {
    const start = laneRef.current.primaryStart || 0;
    if (!canLoadMore || laneRef.current.multi || start <= 0
        || loading || loadingPrev || searchError || loadingPrevRef.current) return;
    const prevOffset = Math.max(0, start - PAGE);
    const prevLimit = start - prevOffset;
    loadingPrevRef.current = true;
    const request = runSearch(prevOffset, { prepend: true, limit: prevLimit, nudgeUp: Boolean(opts.nudgeUp) });
    Promise.resolve(request).finally(() => { loadingPrevRef.current = false; });
  }, [canLoadMore, loading, loadingPrev, searchError, runSearch]);

  useEffect(() => {
    const sentinel = loadMoreRef.current;
    if (!canLoadMore || searchError || !sentinel || !moreAvailable || typeof IntersectionObserver === "undefined") return;
    const observer = new IntersectionObserver((entries) => {
      if (entries[0] && entries[0].isIntersecting) loadNextPage();
    }, { rootMargin: "600px 0px" });
    observer.observe(sentinel);
    return () => observer.disconnect();
  }, [canLoadMore, searchError, items.length, loadNextPage, moreAvailable]);

  useEffect(() => {
    if (!compActive && !frameSearch && !frameSource && !imageQuery) runSearch(0);
  }, [compActive, filters, alpha, threshold, matchMode, strictness, media, sort, poseLikeFilter, personIds, personCount, nudity, dateMode, dateFrom, dateTo, dirIds, albumIds, scopes, ocrReady, frameSearch, frameSource, imageQuery, searchRetry]); // eslint-disable-line

  const imageScope = imageQuery ? new URLSearchParams(libraryQueries().map(qs => ["library", qs])).toString() : "";
  // Uploaded query images stay in memory only: POST raw body, never saved to disk or indexed.
  useEffect(() => {
    if (!imageQuery || frameSearch || frameSource) return;
    let cancelled = false;
    const gen = beginFetch();
    api(`/api/search/by-image?media=${encodeURIComponent(mediaApi)}${momentsQs}&limit=200${imageScope ? "&" + imageScope : ""}`, {
      method: "POST",
      headers: { "content-type": (imageQuery.file.type || "").toLowerCase().startsWith("image/") ? imageQuery.file.type : "image/png" },
      body: imageQuery.file,
    })
      .then(data => {
        if (cancelled || gen !== fetchGenRef.current) return;
        setItems(data.items || []);
        setTotal(data.total || 0);
        setSearchWarnings(data.warnings || []);
        if (data.message) toast(data.message);
      })
      .catch(e => {
        if (cancelled || gen !== fetchGenRef.current) return;
        setSelection(new Set());
        setSearchError({ message: e.message, offset: 0, retry: () => setSearchRetry(n => n + 1) });
      })
      .finally(() => endFetch(gen));
    return () => { cancelled = true; };
  }, [imageQuery, imageScope, media, searchRetry, frameSearch, frameSource]); // eslint-disable-line

  const clearImageQuery = useCallback(() => {
    setImageQuery(prev => {
      if (prev && prev.url) URL.revokeObjectURL(prev.url);
      return null;
    });
  }, []);

  const startImageQuery = (file) => {
    setQ(""); setQueryUsed(""); setSimilarTo(null); setFrameSource(null);
    persistSearch({ q: "", queryUsed: "", similarTo: null, frameSource: null });
    setImageQuery(prev => {
      if (prev && prev.url) URL.revokeObjectURL(prev.url);
      const key = "img" + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
      const name = file.name || "貼上的圖片";
      imageQueryFiles.set(key, { file, name });
      return { file, name, key, url: URL.createObjectURL(file) };
    });
  };

  useEffect(() => () => { if (imageQuery && imageQuery.url) URL.revokeObjectURL(imageQuery.url); },
    [imageQuery]);

  // Pasting a screenshot (Ctrl+V) is the natural entry point, but never intercept paste inside text inputs.
  const acceptImageRef = useRef(null);
  useEffect(() => {
    const onPaste = (e) => {
      const target = e.target;
      if (target && ["INPUT", "TEXTAREA"].includes(target.tagName)) return;
      const file = Array.from((e.clipboardData && e.clipboardData.files) || [])[0];
      if (file) { e.preventDefault(); acceptImageRef.current(file); }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, []);

  useEffect(() => {
    if (!frameSearch) return;
    // The player may have opened from image search, visual similarity, or a direction view. The new video frame
    // is the sole search source; keeping prior modes would overwrite these results on retry or media toggle.
    // Previous image query and composition draft stay in the history snapshot for Back navigation.
    clearImageQuery();
    setCompActive(false);
    setQ(""); setQueryUsed(""); setSimilarTo(null); setSimilarSpace("image");
    setPoseComparison(null); setSelected(null);
    setFrameSource({ ...frameSearch });
    let cancelled = false;
    const gen = beginFetch();
    api(`/api/similar-frame/${frameSearch.videoId}/${Math.round(frameSearch.ts * 1000)}?limit=200&media=${encodeURIComponent(mediaApi)}${momentsQs}&live=${frameSearch.live ? "true" : "false"}`)
      .then(data => {
        if (cancelled || gen !== fetchGenRef.current) return;
        setItems(data.items || []);
        setTotal(data.total || 0);
        setSearchWarnings(data.warnings || []);
        if (data.message) toast(data.message);
        const sourceTs = data.source && data.source.ts != null ? data.source.ts : frameSearch.ts;
        setFrameSource({ videoId: frameSearch.videoId, ts: sourceTs, live: Boolean(frameSearch.live) });
        setQ(""); setQueryUsed(""); setSimilarTo(null);
        persistSearch({ q: "", queryUsed: "", similarTo: null, media,
          frameSource: { videoId: frameSearch.videoId, ts: sourceTs, live: Boolean(frameSearch.live) } });
        onFrameSearchHandled && onFrameSearchHandled();
      })
      .catch(e => {
        if (cancelled || gen !== fetchGenRef.current) return;
        setSelection(new Set());
        setSearchError({ message: e.message, offset: 0, retry: () => setSearchRetry(n => n + 1) });
      })
      .finally(() => endFetch(gen));
    return () => { cancelled = true; };
  }, [frameSearch, media, searchRetry]); // eslint-disable-line

  useEffect(() => {
    if (!frameSource || frameSearch) return;
    let cancelled = false;
    const gen = beginFetch();
    api(`/api/similar-frame/${frameSource.videoId}/${Math.round(frameSource.ts * 1000)}?limit=200&media=${encodeURIComponent(mediaApi)}${momentsQs}&live=${frameSource.live ? "true" : "false"}`)
      .then(data => {
        if (cancelled || gen !== fetchGenRef.current) return;
        setItems(data.items || []);
        setTotal(data.total || 0);
        setSearchWarnings(data.warnings || []);
        if (data.message) toast(data.message);
        persistSearch({ media, frameSource });
      })
      .catch(e => {
        if (cancelled || gen !== fetchGenRef.current) return;
        setSelection(new Set());
        setSearchError({ message: e.message, offset: 0, retry: () => setSearchRetry(n => n + 1) });
      })
      .finally(() => endFetch(gen));
    return () => { cancelled = true; };
  }, [media, frameRefreshTick, searchRetry]); // eslint-disable-line

  const submit = (e) => {
    e.preventDefault();
    const text = q.trim();
    setQ(text);
    if (imageQuery) {
      setQueryUsed(text);
      if (text === queryUsed) setSearchRetry(n => n + 1);
      persistSearch({ q: text, queryUsed: text });
      return;
    }
    setFrameSource(null);
    clearImageQuery();
    setSimilarTo(null);
    setQueryUsed(text);
    persistSearch({ q: text, queryUsed: text, similarTo: null, similarSpace: "image", frameSource: null });
    runSearch(0, { queryText: text, similar: null });
  };
  const removePoseLikeFilter = () => setPoseLikeFilter(null);
  const toggleTag = (tagId) => setFilters(f => {
    const copy = { ...f };
    if (copy[tagId]) delete copy[tagId]; else copy[tagId] = "and";
    return copy;
  });

  const hasBoostTags = Object.keys(filters).length > 0;
  const poseDinoMeta = poseComparison && poseComparison.dino_comparison;
  const poseDinoReady = dinoComparisonAvailable(
    poseDinoMeta, poseComparison && poseComparison.hybrid_items);
  const choosePoseComparison = (mode) => {
    if (!poseComparison || (mode === "hybrid" && !poseDinoReady)) return;
    setPoseComparisonMode(mode);
    setItems(mode === "hybrid" ? poseComparison.hybrid_items : poseComparison.items);
  };
  const visiblePersons = persons.filter(p => showRarePersons || p.source_count >= 3 || personIds.includes(p.id));
  const rarePersonCount = persons.filter(p => p.source_count < 3 && !personIds.includes(p.id)).length;

  // ---------- Layout state (density, Immich-style filter bar/popover/dialog, top search bar) ----------
  const [density, setDensity] = useState(() => {
    try { return localStorage.getItem("lis.libDensity") === "dense" ? "dense" : "comfy"; } catch (e) { return "comfy"; }
  });
  const changeDensity = (d) => { setDensity(d); try { localStorage.setItem("lis.libDensity", d); } catch (e) {} };
  const [rail, setRail] = useState(null);              // tags | people | date | location | nud | similar | presets | null
  const [popoverLeft, setPopoverLeft] = useState(14);
  const [filterModalOpen, setFilterModalOpen] = useState(false);
  const [tagFilterQ, setTagFilterQ] = useState("");
  const [personFilterQ, setPersonFilterQ] = useState("");
  const [nudHelpOpen, setNudHelpOpen] = useState(false);
  const libMainRef = useRef(null);
  const [narrowFilters, setNarrowFilters] = useState(() => window.matchMedia("(max-width: 980px)").matches);
  useEffect(() => {
    const viewport = window.matchMedia("(max-width: 980px)");
    const sync = () => setNarrowFilters(viewport.matches);
    sync();
    viewport.addEventListener("change", sync);
    return () => viewport.removeEventListener("change", sync);
  }, []);
  useEffect(() => {
    if (window.__lisOpenFilterModal) {
      window.__lisOpenFilterModal = false;
      setFilterModalOpen(true);
    }
  }, []);
  const openFacet = useCallback((key, anchorEl = null) => {
    if (!key) { setRail(null); return; }
    setFilterModalOpen(false);
    const main = libMainRef.current;
    const btn = anchorEl || (main && main.querySelector(`.v2-fpill[data-filter-panel="${key}"]`));
    if (main && btn) {
      const mRect = main.getBoundingClientRect();
      const bRect = btn.getBoundingClientRect();
      const popWidth = key === "similar" ? 336 : key === "people" ? 360 : 310;
      const rawLeft = bRect.left - mRect.left;
      const maxLeft = Math.max(12, mRect.width - popWidth - 14);
      setPopoverLeft(Math.max(12, Math.min(rawLeft, maxLeft)));
    } else {
      setPopoverLeft(14);
    }
    setRail(key);
  }, []);
  const openSimilarityFilters = () => {
    openFacet("similar");
  };
  const closeRail = () => {
    const trigger = document.querySelector(`.v2-fpill[data-filter-panel="${rail}"]`);
    setRail(null);
    if (trigger) trigger.focus();
  };
  useEffect(() => {
    if (!rail) return;
    const onKey = (e) => {
      if (e.key !== "Escape" || e.defaultPrevented) return;
      if (document.querySelector('[role="dialog"], .modal-backdrop')) return;
      e.preventDefault(); e.stopPropagation();
      closeRail();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [rail]);
  // Close popover on outside click. Use click instead of pointerdown so dragging a card into a
  // similarity slot does not collapse the popover mid-drag; pointerdown inside (e.g. text selection
  // dragged out) is also ignored. Filter-bar buttons toggle themselves; dialogs and toasts count as inside.
  useEffect(() => {
    if (!rail) return;
    let downInside = false;
    const keep = (t) => t instanceof Element && !!t.closest(".v2-fpop, .v2-fbar, .v2-fpill, .mode-badge, [role=dialog], .modal-backdrop, .toast");
    const onDown = (e) => { downInside = keep(e.target); };
    const onClick = (e) => {
      if (!downInside && e.target.isConnected && !keep(e.target)) setRail(null);
      downInside = false;
    };
    document.addEventListener("pointerdown", onDown, true);
    document.addEventListener("click", onClick, true);
    return () => {
      document.removeEventListener("pointerdown", onDown, true);
      document.removeEventListener("click", onClick, true);
    };
  }, [rail]);
  const [advFilters, setAdvFilters] = useState(false);
  const [selMenu, setSelMenu] = useState(null);        // album | tag | null (action-bar dropdown)
  const [topSlot, setTopSlot] = useState(null);
  const scrollRef = useRef(null);
  const [scrollEl, setScrollEl] = useState(null);
  useEffect(() => {
    setTopSlot(document.getElementById("topstrip-search"));
    setScrollEl(scrollRef.current);
  }, []);
  // Preserve scroll position when prepending newer items; nudge up on top wheel-up so new items appear immediately.
  useLayoutEffect(() => {
    const anchor = prependAnchorRef.current;
    const scroller = scrollRef.current;
    if (!anchor || !scroller) return;
    prependAnchorRef.current = null;
    const delta = scroller.scrollHeight - anchor.prevScrollHeight;
    if (delta > 0) {
      const nudge = anchor.nudgeUp && anchor.prevScrollTop <= 16 ? Math.min(80, Math.floor(delta / 2)) : 0;
      const nextTop = Math.max(0, anchor.prevScrollTop + delta - nudge);
      scroller.scrollTop = nextTop;
      lastScrollTopRef.current = nextTop;
    }
  }, [items]);
  useEffect(() => {
    if (!scrollEl || !prevAvailable) return;
    let touchStartY = null;
    const onScroll = () => {
      const cur = scrollEl.scrollTop;
      const scrollingUp = cur < lastScrollTopRef.current;
      lastScrollTopRef.current = cur;
      if (scrollingUp && cur <= 400) loadPrevPage({ nudgeUp: false });
    };
    const onWheel = (e) => {
      if (e.deltaY < 0 && scrollEl.scrollTop <= 16) loadPrevPage({ nudgeUp: true });
    };
    const onTouchStart = (e) => {
      touchStartY = scrollEl.scrollTop <= 4 && e.touches && e.touches.length === 1 ? e.touches[0].clientY : null;
    };
    const onTouchMove = (e) => {
      if (touchStartY == null || !e.touches || e.touches.length !== 1) return;
      if (e.touches[0].clientY - touchStartY > 24 && scrollEl.scrollTop <= 4) {
        touchStartY = null;
        loadPrevPage({ nudgeUp: true });
      }
    };
    const onTouchEnd = () => { touchStartY = null; };
    scrollEl.addEventListener("scroll", onScroll, { passive: true });
    scrollEl.addEventListener("wheel", onWheel, { passive: true });
    scrollEl.addEventListener("touchstart", onTouchStart, { passive: true });
    scrollEl.addEventListener("touchmove", onTouchMove, { passive: true });
    scrollEl.addEventListener("touchend", onTouchEnd, { passive: true });
    return () => {
      scrollEl.removeEventListener("scroll", onScroll);
      scrollEl.removeEventListener("wheel", onWheel);
      scrollEl.removeEventListener("touchstart", onTouchStart);
      scrollEl.removeEventListener("touchmove", onTouchMove);
      scrollEl.removeEventListener("touchend", onTouchEnd);
    };
  }, [scrollEl, prevAvailable, loadPrevPage]);
  // Image dropped into another page's search bar: App stashes the file here before switching views.
  useEffect(() => {
    const f = window.__lisPendingImageFile;
    if (f) { window.__lisPendingImageFile = null; acceptImageFile(f); }
  }, []); // eslint-disable-line
  useEffect(() => {
    if (!selection.size) { setSelMenu(null); setLastSelected(null); }
  }, [selection]);
  useEffect(() => {
    if (!selMenu) return;
    const onKey = (e) => {
      if (e.key !== "Escape" || e.defaultPrevented) return;
      if (document.querySelector('[role="dialog"], .modal-backdrop')) return;
      e.preventDefault(); e.stopPropagation();
      setSelMenu(null);
    };
    const onOutside = (e) => {
      if (e.target instanceof Element && !e.target.closest(".v2-selmenu, .v2-selbar")) setSelMenu(null);
    };
    window.addEventListener("keydown", onKey, true);
    document.addEventListener("pointerdown", onOutside, true);
    return () => {
      window.removeEventListener("keydown", onKey, true);
      document.removeEventListener("pointerdown", onOutside, true);
    };
  }, [selMenu]);

  // ---------- Similarity axes (neighborhood) ----------
  const [nbNotes, setNbNotes] = useState([]);
  const [whyItem, setWhyItem] = useState(null);
  const [regionStatus, setRegionStatus] = useState(null);
  const [stats, setStats] = useState(null);

  useEffect(() => {
    api("/api/regions/status").then(setRegionStatus).catch(() => {});
    api("/api/stats").then(setStats).catch(() => {});
  }, []);

  // Real per-axis data availability. Coverage measures processed / eligible items;
  // fewer embeddings than processed items is expected (close-ups lack scenes, backs lack usable clothing boxes).
  const axisState = (k) => {
    const spaces = (regionStatus && regionStatus.spaces) || {};
    const covOf = (row) => row && row.eligible ? Math.round(row.indexed / row.eligible * 100) : 0;
    if (k === "overall") return { avail: true, note: "永遠可用" };
    if (k === "pose") {
      const n = stats && stats.pose_images;
      return n ? { avail: true, note: `${n.toLocaleString()} 張已建立姿態 · 嚴格度 ${strictness}` }
               : { avail: false, note: "姿態索引還沒建立,這個方向沒有資料" };
    }
    if (k === "person") {
      const n = stats && stats.face_images;
      return n ? { avail: true, note: `${(stats.persons || 0).toLocaleString()} 個人物分群` }
               : { avail: false, note: "人臉辨識沒有開啟" };
    }
    const row = spaces[k];
    if (!row || !row.indexed) return { avail: false, note: `${k === "scene" ? "場景" : k === "clothing" ? "衣著" : "互動"}索引還沒建立` };
    return { avail: true, note: `覆蓋率 ${covOf(row)}% · 尚未建索引的照片不會出現在這個方向` };
  };

  // Shared entry point for "Find similar": place this item in the matching slot (default "overall") and enable apply.
  const openDirections = useCallback((imageId, name, axisKey = null) => {
    setWhyItem(null);
    const axis = ["overall", "person", "pose", "clothing", "scene"].includes(axisKey) ? axisKey : "overall";
    addSimilarRef({ kind: "image", image_id: imageId }, axis);
  }, [clearImageQuery]); // eslint-disable-line

  const openNeighborhoodMap = useCallback((source) => {
    setSelected(null);
    setPlaying(null);
    setMapSource(source);
  }, []);

  const openMapItem = useCallback((item) => {
    if (item.type === "video") setPlaying({ ...item,
      startTs: item.evidence ? (item.evidence.jump_ts ?? 0) : item.rep_ts });
    else setSelected(item.id);
  }, []);

  const viewAllFromMap = useCallback((axis, source) => {
    setMapSource(null);
    if (source.type === "image") openDirections(source.id, source.name, axis);
    else toast("影片幀的完整方向清單會在下一階段接上；目前可直接點地圖媒體繼續探索。");
  }, [openDirections, toast]);

  // Shared validation for drop/file picker: non-image files or >25MB (backend limit).
  const acceptImageFile = (file) => {
    if (!file) return;
    const error = imageFileError(file);
    if (error) { toast(error); return; }
    setWhyItem(null);
    setCompActive(false);
    startImageQuery(file);
  };
  acceptImageRef.current = acceptImageFile;

  const inSimilarMode = compActive || imageQuery != null || similarTo != null || frameSource != null;
  const modeBadge = compActive ? "圖片相似"
    : imageQuery ? "以圖搜圖"
    : similarTo != null ? (similarSpace === "caption" ? "相似描述" : similarSpace === "face" ? "相似人物"
        : (similarSpace === "pose" || similarSpace === "pose2d") ? "相似姿態" : "相似影像")
    : frameSource ? "影片幀來源" : "";
  const sourceLine = compActive ? ""
    : imageQuery ? imageQuery.name
    : similarTo != null ? `#${similarTo}`
    : frameSource ? fmtTime(frameSource.ts) : "";
  const clearSimilar = () => {
    setCompActive(false);
    setWhyItem(null); setNbNotes([]);
    clearImageQuery();
    setSimilarTo(null); setSimilarSpace("image"); setFrameSource(null); setPoseComparison(null);
    persistSearch({ similarTo: null, similarSpace: "image", frameSource: null });
    runSearch(0, { similar: null, space: "image" });
  };

  const activeTagCount = Object.keys(filters).length;
  const weightMode = alpha <= 0.34 ? "tag" : alpha >= 0.7 ? "text" : "balanced";
  const setWeightMode = (mode) => setAlpha(mode === "tag" ? 0.25 : mode === "text" ? 0.85 : 0.55);
  const WEIGHT_HINT = {
    tag: "以標籤分類器的預測為主排序,文字只微調。",
    balanced: "文字語意與標籤預測各半。",
    text: "以文字語意為主排序,標籤只當條件。",
  };

  // ---------- Visual similarity (composition search) ranking ----------
  // When More filters > Visual similarity is applied, results come from /api/composition/search:
  // current library filters (tags, people, nudity, dates, folders, text…) narrow candidates, ranked by
  // similarity (text only filters candidates). Refetches when slots or filters change; if a slot is not
  // ready (loading or needs person pick), keep previous results and indicate which slot needs action.
  useEffect(() => {
    if (!compActive || !compReady || !window.compositionSearch || frameSearch) return;
    let cancelled = false;
    const gen = beginFetch();
    const library = libraryQueries();
    window.compositionSearch(200, { library: library.length ? library : null, media: mediaApi })
      .then(data => {
        if (cancelled || gen !== fetchGenRef.current) return;
        setItems(data.items || []);
        setTotal(data.total || (data.items || []).length);
        setSearchWarnings(data.warnings || []);
        // Backend notes use "axis: message"; the axis prefix is for code only.
        setNbNotes((data.notes || []).map(n => n.replace(/^[a-z_]+:/, "")));
        setSortApplied("relevance");
      })
      .catch(e => {
        if (cancelled || gen !== fetchGenRef.current) return;
        if (e.code === "not_ready") return;
        setSelection(new Set());
        setSearchError({ message: e.message, offset: 0, retry: () => setSearchRetry(n => n + 1) });
      })
      .finally(() => endFetch(gen));
    return () => { cancelled = true; };
  }, [compActive, compReady, compSig, queryUsed, filters, alpha, threshold, matchMode, media, personIds, personCount, nudity, dateMode, dateFrom, dateTo, dirIds, albumIds, poseLikeFilter, scopes, ocrReady, searchRetry, frameSearch]); // eslint-disable-line
  // Place a reference into a slot and enable apply (detail view and selection-bar "Find similar").
  const addSimilarRef = (ref, axis = "overall") => {
    if (!window.compositionAddReference) return;
    setWhyItem(null); setNbNotes([]); clearImageQuery(); setSimilarTo(null); setFrameSource(null);
    setSelected(null);
    const p = ref.kind === "frame"
      ? window.compositionAddFrame(axis, ref.video_id, ref.ts)
      : window.compositionAddReference(axis, ref);
    setCompActive(true);
    openSimilarityFilters();
    Promise.resolve(p).then(rt => {
      if (rt && rt.status !== "ready") toast(rt.message || "這一槽要處理一下，請點「圖片相似」調整。");
    });
  };

  // After starting composition search, show library results directly; adjust slots via the top Similarity button.
  // When invoked outside the library, App navigates here.
  const onCompositionRunRef = useRef(null);
  onCompositionRunRef.current = () => {
    setWhyItem(null); setNbNotes([]); clearImageQuery(); setSimilarTo(null); setFrameSource(null);
    setSelected(null);
    setRail(null);
  };
  useEffect(() => {
    const onRun = () => onCompositionRunRef.current && onCompositionRunRef.current();
    window.addEventListener("lis:composition-run", onRun);
    return () => window.removeEventListener("lis:composition-run", onRun);
  }, []);

  // ---------- Search submission (top V2SearchBar) ----------
  const submitQuery = () => {
    submit({ preventDefault() {} });
  };
  const clearQueryText = () => {
    setQ(""); setQueryUsed("");
    persistSearch({ q: "", queryUsed: "" });
    if (!imageQuery) runSearch(0, { queryText: "" });
  };

  // ---------- Selection actions ----------
  const favoriteSelected = async () => {
    try {
      let col = batchCollections.find(c => c.name === "收藏");
      if (!col) {
        const all = await api("/api/collections").catch(() => []);
        col = (all || []).find(c => c.name === "收藏");
      }
      if (!col) col = await post("/api/collections", { name: "收藏" });
      await addSelectedToCollection(col.id);
    } catch (e) { toast(e.message); }
  };
  // Pick one item -> put it in the "overall" slot and apply. Drag to target other axes.
  const similarFromSelection = () => {
    if (selectedMedia.length !== 1) {
      toast("找相似一次放一張進「整體」· 其他維度請把卡片拖到「圖片相似」的格子");
      return;
    }
    const it = selectedMedia[0];
    setSelection(new Set());
    addSimilarRef(it.type === "video"
      ? { kind: "frame", video_id: it.video_id, ts: it.rep_ts || 0 }
      : { kind: "image", image_id: it.id });
  };
  const downloadSelected = async () => {
    if (!selectedMedia.length) return;
    if (selectedMedia.length === 1) {
      const it = selectedMedia[0];
      const a = document.createElement("a");
      a.href = it.type === "video" ? `/api/video-file/${it.video_id}?download=1` : `/api/file/${it.id}?download=1`;
      a.download = it.name || "";
      document.body.appendChild(a); a.click(); a.remove();
      toast(tr("開始下載 {n} 個檔案", { n: 1 }));
      return;
    }
    const imageIds = selectedImages.map(it => it.id);
    const videoIds = selectedVideos.map(it => it.video_id);
    try {
      const res = await fetch("/api/media/download-zip", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_ids: imageIds, video_ids: videoIds }),
      });
      if (res.status === 401) {
        if (typeof window !== "undefined" && typeof window.dispatchEvent === "function" && typeof Event === "function") {
          window.dispatchEvent(new Event("unauthorized"));
        }
        throw new Error(tr("尚未登入。"));
      }
      if (!res.ok) {
        let msg = res.statusText || tr("下載失敗");
        try {
          const data = await res.json();
          const d = data && data.detail;
          msg = (typeof d === "string" && d) || (d && d.message) || msg;
        } catch (e) {}
        throw new Error(msg);
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      const cd = res.headers && typeof res.headers.get === "function" ? res.headers.get("Content-Disposition") : null;
      const star = cd && /filename\*=UTF-8''([^;\r\n]+)/i.exec(cd);
      const plain = cd && /filename="([^"]+)"/i.exec(cd);
      let dlName = "ownlens-media.zip";
      if (star) { try { dlName = decodeURIComponent(star[1]); } catch (e) {} }
      else if (plain) dlName = plain[1];
      a.download = dlName;
      document.body.appendChild(a); a.click(); a.remove();
      URL.revokeObjectURL(url);
      toast(tr("開始下載 {n} 個檔案", { n: selectedMedia.length }));
    } catch (e) {
      toast((e && e.message) || tr("下載失敗"));
    }
  };
  const trashSelected = async () => {
    const imageIds = selectedImages.map(it => it.id);
    const videoIds = selectedVideos.map(it => it.video_id);
    const total = imageIds.length + videoIds.length;
    if (!total) return;
    if (!await window.v2Confirm({
      title: "移到回收桶",
      message: `確定要將選取的 ${total} 個項目移到回收桶？（30 天內可以還原）`,
      confirmLabel: "移到回收桶",
      danger: true,
    })) return;
    try {
      const r = await post("/api/trash", { image_ids: imageIds, video_ids: videoIds, include_undo: true });
      const gone = trashedMediaKeys(r);
      removeTrashed(gone);
      toast(trashSummary(gone.size, r.failed), r.undo_items);
    } catch (e) { toast(e.message); }
  };
  const selectAllLoaded = () => setSelection(new Set(items.map(itemKey)));
  const selActions = [
    { label: "加到相簿", icon: "album", onClick: () => setSelMenu(m => m === "album" ? null : "album") },
    { label: "加標籤", icon: "tag", disabled: !selectedImages.length,
      title: selectedImages.length ? `加標籤（只套用 ${selectedImages.length} 張照片）` : "標籤只能加在照片上",
      onClick: () => setSelMenu(m => m === "tag" ? null : "tag") },
    { label: "標為最愛", icon: "fav", onClick: favoriteSelected },
    { label: "找相似", icon: "similar", onClick: similarFromSelection },
    { label: "下載", icon: "download", onClick: downloadSelected },
    { label: "移到回收桶", icon: "trash", onClick: trashSelected },
  ];
  const [tagValue, setTagValue] = useState(1);

  // ---------- Filter chips (removable regardless of source; click body to edit) ----------
  const tagName = (id) => { const t = tags.find(x => String(x.id) === String(id)); return t ? t.name : `#${id}`; };
  const personName = (id) => { const p = persons.find(x => x.id === id); return p ? (p.name || `人物 #${id}`) : `人物 #${id}`; };
  const nudityName = (v) => (NUDITY_CLASSES.find(([k]) => k === v) || [v, v])[1];
  const chips = [];
  if (queryUsed) chips.push({ k: "q", category: tr("關鍵字"), label: queryUsed, clear: clearQueryText });
  if (imageQuery) chips.push({ k: "img", category: tr("以圖搜圖"), label: imageQuery.name, clear: clearImageQuery });
  Object.keys(filters).forEach(id => chips.push({
    k: `t${id}`, category: tr("標籤"), label: tagName(id), facet: "tags",
    clear: () => setFilters(f => { const c = { ...f }; delete c[id]; return c; }),
  }));
  personIds.forEach(id => chips.push({ k: `p${id}`, category: tr("人物"), label: personName(id), facet: "people",
    clear: () => setPersonIds(ids => ids.filter(x => x !== id)) }));
  if (personCount) chips.push({ k: "pc", category: tr("人數"), label: personCount === "3+" ? "3 人以上" : `${personCount} 人`, facet: "people",
    clear: () => setPersonCount(null) });
  if (nudity.classes.length) chips.push({ k: "nl", category: tr("裸露"), label: nudity.classes.map(nudityName).join("、"), facet: "nud",
    clear: () => setNudity(normalizeNudity(null)) });
  if (dateMode === "year") chips.push({ k: "dt", category: tr("日期"), label: tr("今年"), facet: "date",
    clear: () => setDateMode("any") });
  if (dateMode === "range" && (dateFrom || dateTo)) chips.push({ k: "dt", category: tr("日期"),
    label: `${dateFrom || "…"} – ${dateTo || "…"}`, facet: "date",
    clear: () => { setDateMode("any"); setDateFrom(""); setDateTo(""); } });
  dirIds.forEach(id => { const d = dirList.find(x => x.id === id); chips.push({ k: `d${id}`, category: tr("資料夾"),
    label: d ? d.path.replace(/\\/g, "/").split("/").filter(Boolean).slice(-1)[0] : `#${id}`,
    title: d ? d.path : null, facet: "location", clear: () => setDirIds(ids => ids.filter(x => x !== id)) }); });
  albumIds.forEach(id => { const a = albumList.find(x => x.id === id); chips.push({ k: `a${id}`, category: tr("相簿"),
    label: a ? a.name : `#${id}`, facet: "location", clear: () => setAlbumIds(ids => ids.filter(x => x !== id)) }); });
  if (poseLikeFilter) chips.push({ k: "pose", category: tr("姿態"), label: `#${poseLikeFilter.image_id}`, clear: removePoseLikeFilter });
  if (media !== "all") chips.push({ k: "m", category: tr("媒體"),
    label: media === "moments" ? tr("時刻收藏") : media === "video" ? tr("影片") : tr("照片"),
    tone: media === "moments" ? "accent" : undefined, clear: () => setMedia("all") });
  // Visual similarity: active only while applied; x disables apply while keeping slot references.
  if (compActive) chips.push({ k: "sim", category: tr("圖片相似"), label: tr("{n} 個參考", { n: compCount }), tone: "accent", facet: "similar",
    title: tr("點一下開啟圖片相似條件；× 只關掉套用，參考會留著"), clear: () => setCompActive(false) });
  const resetConditions = () => {
    setQ(""); setQueryUsed("");
    setSimilarTo(null); setSimilarSpace("image"); setFrameSource(null); setPoseComparison(null);
    setCompActive(false); setWhyItem(null); setNbNotes([]); clearImageQuery();
    setFilters({}); setPersonIds([]); setPersonCount(null); setNudity(normalizeNudity(null));
    setDateMode("any"); setDateFrom(""); setDateTo(""); setDirIds([]); setAlbumIds([]); setPoseLikeFilter(null); setMedia("all");
    persistSearch({ q: "", queryUsed: "",
      similarTo: null, similarSpace: "image", frameSource: null, filters: {}, personIds: [], personCount: null,
      nudity: normalizeNudity(null), dateMode: "any", dateFrom: "", dateTo: "", dirIds: [], albumIds: [],
      poseLikeFilter: null, media: "all" });
  };
  // Detail view "Find similar > Within current library filters": preview filters (matching composition
  // search), display summary, and a callback to clear filters before applying when toggled off.
  const viewerScope = (() => {
    const parts = chips.filter(c => c.k !== "sim" && c.k !== "img").map(c => c.category ? `${c.category}:${c.label}` : c.label);
    if (!parts.length) return null;
    return {
      label: parts.join(" · "), media: mediaApi,
      queries: libraryQueries(),
      clear: resetConditions,
    };
  })();
  const dateActive = dateMode === "year" || (dateMode === "range" && Boolean(dateFrom || dateTo));
  const locationCount = dirIds.length + albumIds.length;
  const peopleCount = personIds.length + (personCount ? 1 : 0);
  const totalFilterCount = activeTagCount + peopleCount + (nudityActive(nudity) ? 1 : 0)
    + (dateActive ? 1 : 0) + locationCount + (poseLikeFilter ? 1 : 0)
    + (media !== "all" ? 1 : 0) + (compActive ? 1 : 0);

  // ---------- Timeline ----------
  // Group headings follow the actual sort order of the displayed data (sortApplied), avoiding
  // regrouping stale added-time results by taken-at date into out-of-order buckets while loading.
  const effectiveSort = sortApplied || sort;
  const groupMode = inSimilarMode || effectiveSort === "relevance" ? "relevance" : effectiveSort === "added" ? "added" : "date";
  const rankedResults = groupMode === "relevance";
  const replaceFailure = Boolean(searchError && (searchError.replace ?? (searchError.offset === 0 && !searchError.prepend)));
  const groups = window.v2GroupItems ? window.v2GroupItems(items, groupMode, total) : [];
  const isSelected = (it) => selection.has(itemKey(it));
  const toggleGroup = (g, on) => {
    const next = new Set(selection);
    g.entries.forEach(e => { const k = itemKey(e.it); if (on) next.add(k); else next.delete(k); });
    setSelection(next);
  };
  const tileActs = (it, key) => html`
    <span class="tile-acts">
      ${it.explain && inSimilarMode ? html`
        <button type="button" class=${"tile-act" + (whyItem && whyItem.key === key ? " on" : "")}
                title="為什麼這張排在這裡" aria-label="為什麼這張排在這裡"
                onClick=${(e) => { e.stopPropagation(); setWhyItem(whyItem && whyItem.key === key ? null : { key, item: it }); }}>?</button>` : null}
    </span>`;
  const renderTile = (it, idx, w, h, last) => {
    const key = itemKey(it);
    const sel = selection.has(key);
    const style = last ? { width: `${w}px`, height: `${h}px`, flex: "none" }
      : { flex: `${w} ${w} 0px`, minWidth: 0, height: `${h}px` };
    return html`
      <div key=${key} class=${"v2-tile" + (sel ? " sel" : "")} style=${style}
           draggable=${window.lisDragStart ? "true" : "false"}
           onDragStart=${(e) => window.lisDragStart && window.lisDragStart(e, it)}
           onDragEnd=${() => window.lisDragEnd && window.lisDragEnd()}
           ...${bindLongPress(it, idx)} onClick=${(event) => handleMediaClick(event, it, idx)}>
        <button type="button" class="v2-tile-open" aria-label=${`${it.type === "video" ? "播放" : "開啟"} ${it.name}`}>
          ${it.type === "video"
            ? html`<${VideoPeek} video=${it} ts=${it.rep_ts} alt=${it.name} />`
            : html`<img src=${imageThumbUrl(it.id, it)} loading="lazy" alt=${it.name} />`}
        </button>
        <button type="button" class="v2-tile-check" data-on=${sel ? "1" : "0"} role="checkbox" aria-checked=${sel}
                aria-label=${`${sel ? "取消選取" : "選取"} ${it.name}`}
                onClick=${(e) => { e.stopPropagation(); toggleSelection(it, idx); }}>${sel ? "✓" : ""}</button>
        ${it.lane && it.lane !== "q" ? html`<span class="v2-tile-score">${it.lane === "name" ? "檔名" : "圖中文字"}</span>` : null}
        ${it.type === "video" ? html`
          <span class="v2-tile-dur">
            <svg width="9" height="9" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M8 5l11 7-11 7z" /></svg>
            ${fmtTime(it.duration)}${it.segments && it.segments.length ? ` · ${it.segments.length} 段` : ""}
          </span>` : null}
        ${it.rating ? html`<span class="labeled-dot" aria-label="已標記"></span>` : null}
        ${tileActs(it, key)}
      </div>`;
  };
  // ---------- Immich-style filter sections (shared by quick popover and full filter dialog) ----------
  const nudPresets = [["全部", []], ["只看安全", ["none"]], ["只看敏感", ["exposed", "full"]]];
  const sameList = (a, b) => a.length === b.length && a.every(v => b.includes(v));
  const fmtIsoDay = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
  const daysAgoIso = (days) => { const d = new Date(); d.setDate(d.getDate() - days); return fmtIsoDay(d); };
  const todayIso = fmtIsoDay(new Date());
  const activeDatePreset = (() => {
    if (dateMode === "any") return "any";
    if (dateMode === "year") return "year";
    if (dateMode === "range" && dateTo === todayIso) {
      if (dateFrom === daysAgoIso(30)) return "last30";
      if (dateFrom === daysAgoIso(365)) return "last365";
    }
    return "range";
  })();
  const applyDatePreset = (preset) => {
    if (preset === "any") { setDateMode("any"); setDateFrom(""); setDateTo(""); }
    else if (preset === "year") { setDateMode("year"); setDateFrom(""); setDateTo(""); }
    else if (preset === "last30") { setDateMode("range"); setDateFrom(daysAgoIso(30)); setDateTo(todayIso); }
    else if (preset === "last365") { setDateMode("range"); setDateFrom(daysAgoIso(365)); setDateTo(todayIso); }
    else { setDateMode("range"); }
  };

  const filteredTags = (() => {
    const term = tagFilterQ.trim().toLowerCase();
    if (!term) return tags;
    return tags.filter(t => (t.name || "").toLowerCase().includes(term)
      || (t.group_name || "").toLowerCase().includes(term));
  })();
  const filteredPersons = (() => {
    const term = personFilterQ.trim().toLowerCase();
    if (!term) return visiblePersons;
    return persons.filter(p => (p.name || `人物 #${p.id}`).toLowerCase().includes(term));
  })();

  const renderTagsSection = () => html`
    <div class="v2-fgroup">
      ${tags.length > 6 ? html`
        <div class="v2-fsearch-row">
          <input type="search" class="v2-fsearch" value=${tagFilterQ}
                 aria-label=${tr("過濾標籤")} placeholder=${tr("搜尋標籤…")}
                 onInput=${(e) => setTagFilterQ(e.target.value)} />
        </div>` : null}
      <div class="v2-fgroup-hint">
        <span class="grow">${tr("點選多個標籤時需同時符合")}</span>
        ${activeTagCount ? html`<button type="button" class="btn-ghost small" onClick=${() => setFilters({})}>${tr("清除")} ${activeTagCount}</button>` : null}
      </div>
      ${tags.length
        ? (filteredTags.length
          ? html`<div class="v2-fscroll"><${TagFilterTree} tags=${filteredTags} filters=${filters} onToggle=${toggleTag} /></div>`
          : html`<div class="v2-fnote dim">${tr("沒有符合「{q}」的標籤。", { q: tagFilterQ.trim() })}</div>`)
        : html`<div class="mutetext">${tr("尚無標籤，可到 整理 › 標籤 建立。")}</div>`}
    </div>`;

  const renderPeopleSection = () => html`
    <div class="v2-fgroup">
      ${persons.length ? html`
        <${React.Fragment}>
          ${persons.length > 10 ? html`
            <div class="v2-fsearch-row">
              <input type="search" class="v2-fsearch" value=${personFilterQ}
                     aria-label=${tr("搜尋人物")} placeholder=${tr("搜尋人物名稱…")}
                     onInput=${(e) => setPersonFilterQ(e.target.value)} />
            </div>` : null}
          ${filteredPersons.length ? html`
            <div class="v2-face-grid" role="group" aria-label=${tr("選擇人物")}>
              ${filteredPersons.map(p => {
                const on = personIds.includes(p.id);
                const pname = p.name || tr("人物 #{id}", { id: p.id });
                return html`
                  <button key=${p.id} type="button"
                          class=${"v2-face-card" + (on ? " on" : "")}
                          aria-pressed=${on} title=${pname}
                          onClick=${() => setPersonIds(ids => ids.includes(p.id) ? ids.filter(id => id !== p.id) : ids.concat(p.id))}>
                    <span class="v2-face-avatar">
                      <img src=${personThumbUrl(p)} alt="" loading="lazy" />
                      ${on ? html`<span class="v2-face-check" aria-hidden="true">✓</span>` : null}
                    </span>
                    <span class="v2-face-name">${pname}</span>
                  </button>`;
              })}
            </div>`
          : html`<div class="v2-fnote dim">${tr("沒有符合「{q}」的人物。", { q: personFilterQ.trim() })}</div>`}
          <div class="v2-fgroup-row">
            ${rarePersonCount && !personFilterQ.trim() ? html`
              <button type="button" class="btn-ghost small"
                      onClick=${() => setShowRarePersons(v => !v)}>
                ${showRarePersons ? tr("收合零星人物") : tr("展開零星人物（{n}）", { n: rarePersonCount })}
              </button>` : html`<span></span>`}
            ${personIds.length ? html`<button type="button" class="btn-ghost small" onClick=${() => setPersonIds([])}>${tr("清除人物")}</button>` : null}
          </div>
        <//>`
        : html`<span class="v2-fnote dim">${tr("還沒有人物分群（設定 › 背景處理 可以建立人臉索引）。")}</span>`}
      <div class="v2-fsub line">
        <span class="v2-kicker">${tr("畫面人數")}</span>
        <div class="v2-pill-row" role="group" aria-label=${tr("畫面人數")}>
          ${[[null, tr("不限")], ["1", tr("1 人")], ["2", tr("2 人")], ["3+", tr("3 人以上")]].map(([value, label]) => html`
            <button key=${value || "any"} type="button"
                    class=${"v2-choice-pill" + (personCount === value ? " on" : "")}
                    aria-pressed=${personCount === value}
                    onClick=${() => setPersonCount(current => (value && current === value) ? null : value)}>${label}</button>`)}
        </div>
      </div>
    </div>`;

  const renderDateSection = () => html`
    <div class="v2-fgroup">
      <div class="v2-pill-row" role="group" aria-label=${tr("快速時間範圍")}>
        ${[["any", tr("不限")], ["last30", tr("近 30 天")], ["year", tr("今年")], ["last365", tr("近 1 年")], ["range", tr("自訂")]].map(([k, label]) => html`
          <button key=${k} type="button"
                  class=${"v2-choice-pill" + (activeDatePreset === k ? " on" : "")}
                  aria-pressed=${activeDatePreset === k}
                  onClick=${() => applyDatePreset(k)}>${label}</button>`)}
      </div>
      <div class="v2-date-grid">
        <label class="v2-field">
          <span>${tr("開始日期")}</span>
          <input type="date" aria-label=${tr("開始日期")} value=${dateFrom}
                 onChange=${(e) => { setDateMode("range"); setDateFrom(e.target.value); }} />
        </label>
        <label class="v2-field">
          <span>${tr("結束日期")}</span>
          <input type="date" aria-label=${tr("結束日期")} value=${dateTo}
                 onChange=${(e) => { setDateMode("range"); setDateTo(e.target.value); }} />
        </label>
      </div>
      <span class="v2-fnote dim">${tr("照片依 EXIF 拍攝時間；影片沒有拍攝時間，這個條件不會篩掉影片。")}</span>
    </div>`;

  const renderLocationSection = (twoCol = false) => html`
    <div class=${"v2-loc-wrap" + (twoCol && albumList.length && dirList.length > 1 ? " two-col" : "")}>
      ${albumList.length ? html`
        <div class="v2-fgroup">
          <div class="v2-fgroup-hint">
            <span class="v2-kicker grow">${tr("相簿")}</span>
            ${albumIds.length ? html`<button type="button" class="btn-ghost small" onClick=${() => setAlbumIds([])}>${tr("清除")} ${albumIds.length}</button>` : null}
          </div>
          <div class="v2-fscroll compact">
            ${albumList.map(a => html`
              <label key=${a.id} class="v2-folder-row" title=${a.smart ? `智慧相簿 · ${a.rule_text || ""}` : a.name}>
                <input type="checkbox" checked=${albumIds.includes(a.id)}
                       onChange=${() => setAlbumIds(ids => toggleIn(ids, a.id))} />
                <span class="grow">${a.name}${a.smart ? html` <small class="v2-tag-badge">${tr("智慧")}</small>` : null}</span>
                <span class="v2-folder-n">${fmtCount(a.count || 0)}</span>
              </label>`)}
          </div>
          <span class="v2-fnote dim">${tr("勾多本是「或」：在任一本裡就算。")}</span>
        </div>` : null}
      ${dirList.length > 1 ? html`
        <div class=${"v2-fgroup" + (!twoCol && albumList.length ? " line" : "")}>
          <div class="v2-fgroup-hint">
            <span class="v2-kicker grow">${tr("資料夾")}</span>
            ${dirIds.length ? html`<button type="button" class="btn-ghost small" onClick=${() => setDirIds([])}>${tr("清除")} ${dirIds.length}</button>` : null}
          </div>
          <div class="v2-fscroll compact">
            ${dirList.map(d => html`
              <label key=${d.id} class="v2-folder-row" title=${d.path}>
                <input type="checkbox" checked=${dirIds.includes(d.id)}
                       onChange=${() => setDirIds(ids => toggleIn(ids, d.id))} />
                <span class="grow mono-path">${d.path}</span>
                <span class="v2-folder-n">${fmtCount(d.image_count)}</span>
              </label>`)}
          </div>
        </div>` : null}
    </div>`;

  const renderNuditySection = () => html`
    <div class="v2-fgroup">
      <div class="v2-nud-presets">
        ${nudPresets.map(([label, list]) => html`
          <button key=${label} type="button" aria-pressed=${sameList(nudity.classes, list)}
                  class=${"v2-segbtn" + (sameList(nudity.classes, list) ? " on" : "")}
                  onClick=${() => setNudity({ classes: list.slice() })}>${label}</button>`)}
      </div>
      <div class="v2-nud-rows">
        ${NUDITY_CLASSES.map(([value, label]) => {
          const on = nudity.classes.includes(value);
          return html`
            <button key=${value} type="button" aria-pressed=${on}
                    class=${"v2-nud-row" + (on ? " on" : "")}
                    onClick=${() => setNudity(n => ({ classes: toggleIn(n.classes, value) }))}>
              <span class="v2-nud-box">${on ? "✓" : ""}</span>
              <span class="grow">${label}</span>
            </button>`;
        })}
      </div>
      <button type="button" class="disclose v2-nud-help-btn" aria-expanded=${nudHelpOpen}
              onClick=${() => setNudHelpOpen(v => !v)}>
        <${Icon} name="chevronRight" size=${11} />
        <span>${tr("判定規則說明")}</span>
      </button>
      ${nudHelpOpen ? html`
        <div class="v2-nud-help-body">
          <span class="v2-fnote">${tr("一個都不勾＝不限，勾多個是「或」。每張圖以最露的那個人為準；影片以最露的那一幀為準，只要出現過露點就不算無露點。")}</span>
          <span class="v2-fnote dim">${tr("有露點＝露出女性乳頭、生殖器或肛門；全裸＝胸部與下身都露、這幾處沒有任何遮蔽。沒有人的媒體算無露點；還沒判定的人在這組篩選開著時不會出現。")}</span>
        </div>` : null}
    </div>`;

  const renderAdvancedSection = () => html`
    <div class="v2-adv-grid">
      <div class="v2-fgroup">
        <span class="v2-kicker">${tr("排序權重")}</span>
        <div class="seg wide">
          <label class="seg-opt"><input type="radio" name="wm" checked=${weightMode === "tag"}
            onChange=${() => setWeightMode("tag")} />${tr("標籤優先")}</label>
          <label class="seg-opt"><input type="radio" name="wm" checked=${weightMode === "balanced"}
            onChange=${() => setWeightMode("balanced")} />${tr("均衡")}</label>
          <label class="seg-opt"><input type="radio" name="wm" checked=${weightMode === "text"}
            onChange=${() => setWeightMode("text")} />${tr("文字優先")}</label>
        </div>
        <span class="v2-fnote dim">${WEIGHT_HINT[weightMode]}${!hasBoostTags && queryUsed ? tr("（選了標籤之後才會混合）") : ""}</span>
      </div>
      <div class="v2-fgroup">
        <label class="v2-field">
          <span>${tr("標籤符合門檻")} ≥ ${threshold.toFixed(2)}</span>
          <input type="range" min="0.05" max="0.95" step="0.05" value=${threshold}
                 aria-label=${tr("標籤符合門檻")} onInput=${(e) => setThreshold(parseFloat(e.target.value))} />
        </label>
        <label class="v2-field">
          <span>${tr("篩選策略")}</span>
          <select value=${matchMode} onChange=${(e) => setMatchMode(e.target.value)} style=${{ width: "100%" }}>
            <option value="explore">${tr("探索模式（預設，保留可能相關）")}</option>
            <option value="strict">${tr("嚴格符合")}</option>
          </select>
        </label>
        <span class="v2-fnote dim">${matchMode === "strict" ? tr("只顯示完整符合篩選條件的結果。") : tr("低於門檻但可能相關的結果會排在最後。")}</span>
      </div>
    </div>`;

  const renderPresetsSection = () => html`
    <div class="v2-fgroup">
      ${presets.length ? html`
        <div class="v2-preset-list">
          ${presets.map(p => html`
            <div key=${p.name} class="v2-preset-row">
              <button type="button" class="v2-preset-btn"
                      onClick=${() => { applyPreset(p); setRail(null); setFilterModalOpen(false); }}>${p.name}</button>
              <button type="button" class="v2-icon-x" title=${tr("刪除")} aria-label=${`刪除常用條件 ${p.name}`}
                      onClick=${() => removePreset(p)}>✕</button>
            </div>`)}
        </div>`
      : html`<span class="v2-fnote dim">${tr("還沒有儲存的常用條件。套用好篩選後，可在此存成一鍵快捷或智慧相簿。")}</span>`}
      <div class="v2-fsub line">
        <span class="v2-fnote">${chips.length ? tr("目前 {c} 個條件 · {n} 個結果", { c: chips.length, n: total.toLocaleString() }) : tr("目前沒有套用條件")}</span>
        <div class="v2-preset-acts">
          <button type="button" class="btn-secondary small" onClick=${() => { setRail(null); saveSmartAlbum(); }}>${tr("存成智慧相簿")}</button>
          <button type="button" class="btn-secondary small" onClick=${() => { setRail(null); savePreset(); }}>${tr("存成常用條件")}</button>
        </div>
      </div>
    </div>`;

  const renderScopesInModal = () => {
    const scopeDef = window.V2_SCOPE_DEF || [];
    const activeScopes = window.v2ActiveScopes ? window.v2ActiveScopes(scopes || {}, ocrReady) : { name: true, semantic: true, ocr: false };
    const activeScopeCount = Object.values(activeScopes).filter(Boolean).length;
    const toggleScopeModal = (k) => {
      if (k === "ocr" && !ocrReady) return;
      const next = { ...(scopes || {}), [k]: !(scopes && scopes[k]) };
      const nextActive = window.v2ActiveScopes ? window.v2ActiveScopes(next, ocrReady) : next;
      if (!nextActive.name && !nextActive.semantic && !nextActive.ocr) return;
      onScopes && onScopes(next);
    };
    return html`
      <div class="v2-pill-row" role="group" aria-label=${tr("文字比對範圍")}>
        ${scopeDef.map(s => {
          const ready = s.k !== "ocr" || ocrReady;
          const on = !!activeScopes[s.k];
          const locked = !ready || (on && activeScopeCount === 1);
          return html`
            <button key=${s.k} type="button"
                    class=${"v2-choice-pill" + (on ? " on" : "") + (ready ? "" : " off")}
                    aria-pressed=${on} disabled=${!ready}
                    title=${!ready ? tr("需要先建立 OCR 索引") : locked ? tr("至少保留一個比對範圍") : s.label}
                    onClick=${() => toggleScopeModal(s.k)}>
              ${on ? "✓ " : ""}${s.label}${!ready ? html` <small>(${tr("未建立")})</small>` : null}
            </button>`;
        })}
      </div>`;
  };

  // ---------- Filter-bar facet definitions ----------
  const nudSummary = (() => {
    if (!nudity.classes.length) return null;
    if (sameList(nudity.classes, ["none"])) return tr("只看安全");
    if (sameList(nudity.classes, ["exposed", "full"])) return tr("只看敏感");
    return nudity.classes.length === 1 ? nudityName(nudity.classes[0]) : tr("裸露 · {n}", { n: nudity.classes.length });
  })();
  const dateSummary = dateMode === "year" ? tr("今年")
    : activeDatePreset === "last30" ? tr("近 30 天")
    : activeDatePreset === "last365" ? tr("近 1 年")
    : (dateMode === "range" && (dateFrom || dateTo)) ? `${dateFrom || "…"} – ${dateTo || "…"}`
    : null;
  const peopleSummary = (() => {
    if (!peopleCount) return null;
    if (personIds.length === 1 && !personCount) return personName(personIds[0]);
    if (!personIds.length && personCount) return personCount === "3+" ? tr("3 人以上") : tr("{n} 人", { n: personCount });
    return tr("人物 · {n}", { n: peopleCount });
  })();
  const locationSummary = (() => {
    if (!locationCount) return null;
    if (albumIds.length === 1 && !dirIds.length) {
      const a = albumList.find(x => x.id === albumIds[0]);
      return a ? a.name : tr("相簿");
    }
    if (dirIds.length === 1 && !albumIds.length) {
      const d = dirList.find(x => x.id === dirIds[0]);
      return d ? d.path.replace(/\\/g, "/").split("/").filter(Boolean).slice(-1)[0] : tr("資料夾");
    }
    return tr("來源 · {n}", { n: locationCount });
  })();

  const filterFacets = [
    { k: "tags", label: tr("標籤"), title: tr("標籤"), active: activeTagCount > 0, count: activeTagCount,
      summary: activeTagCount === 1 ? tagName(Object.keys(filters)[0]) : (activeTagCount > 1 ? tr("標籤 · {n}", { n: activeTagCount }) : null) },
    { k: "people", label: tr("人物"), title: tr("人物與人數"), active: peopleCount > 0, count: peopleCount, summary: peopleSummary },
    { k: "date", label: tr("日期"), title: tr("拍攝時間"), active: dateActive, count: dateActive ? 1 : 0, summary: dateSummary },
    ...(albumList.length > 0 || dirList.length > 1
      ? [{ k: "location", label: albumList.length && dirList.length > 1 ? tr("來源") : albumList.length ? tr("相簿") : tr("資料夾"),
           title: tr("相簿與資料夾"), active: locationCount > 0, count: locationCount, summary: locationSummary }]
      : []),
    { k: "nud", label: tr("裸露"), title: tr("裸露程度"), active: nudityActive(nudity), count: nudity.classes.length, summary: nudSummary },
    ...(window.SimilarityConditions
      ? [{ k: "similar", label: tr("相似"), title: tr("圖片相似"), active: compActive, count: compActive ? compCount : 0,
           summary: compActive ? tr("相似 · {n}", { n: compCount }) : null }]
      : []),
    { k: "presets", label: tr("常用"), title: tr("常用條件"), active: false, count: presets.length, summary: null },
  ];

  // Floating filter popover (anchored below trigger pill; visual similarity accepts dragged thumbnails)
  const filterPopover = rail ? html`
    <aside class=${"v2-fpop" + (rail === "similar" ? " wide-sim" : rail === "people" ? " wide-people" : "")}
           style=${narrowFilters ? undefined : { left: `${popoverLeft}px` }}
           aria-label=${window.V2_FILTER_TITLES[rail]}>
      <div class="v2-fpop-handle" aria-hidden="true"></div>
      <div class="v2-fpop-head">
        <span class="grow">${window.V2_FILTER_TITLES[rail]}</span>
        <button type="button" class="v2-icon-x" aria-label=${tr("關閉")} onClick=${closeRail}>×</button>
      </div>
      <div class="v2-fpop-body">
        ${rail === "tags" ? renderTagsSection() : null}
        ${rail === "people" ? renderPeopleSection() : null}
        ${rail === "date" ? renderDateSection() : null}
        ${rail === "location" ? renderLocationSection(false) : null}
        ${rail === "nud" ? renderNuditySection() : null}
        ${rail === "similar" && window.SimilarityConditions ? html`<${window.SimilarityConditions} toast=${toast} compact />` : null}
        ${rail === "presets" ? renderPresetsSection() : null}
      </div>
    </aside>` : null;

  const canSwitchMedia = !(similarTo != null && ["pose", "pose2d", "face", "caption", "visual"].includes(similarSpace));
  const filterModal = window.V2FilterModal ? html`
    <${window.V2FilterModal}
      open=${filterModalOpen}
      onClose=${() => setFilterModalOpen(false)}
      total=${total}
      activeCount=${totalFilterCount}
      onReset=${resetConditions}
      footerLeft=${html`
        <button type="button" class="btn-secondary small" onClick=${() => { setFilterModalOpen(false); saveSmartAlbum(); }}>${tr("存成智慧相簿")}</button>
        <button type="button" class="btn-ghost small" onClick=${() => { setFilterModalOpen(false); savePreset(); }}>${tr("存成常用條件")}</button>`}>
      <section class="v2-fm-card span-2">
        <div class="v2-fm-split">
          <div class="v2-fgroup">
            <h3 class="v2-fm-title">${tr("搜尋比對範圍")}</h3>
            ${renderScopesInModal()}
          </div>
          ${canSwitchMedia ? html`
            <div class="v2-fgroup">
              <h3 class="v2-fm-title">${tr("媒體類型")}</h3>
              <div class="v2-pill-row" role="group" aria-label=${tr("媒體類型")}>
                ${[["all", tr("全部")], ["photo", tr("照片")], ["video", tr("影片")], ["moments", tr("時刻收藏")]].map(([k, label]) => html`
                  <button key=${k} type="button"
                          class=${"v2-choice-pill" + (media === k ? " on" : "")}
                          aria-pressed=${media === k}
                          onClick=${() => setMedia(k)}>${label}</button>`)}
              </div>
            </div>` : null}
        </div>
      </section>
      <section class="v2-fm-card span-2">
        <div class="v2-fm-head">
          <h3 class="v2-fm-title">${tr("人物與畫面人數")}</h3>
          ${peopleCount > 0 ? html`<span class="v2-fm-badge">${peopleCount}</span>` : null}
        </div>
        ${renderPeopleSection()}
      </section>
      <section class="v2-fm-card">
        <div class="v2-fm-head">
          <h3 class="v2-fm-title">${tr("標籤")}</h3>
          ${activeTagCount > 0 ? html`<span class="v2-fm-badge">${activeTagCount}</span>` : null}
        </div>
        ${renderTagsSection()}
      </section>
      <div class="v2-fm-col">
        <section class="v2-fm-card">
          <div class="v2-fm-head">
            <h3 class="v2-fm-title">${tr("拍攝時間")}</h3>
            ${dateActive ? html`<button type="button" class="btn-ghost small" onClick=${() => applyDatePreset("any")}>${tr("重設")}</button>` : null}
          </div>
          ${renderDateSection()}
        </section>
        <section class="v2-fm-card">
          <div class="v2-fm-head">
            <h3 class="v2-fm-title">${tr("裸露程度")}</h3>
            ${nudityActive(nudity) ? html`<button type="button" class="btn-ghost small" onClick=${() => setNudity(normalizeNudity(null))}>${tr("重設")}</button>` : null}
          </div>
          ${renderNuditySection()}
        </section>
      </div>
      ${albumList.length || dirList.length > 1 ? html`
        <section class="v2-fm-card span-2">
          <div class="v2-fm-head">
            <h3 class="v2-fm-title">${tr("相簿與資料夾")}</h3>
            ${locationCount > 0 ? html`<span class="v2-fm-badge">${locationCount}</span>` : null}
          </div>
          ${renderLocationSection(true)}
        </section>` : null}
      ${presets.length ? html`
        <section class="v2-fm-card span-2">
          <div class="v2-fm-head">
            <h3 class="v2-fm-title">${tr("已儲存的常用條件")}</h3>
          </div>
          <div class="v2-pill-row">
            ${presets.map(p => html`
              <span key=${p.name} class="v2-preset-chip">
                <button type="button" class="v2-preset-chip-apply" onClick=${() => { applyPreset(p); setFilterModalOpen(false); }}>${p.name}</button>
                <button type="button" class="v2-preset-chip-del" aria-label=${`刪除常用條件 ${p.name}`} onClick=${() => removePreset(p)}>×</button>
              </span>`)}
          </div>
        </section>` : null}
      <section class="v2-fm-card span-2">
        <button type="button" class="disclose" aria-expanded=${advFilters} onClick=${() => setAdvFilters(v => !v)}>
          <${Icon} name="chevronRight" size=${12} />
          <span class="grow" style=${{ textAlign: "left" }}>${tr("進階搜尋設定")}</span>
          <small>${tr("比重 · 門檻 · 策略")}</small>
        </button>
        ${advFilters ? renderAdvancedSection() : null}
      </section>
    <//>` : null;

  const activeBarChips = inSimilarMode ? chips.filter(c => c.k !== "sim" && c.k !== "img") : chips;
  const mobileFilterLeading = narrowFilters ? html`
    <${React.Fragment}>
      ${canSwitchMedia ? html`
        <label class=${"v2-fpill v2-fpill-select" + (media !== "all" ? " has" : "")}>
          <span class="v2-fpill-label">${media === "photo" ? tr("照片") : media === "video" ? tr("影片") : media === "moments" ? tr("時刻收藏") : tr("全部")}</span>
          <svg class="v2-fpill-caret" width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 9l6 6 6-6" /></svg>
          <select class="v2-fpill-native" aria-label=${tr("媒體類型")} value=${media} onChange=${(e) => setMedia(e.target.value)}>
            <option value="all">${tr("全部")}</option>
            <option value="photo">${tr("照片")}</option>
            <option value="video">${tr("影片")}</option>
            <option value="moments">${tr("時刻收藏")}</option>
          </select>
        </label>` : null}
      ${!rankedResults ? html`
        <label class="v2-fpill v2-fpill-select">
          <span class="v2-fpill-label">${sort === "added" ? tr("加入時間") : tr("拍攝時間")}</span>
          <svg class="v2-fpill-caret" width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 9l6 6 6-6" /></svg>
          <select class="v2-fpill-native" aria-label=${tr("排序")} value=${sort} onChange=${(e) => setSort(e.target.value)}>
            <option value="taken">${tr("拍攝時間")}</option>
            <option value="added">${tr("加入時間")}</option>
          </select>
        </label>` : null}
    <//>` : null;
  const filterBarEl = window.V2FilterBar ? html`
    <${window.V2FilterBar}
      facets=${filterFacets}
      open=${rail}
      onOpen=${openFacet}
      totalFilters=${totalFilterCount}
      modalOpen=${filterModalOpen}
      leading=${mobileFilterLeading}
      onOpenModal=${() => { setRail(null); setFilterModalOpen(true); }}>
      ${refreshing ? html`<span class="v2-searching-pill" role="status" aria-live="polite"><span class="v2-spin" aria-hidden="true"></span>${searchingLabel}</span>`
        : loading ? html`<span class="loading-indicator" aria-live="polite"><i></i>載入更多…</span>` : null}
      ${!narrowFilters && canSwitchMedia ? html`
        <div class="seg v2-media-seg">
          ${[["all", tr("全部")], ["photo", tr("照片")], ["video", tr("影片")], ["moments", tr("時刻收藏")]].map(([k, label]) => html`
            <label key=${k} class="seg-opt" title=${k === "moments" ? tr("只搜你收藏的影片時刻") : undefined}><input type="radio" name="mt" checked=${media === k}
              onChange=${() => setMedia(k)} />${label}</label>`)}
        </div>` : null}
      ${!narrowFilters && !rankedResults ? html`<select aria-label=${tr("排序")} class="v2-sort"
              value=${sort}
              title=${sort === "added"
                  ? tr("依加入圖庫的時間排序")
                  : tr("沒有 EXIF 拍攝時間的檔案會退回檔案時間")}
              onChange=${(e) => setSort(e.target.value)}>
        <option value="taken">${tr("拍攝時間")}</option>
        <option value="added">${tr("加入時間")}</option>
      </select>` : null}
      ${!narrowFilters ? html`
        <div class="v2-dens-toggle" role="group" aria-label=${tr("縮圖密度")}>
          <button type="button" class=${"v2-dens-btn" + (density === "comfy" ? " on" : "")}
                  aria-pressed=${density === "comfy"} aria-label=${tr("寬鬆檢視")} title=${tr("寬鬆檢視")}
                  onClick=${() => changeDensity("comfy")}>
            <svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
              <rect x="1.5" y="1.5" width="5.5" height="5.5" rx="1.2" /><rect x="9" y="1.5" width="5.5" height="5.5" rx="1.2" />
              <rect x="1.5" y="9" width="5.5" height="5.5" rx="1.2" /><rect x="9" y="9" width="5.5" height="5.5" rx="1.2" />
            </svg>
          </button>
          <button type="button" class=${"v2-dens-btn" + (density === "dense" ? " on" : "")}
                  aria-pressed=${density === "dense"} aria-label=${tr("緊密檢視")} title=${tr("緊密檢視")}
                  onClick=${() => changeDensity("dense")}>
            <svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
              <rect x="1.5" y="1.5" width="3.4" height="3.4" rx=".8" /><rect x="6.3" y="1.5" width="3.4" height="3.4" rx=".8" /><rect x="11.1" y="1.5" width="3.4" height="3.4" rx=".8" />
              <rect x="1.5" y="6.3" width="3.4" height="3.4" rx=".8" /><rect x="6.3" y="6.3" width="3.4" height="3.4" rx=".8" /><rect x="11.1" y="6.3" width="3.4" height="3.4" rx=".8" />
              <rect x="1.5" y="11.1" width="3.4" height="3.4" rx=".8" /><rect x="6.3" y="11.1" width="3.4" height="3.4" rx=".8" /><rect x="11.1" y="11.1" width="3.4" height="3.4" rx=".8" />
            </svg>
          </button>
        </div>` : null}
    <//>` : null;
  const activeBarEl = activeBarChips.length ? html`
    <div class="v2-activebar" aria-label=${tr("已套用的條件")}>
      <div class="v2-chips">
        ${activeBarChips.map(c => html`
          <${window.V2Chip} key=${c.k} category=${c.category} label=${c.label} title=${c.title} tone=${c.tone}
            onClick=${c.facet ? () => openFacet(c.facet) : null}
            onClear=${c.clear} />`)}
      </div>
      <div class="v2-activebar-acts">
        <span class="v2-activebar-count">${tr("{n} 個結果", { n: total.toLocaleString() })}</span>
        <button type="button" class="btn-ghost small v2-activebar-save" onClick=${saveSmartAlbum}>${tr("存成智慧相簿")}</button>
        <button type="button" class="btn-ghost small v2-activebar-clear" aria-label=${tr("清除條件")} onClick=${resetConditions}>${narrowFilters ? tr("清除") : tr("清除條件")}</button>
      </div>
    </div>` : null;
  const similarBarEl = inSimilarMode ? html`
    <div class="result-head">
      <div class="result-head-row">
        ${compActive ? html`
          <button type="button" class="mode-badge clickable" onClick=${openSimilarityFilters}
                  title=${tr("點一下開啟圖片相似條件；× 只關掉套用，參考會留著")}>
            <span>${tr("圖片相似")} · ${tr("{n} 個參考", { n: compCount })}</span>
            <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                 stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 9l6 6 6-6" /></svg>
          </button>`
        : html`<span class="mode-badge">${modeBadge}</span>`}
        <span class="result-count">${tr("{n} 個結果", { n: total.toLocaleString() })}</span>
        ${sourceLine ? html`<span class=${"source-line" + (imageQuery ? " is-image-query" : "")}>${sourceLine}</span>` : null}
        <span class="grow"></span>
        <div class="result-head-acts">
          ${window.compositionSaveRecipe && (compActive || frameSource || similarTo != null && similarSpace === "image") ? html`
            <button type="button" class="btn-ghost" aria-label="保存這個找法" title="保存這個找法" onClick=${async () => {
              try {
                const reference = compActive ? null : frameSource
                  ? { kind: "frame", video_id: frameSource.videoId, ts: frameSource.ts }
                  : { kind: "image", image_id: similarTo };
                const library = libraryQueries();
                await window.compositionSaveRecipe(toast, reference, library.length ? library : null);
                openSimilarityFilters();
              } catch (e) { toast(e.message); }
            }}>${narrowFilters ? html`
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                   stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M19 21l-7-5-7 5V5a2 2 0 012-2h10a2 2 0 012 2z" /></svg>
              <span>保存</span>` : "保存這個找法"}</button>` : null}
          <button type="button" class=${"btn-ghost" + (narrowFilters ? " v2-sim-exit" : "")}
                  style=${narrowFilters ? undefined : { fontSize: 12 }}
                  aria-label=${tr("結束相似搜尋")} title=${tr("結束相似搜尋")} onClick=${clearSimilar}>
            ${narrowFilters ? html`
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                   stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 6L6 18M6 6l12 12" /></svg>`
            : tr("結束相似搜尋")}
          </button>
        </div>
      </div>
    </div>` : null;
  const similarNotesEl = inSimilarMode ? ((searchWarnings.length || nbNotes.length) ? html`
    <div class="v2-sim-notes">
      ${searchWarnings.map((w, i) => html`
        <div class="warn-row" key=${i}><${Icon} name="warn" size=${12} /><span>${w}</span></div>`)}
      ${nbNotes.map((t, i) => html`
        <div class="warn-row note-row" key=${"n" + i}><${Icon} name="info" size=${12} /><span>${t}</span></div>`)}
    </div>` : null) : searchWarnings.map((w, i) => html`
      <div class="notice warn" key=${i} style=${{ margin: "10px 14px 0" }}>⚠ ${w}</div>`);
  const poseToolsEl = (poseLikeFilter || (similarTo != null && (similarSpace === "pose" || similarSpace === "pose2d"))) ? html`
    <div class="v2-pose-tools">
      <label class="mutetext">寬鬆度
        <select value=${strictness} onChange=${(e) => setStrictness(e.target.value)}>
          <option value="嚴">嚴</option><option value="中">中</option><option value="寬">寬</option><option value="更寬">更寬</option>
        </select>
      </label>
      ${similarTo != null && (similarSpace === "pose" || similarSpace === "pose2d") && poseComparison ? html`
        <label class="mutetext">排序比較
          <select value=${poseComparisonMode} onChange=${(e) => choosePoseComparison(e.target.value)}>
            <option value="skeleton">純骨架</option>
            <option value="hybrid" disabled=${!poseDinoReady}>骨架＋DINO CLS</option>
          </select>
        </label>
        ${poseDinoReady
          ? html`<span class="badge">${poseComparisonMode === "hybrid" ? "75% 骨架＋25% DINO" : "純骨架基準"}</span>`
          : html`<span class="mutetext">${dinoComparisonMessage(poseDinoMeta)}</span>`}` : null}
    </div>` : null;

  const searchBar = window.V2SearchBar ? html`
    <${window.V2SearchBar} q=${q} onQ=${setQ} onSubmit=${submitQuery}
      scopes=${scopes || {}} onScopes=${onScopes}
      image=${imageQuery} onClearImage=${clearImageQuery} onImageFile=${acceptImageFile}
      filterCount=${totalFilterCount} filtersOpen=${filterModalOpen}
      onOpenFilters=${() => { setRail(null); setFilterModalOpen(v => !v); }}
      onGoJobs=${() => onGo && onGo("settings", "jobs")} />` : null;

  return html`
    <div role="main" class="v2-lib">
      ${topSlot && searchBar ? ReactDOM.createPortal(searchBar, topSlot) : null}
      <section ref=${libMainRef} class="v2-lib-main">
        ${editingAlbum ? html`
          <div class="v2-rule-edit" role="status">
            <span class="grow">
              正在編輯智慧相簿「<b>${editingAlbum.name}</b>」的規則：用上方的篩選條件調整，結果就是相簿會有的內容。
              ${editingAlbum.extra && (editingAlbum.extra.name || editingAlbum.extra.text || editingAlbum.extra.date) ? html`
                <span class="mutetext">（另外保留：${[
                  editingAlbum.extra.name && `檔名含「${editingAlbum.extra.name}」`,
                  editingAlbum.extra.text && `圖中文字「${editingAlbum.extra.text}」`,
                  editingAlbum.extra.date && `最近 ${editingAlbum.extra.date.days || 30} 天`,
                ].filter(Boolean).join("、")}）</span>` : null}
              ${queryUsed || imageQuery || similarTo != null ? html`
                <span class="mutetext">搜尋文字、以圖搜圖、找相似不會存進規則。</span>` : null}
            </span>
            <button type="button" class="btn-primary small" onClick=${saveAlbumRule}>儲存規則</button>
            <button type="button" class="btn-ghost small" onClick=${cancelAlbumRule}>取消</button>
          </div>` : null}
        ${!narrowFilters ? filterBarEl : null}
        ${filterPopover}
        ${narrowFilters && rail ? html`<div class="v2-fpop-scrim" aria-hidden="true" onClick=${closeRail}></div>` : null}
        ${filterModal}
        ${!narrowFilters ? html`
          <${React.Fragment}>
            ${activeBarEl}
            ${similarBarEl}
            ${similarNotesEl}
            ${poseToolsEl}
          <//>` : null}

        <div class="v2-lib-body">
          <div class="v2-lib-scroll" ref=${scrollRef}>
            ${narrowFilters ? html`
              <${React.Fragment}>
                <div class="v2-mobile-chrome">
                  ${filterBarEl}
                  ${activeBarEl}
                </div>
                ${similarBarEl}
                ${similarNotesEl}
                ${poseToolsEl}
              <//>` : null}
            ${searchError ? html`<div class="empty" role="alert"><div class="empty-inner">
              <h3>搜尋失敗</h3><p>${searchError.message || "請稍後重試。"}</p>
              <p>${!replaceFailure ? "已載入的結果仍保留，後續結果尚未取得。" : "目前條件尚未取得結果，上一次的結果已隱藏。"}</p>
              <button class="btn-primary" disabled=${loading || loadingPrev} onClick=${searchError.retry}>重試搜尋</button>
            </div></div>` : null}
            ${refreshing && items.length ? html`
              <div class="v2-searching-banner" role="status" aria-live="polite">
                <span class="v2-spin" aria-hidden="true"></span>
                <b>${searchingLabel}</b>
                <span>${modelsLoading.length
                  ? `第一次搜尋要先把 ${modelsLoading.join("、")} 讀進記憶體，通常十幾秒；下面淡掉的是上一次的結果。`
                  : "新條件的結果還沒回來，下面淡掉的是上一次的結果。"}</span>
              </div>` : null}
            <div class=${"v2-tl" + (refreshing && items.length ? " is-stale" : "")} ref=${gridContainerRef}
                 aria-busy=${refreshing ? "true" : "false"}>
              ${prevAvailable && !replaceFailure && items.length ? html`
                <div class="load-prev-sentinel" aria-live="polite">
                  <span class="mutetext">${loadingPrev
                    ? tr("正在載入較新項目…")
                    : tr("上方還有 {n} 個較新的項目 · 往上捲動即可載入", { n: loadedStart.toLocaleString() })}</span>
                  <div class="load-prev-actions">
                    <button type="button" class="btn-ghost small" disabled=${loadingPrev || loading}
                            onClick=${() => loadPrevPage({ nudgeUp: true })}>${tr("載入較新項目")}</button>
                    <button type="button" class="btn-ghost small" disabled=${loadingPrev || loading}
                            onClick=${() => runSearch(0, { replace: true })}>${tr("回到最新")}</button>
                  </div>
                </div>` : null}
              ${replaceFailure ? null : loading && !items.length ? html`
                ${refreshing ? html`<div class="v2-searching-banner" role="status" aria-live="polite">
                  <span class="v2-spin" aria-hidden="true"></span><b>${searchingLabel}</b>
                  ${modelsLoading.length ? html`<span>第一次搜尋要先把 ${modelsLoading.join("、")} 讀進記憶體，通常十幾秒。</span>` : null}
                </div>` : null}
                <div class="v2-tl-skeleton" aria-label="正在載入搜尋結果" aria-busy="true">
                  ${Array.from({ length: 12 }, (_, i) => html`<div class="skeleton-media" key=${i}></div>`)}
                </div>`
              : items.length ? html`
                <${window.V2Timeline} groups=${groups} density=${density} width=${containerWidth}
                  renderTile=${renderTile} isSelected=${isSelected} onToggleGroup=${toggleGroup}
                  hideSingleHeader=${inSimilarMode && selection.size === 0} />`
              : (stats && stats.images === 0 && stats.videos === 0 && !chips.length) ? html`
                <div class="empty">
                  <div class="empty-inner">
                    <span class="empty-icon"><${Icon} name="folder" size=${30} /></span>
                    <h3>還沒有索引任何檔案</h3>
                    <p>加一個資料夾，程式會在本機建立縮圖與向量。索引在背景進行，可以邊建邊用。</p>
                    <div class="row">
                      ${onOpenUpload ? html`<button class="btn-primary" onClick=${() => onOpenUpload(null)}>${tr("上傳媒體")}</button>` : null}
                      <button class=${onOpenUpload ? "btn-secondary" : "btn-primary"} onClick=${() => onGo && onGo("settings", "folders")}>${tr("加入資料夾")}</button>
                    </div>
                  </div>
                </div>`
              : loading ? null : html`
                <div class="empty">
                  <div class="empty-inner">
                    <span class="empty-icon"><${IconSearch} size=${30} /></span>
                    <h3>查無結果</h3>
                    <p>${queryUsed ? `「${queryUsed}」` : "目前的條件"}${chips.length ? ` 配上 ${chips.length} 個條件` : ""}後沒有東西留下。${queryUsed
                      ? "試著縮短關鍵字、調整搜尋比對範圍，或移除上方的篩選條件。"
                      : "試著移除上方的篩選條件，或切回全部媒體。"}</p>
                    <div class="row">
                      ${chips.length ? html`<button class="btn-primary" onClick=${resetConditions}>清除所有條件</button>` : null}
                    </div>
                  </div>
                </div>`}
              ${canLoadMore && !searchError && items.length && moreAvailable ? html`
                <div ref=${loadMoreRef} class="load-more-sentinel" aria-live="polite">
                  <button onClick=${loadNextPage} disabled=${loading}>載入更多結果</button>
                </div>` : null}
            </div>
          </div>
          ${groupMode !== "relevance" ? html`
            <${window.V2DateScrubber} groups=${groups} scrollEl=${scrollEl} loadedStart=${loadedStart}
              months=${timelineMonths} onJump=${m => runSearch(m.offset, { replace: true })} />` : null}
        </div>
      </section>
      ${whyItem ? html`
        <${WhyPanel} entry=${whyItem} axisState=${axisState}
          onIterate=${() => openDirections(whyItem.item.id, whyItem.item.name)}
          onClose=${() => setWhyItem(null)} />` : null}
      ${selected != null ? html`
        <${DetailModal} imageId=${selected} tags=${tags} toast=${toast} viewSource="search"
          items=${items} onStep=${(delta) => {
            if (!items || !items.length) return;
            const at = items.findIndex(x => x.type !== "video" && Number(x.id) === Number(selected));
            if (at < 0) return;
            const next = items[(at + delta + items.length) % items.length];
            if (!next) return;
            if (next.type === "video") { setSelected(null); setPlaying(next); }
            else { setPlaying(null); setSelected(next.id); }
          }}
          onClose=${() => setSelected(null)} axisState=${axisState} libraryScope=${viewerScope}
          onPlayVideo=${(it) => { setSelected(null); setPlaying({ ...it, startTs: it.rep_ts }); }}
          onTrashed=${(id) => removeTrashed(new Set([`image:${id}`]))} />` : null}
      ${playing != null ? html`
        <${VideoPlayerModal} video=${playing} tags=${tags} viewSource="search"
          items=${items} libraryScope=${viewerScope}
          onStep=${(delta) => {
            if (!items || !items.length) return;
            const vid = playing.video_id ?? playing.id;
            const at = items.findIndex(x => x.type === "video" && Number(x.video_id) === Number(vid));
            if (at < 0) return;
            const next = items[(at + delta + items.length) % items.length];
            if (!next) return;
            if (next.type === "video") { setSelected(null); setPlaying(next); }
            else { setPlaying(null); setSelected(next.id); }
          }}
          onOpenMedia=${(it) => {
            if (it.type === "video") { setSelected(null); setPlaying({ ...it, startTs: it.rep_ts ?? 0 }); }
            else { setPlaying(null); setSelected(it.id); }
          }}
          onTrashed=${(id) => removeTrashed(new Set([`video:${id}`]))}
          startTs=${playing.startTs != null ? playing.startTs
            : ((playing.segments && playing.segments.length) ? playing.segments[0].start : 0)}
          onClose=${() => setPlaying(null)} toast=${toast}
          onSimilarFrame=${(videoId, ts, live, srcVideo) => {
            // Write current search filters back to this history entry; App attaches the video return point.
            try {
              window.history.replaceState(
                { ...(window.history.state || {}), view: "library",
                  librarySearch: snapshotSearch({ selected: null }) },
                "", window.location.href);
            } catch (e) {}
            setPlaying(null);
            onFrameSearch(videoId, ts, live, srcVideo);
          }} />` : null}
      ${mapSource && mapSource.type === "image" && window.AxisMap ? html`
        <${window.AxisMap} key=${mapSource.id} initialCenter=${mapSource.id} modal=${true} toast=${toast}
          escBlocked=${selected != null || playing != null}
          onClose=${() => setMapSource(null)} onOpen=${(id) => setSelected(id)} />`
      : mapSource ? html`
        <${NeighborhoodMap} initialCenter=${mapSource} strictness=${strictness} media=${mediaApi}
          onClose=${() => setMapSource(null)} onOpenItem=${openMapItem}
          onViewAll=${viewAllFromMap} toast=${toast} />` : null}
      <${window.V2SelectionBar} count=${selection.size} onClear=${clearSelection} actions=${selActions}
        onSelectAll=${selectAllLoaded} escBlocked=${selected != null || playing != null || mapSource != null || selMenu != null || rail != null} />
      ${selection.size && selMenu === "album" ? html`
        <div class="v2-selmenu" role="menu" aria-label="加到相簿">
          <span class="v2-kicker">加到相簿 · ${selection.size} 個項目</span>
          <div class="v2-selmenu-list">
            ${batchCollections.length ? batchCollections.map(c => html`
              <button key=${c.id} type="button" role="menuitem" disabled=${c.all_selected}
                      onClick=${() => { addSelectedToCollection(c.id); setSelMenu(null); }}>
                <span class="grow">${c.name}</span>
                <small>${c.all_selected ? "已全部加入" : c.matched_count ? `已加入 ${c.matched_count}/${c.total_selected}` : ""}</small>
              </button>`) : html`<span class="v2-fnote dim" style=${{ padding: "6px 8px" }}>還沒有自訂相簿</span>`}
          </div>
          <button type="button" class="btn-secondary small" onClick=${() => { setSelMenu(null); chooseBatchCollection({ target: { value: "__new__" } }); }}>＋ 建立新相簿</button>
        </div>` : null}
      ${selection.size && selMenu === "tag" ? html`
        <div class="v2-selmenu tag" role="menu" aria-label="加標籤">
          <span class="v2-kicker">加標籤 · 只套用 ${selectedImages.length} 張照片</span>
          <div class="seg wide">
            ${[[1, "＋ 正例"], [-1, "－ 負例"], [0, "？ 不確定"]].map(([v, label]) => html`
              <label key=${v} class="seg-opt"><input type="radio" name="v2tagv" checked=${tagValue === v}
                onChange=${() => setTagValue(v)} />${label}</label>`)}
          </div>
          <div class="v2-selmenu-list">
            ${tags.length ? tags.map(t => html`
              <button key=${t.id} type="button" role="menuitem"
                      onClick=${() => { applyBatchLabel(tagValue, t.id); setSelMenu(null); }}>
                <span class="grow">${t.name}</span>${t.group_name ? html`<small>${t.group_name}</small>` : null}
              </button>`) : html`<span class="v2-fnote dim" style=${{ padding: "6px 8px" }}>還沒有標籤</span>`}
          </div>
        </div>` : null}
    </div>`;
}

// ---------- Labeling view ----------
function Labeler({ tags, toast, refreshTags, initialTagId, onGo }) {
  // initialTagId: preselects the tag when navigating via "Continue labeling" (#label/<id>).
  const [tagId, setTagId] = useState(initialTagId || null);
  const [queue, setQueue] = useState([]);
  const [queueMode, setQueueMode] = useState(null);   // recent | likely | uncertain
  const [queueTagId, setQueueTagId] = useState(null);
  const [queueLoading, setQueueLoading] = useState(false);
  const [queueError, setQueueError] = useState(null);
  const [pos, setPos] = useState(0);
  const [training, setTraining] = useState(false);
  const [labeling, setLabeling] = useState(false);
  // "This session" counts items labeled since entering the labeling view, distinct from the
  // tag's cumulative total so users can see recent progress.
  const [round, setRound] = useState({ pos: 0, neg: 0, unsure: 0 });
  const [verdicts, setVerdicts] = useState({});       // { [itemKey]: 1 | -1 | 0 }
  const [history, setHistory] = useState([]);         // undo stack
  const [flash, setFlash] = useState(null);           // { value, seq }
  const [inspectItem, setInspectItem] = useState(null);
  const stripRef = useRef(null);
  const flashTimer = useRef(null);
  const guideOpenRef = useRef(false);
  const tag = tags.find(t => t.id === tagId);
  const tagSession = useRef(null);
  if (!tagSession.current || tagSession.current.id !== tagId) {
    tagSession.current = { id: tagId, active: true };
  }
  const session = tagSession.current;
  const sessionCurrent = () => tagSession.current === session && session.active;
  const queueRequest = useRef(0);
  const labelRequest = useRef(null);
  const cursor = useRef(null);

  const itemKey = (it) => {
    if (!it) return "";
    if (!it.type || it.type === "image") return `img:${it.id}`;
    if (it.type === "frame") return `frm:${it.video_id}:${Math.round(it.ts * 1000)}`;
    return `stk:${it.video_id}:${(it.ts_list || []).map(t => Math.round(t * 1000)).join(",")}`;
  };
  const bucketOf = (v) => v === 1 ? "pos" : v === -1 ? "neg" : "unsure";

  const loadQueue = useCallback(async (id) => {
    if (!id || id !== session.id || !sessionCurrent()) return;
    const generation = ++queueRequest.current;
    const currentRequest = () => sessionCurrent() && generation === queueRequest.current;
    setQueue([]); setQueueMode(null); setQueueTagId(id); setPos(0);
    setVerdicts({}); setHistory([]); setInspectItem(null);
    labelRequest.current = null; setLabeling(false);
    setQueueLoading(true); setQueueError(null);
    // The backend reports which of the three queue strategies was used; the frontend cannot infer it
    // (the threshold uses photos plus weighted video frames), so hardcoding one message would be wrong.
    try {
      const q = await api(`/api/tags/${id}/queue?limit=50`);
      if (!currentRequest()) return;
      setQueue(q.items || []);
      setQueueMode(q.mode || null);
      setPos(0);
    } catch (e) { if (currentRequest()) setQueueError(e.message); }
    finally { if (currentRequest()) setQueueLoading(false); }
  }, [session]); // eslint-disable-line
  useEffect(() => { if (initialTagId) setTagId(initialTagId); }, [initialTagId]);
  useEffect(() => {
    if (tagId == null && tags.length) setTagId(tags[0].id);
  }, [tags, tagId]);
  useEffect(() => {
    session.active = true;
    setRound({ pos: 0, neg: 0, unsure: 0 }); setTraining(false); setLabeling(false);
    setVerdicts({}); setHistory([]); setFlash(null); setInspectItem(null);
    labelRequest.current = null;
    if (tagId != null) loadQueue(tagId);
    return () => {
      session.active = false; ++queueRequest.current; labelRequest.current = null;
      clearTimeout(flashTimer.current);
    };
  }, [tagId, loadQueue]); // eslint-disable-line

  const current = queueTagId === tagId ? queue[pos] : null;
  cursor.current = { current, pos };

  // Preload the next 3 full-res images to avoid white flashes during rapid 1/2/3 labeling.
  useEffect(() => {
    for (let i = 1; i <= 3; i++) {
      const next = queue[pos + i];
      if (!next) break;
      const img = new Image();
      img.src = (!next.type || next.type === "image") ? imageFileUrl(next.id, next) : next.thumb_url;
    }
  }, [queue, pos]);

  // Auto-scroll the filmstrip below to center the current item.
  useEffect(() => {
    const el = stripRef.current && stripRef.current.querySelector(".labeler-qitem.is-cur");
    if (el && typeof el.scrollIntoView === "function") {
      el.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "center" });
    }
  }, [pos, queue.length]);

  const sendLabel = async (item, value) => {
    if (!item.type || item.type === "image") {
      await post("/api/labels", { image_id: item.id, tag_id: tagId, value });
    } else if (item.type === "frame") {
      await post("/api/frame-labels", {
        video_id: item.video_id, ts: item.ts, tag_id: tagId, value, source: "batch" });
    } else {   // frame_stack: apply label to the entire stack in one action
      await post("/api/frame-labels/batch", {
        items: item.ts_list.map(ts => ({ video_id: item.video_id, ts })),
        tag_id: tagId, value, source: "group" });
    }
  };

  const clearItemLabel = async (item) => {
    if (!item.type || item.type === "image") {
      await del(`/api/labels/${item.id}/${tagId}`);
    } else if (item.type === "frame") {
      await del(`/api/frame-labels/${item.video_id}/${Math.round(item.ts * 1000)}/${tagId}`);
    } else {
      await Promise.all((item.ts_list || []).map(ts =>
        del(`/api/frame-labels/${item.video_id}/${Math.round(ts * 1000)}/${tagId}`)));
    }
  };

  const label = useCallback(async (value) => {
    if (!current || tagId == null || !sessionCurrent() || labelRequest.current) return;
    const generation = queueRequest.current;
    const request = {};
    const key = itemKey(current);
    const prevValue = verdicts[key] !== undefined ? verdicts[key] : null;
    labelRequest.current = request; setLabeling(true);
    const currentRequest = () => sessionCurrent() && generation === queueRequest.current;
    try {
      await sendLabel(current, value);
      refreshTags();
      if (!currentRequest()) return;
      setVerdicts(v => ({ ...v, [key]: value }));
      setHistory(h => [...h.slice(-29), { key, item: current, pos, prevValue, nextValue: value }]);
      setRound(r => {
        const next = { ...r };
        if (prevValue !== null) next[bucketOf(prevValue)] = Math.max(0, next[bucketOf(prevValue)] - 1);
        next[bucketOf(value)] = next[bucketOf(value)] + 1;
        return next;
      });
      clearTimeout(flashTimer.current);
      setFlash({ value, seq: Date.now() });
      flashTimer.current = setTimeout(() => setFlash(null), 520);
      if (cursor.current.current === current && cursor.current.pos === pos) setPos(p => p + 1);
    } catch (e) { if (currentRequest()) toast(e.message); }
    finally {
      if (sessionCurrent() && labelRequest.current === request) {
        labelRequest.current = null; setLabeling(false);
      }
    }
  }, [current, pos, session, tagId, verdicts, refreshTags, toast]); // eslint-disable-line

  const undoLast = useCallback(async () => {
    if (!history.length || tagId == null || !sessionCurrent() || labelRequest.current) return;
    const entry = history[history.length - 1];
    const generation = queueRequest.current;
    const request = {};
    labelRequest.current = request; setLabeling(true);
    const currentRequest = () => sessionCurrent() && generation === queueRequest.current;
    try {
      if (entry.prevValue === null) await clearItemLabel(entry.item);
      else await sendLabel(entry.item, entry.prevValue);
      refreshTags();
      if (!currentRequest()) return;
      setHistory(h => h.slice(0, -1));
      setVerdicts(v => {
        const next = { ...v };
        if (entry.prevValue === null) delete next[entry.key];
        else next[entry.key] = entry.prevValue;
        return next;
      });
      setRound(r => {
        const next = { ...r };
        next[bucketOf(entry.nextValue)] = Math.max(0, next[bucketOf(entry.nextValue)] - 1);
        if (entry.prevValue !== null) next[bucketOf(entry.prevValue)] = next[bucketOf(entry.prevValue)] + 1;
        return next;
      });
      setPos(Math.max(0, Math.min(entry.pos, queue.length - 1)));
      toast(tr("已復原上一筆標記"));
    } catch (e) { if (currentRequest()) toast(e.message); }
    finally {
      if (sessionCurrent() && labelRequest.current === request) {
        labelRequest.current = null; setLabeling(false);
      }
    }
  }, [history, tagId, queue.length, session, refreshTags, toast]); // eslint-disable-line

  // Expand a frame stack inline into individual frame cards for per-frame overrides.
  const expandStack = useCallback(() => {
    if (!current || current.type !== "frame_stack") return;
    setQueue(q => {
      const copy = [...q];
      copy.splice(pos, 1, ...current.ts_list.map(ts => ({
        type: "frame", video_id: current.video_id, ts, name: current.name,
        score: current.score,
        thumb_url: `/api/video-thumb/${current.video_id}/${Math.round(ts * 1000)}`,
      })));
      return copy;
    });
  }, [current, pos]);

  useEffect(() => {
    const onKey = (e) => {
      if (inspectItem || guideOpenRef.current) return;
      if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        undoLast();
        return;
      }
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === "1") label(1);
      else if (e.key === "2") label(-1);
      else if (e.key === "3") label(0);
      else if (e.key === "z" || e.key === "Z") undoLast();
      else if ((e.key === "v" || e.key === "V") && current && (!current.type || current.type === "image")) {
        setInspectItem(current);
      }
      else if (e.key === "ArrowRight") setPos(p => Math.min(p + 1, queue.length));
      else if (e.key === "ArrowLeft") setPos(p => Math.max(p - 1, 0));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [label, undoLast, queue.length, inspectItem, current]);

  const train = async () => {
    if (!sessionCurrent() || training) return;
    setTraining(true);
    try {
      const r = await post(`/api/tags/${tagId}/train`);
      refreshTags();
      if (!sessionCurrent()) return;
      // §4.3: don't quote train accuracy for small n (it's ~100% and misleading).
      const quality = r.reliable && r.cv_score != null
        ? `PR-AUC ${(r.cv_score * 100).toFixed(0)}%`
        : "初步模型(建議再多標一些)";
      toast(`已訓練:${r.n_pos}+ / ${r.n_neg}− · ${quality} · 已為 ${r.n_scored} 張圖打分`);
      loadQueue(tagId);  // queue becomes uncertainty-sorted (active learning)
    } catch (e) {
      if (sessionCurrent()) toast(e.message);
    } finally {
      if (sessionCurrent()) setTraining(false);
    }
  };

  const openTagInOrganize = (openMode) => {
    if (tagId != null) {
      try { localStorage.setItem("lis.organize.tagSel", String(tagId)); } catch (e) {}
    }
    if (openMode) window.__lisOrganizeTagMode = openMode;
    onGo && onGo("organize", "tags");
  };

  // Both thresholds mirror backend constants in app/classifiers.py
  // (enforced by tests/test_labeler_thresholds.py):
  //   MIN_PER_CLASS -- hard minimum per class (not combined total) to train;
  //   CV_MIN_LABELS -- sample count where cross-validation scores become reliable.
  // Video-frame labels count too (matching _maybe_retrain), so add *_frames.
  const Guides = typeof window !== "undefined" ? window.V2Guides : null;
  const guide = Guides
    ? Guides.usePageGuide("label")
    : { open: false, openGuide: () => {}, closeGuide: () => {} };
  guideOpenRef.current = guide.open;
  const counts = tag ? labelCounts(tag) : { pos: 0, neg: 0, unsure: 0 };
  const posCount = counts.pos;
  const negCount = counts.neg;
  const labelled = posCount + negCount;
  const trainReady = posCount >= MIN_PER_CLASS && negCount >= MIN_PER_CLASS;
  const trainLabel = training ? tr("訓練中…")
    : !trainReady
      ? tr("需正反各 {n} 張", { n: MIN_PER_CLASS })
    : tag && tag.classifier ? tr("重新訓練") : tr("訓練分類器");
  const tagDotClass = !tag ? ""
    : trainReady && tag.classifier ? "ready"
    : trainReady ? "accent"
    : (posCount || negCount) ? "warn"
    : "muted";
  const clf = tag && tag.classifier;
  const curKey = itemKey(current);
  const curVerdict = curKey && verdicts[curKey] !== undefined ? verdicts[curKey] : null;
  const curIsImage = !!(current && (!current.type || current.type === "image"));
  const judgedInBatch = Object.keys(verdicts).length;
  const tagPrompts = tag ? (tag.prompts && tag.prompts.length ? tag.prompts : tag.prompt ? [tag.prompt] : []) : [];

  // Group tag options so users can switch quickly across dozens of tags.
  const groupedTagOptions = useMemo(() => {
    const map = new Map();
    tags.forEach(t => {
      const g = t.group_name || "";
      if (!map.has(g)) map.set(g, []);
      map.get(g).push(t);
    });
    const keys = [...map.keys()].filter(Boolean).sort((a, b) => a.localeCompare(b, "zh-Hant"));
    if (map.has("")) keys.push("");
    return keys.map(g => ({
      name: g || tr("未分組"),
      items: map.get(g).slice().sort((a, b) => a.name.localeCompare(b.name, "zh-Hant")),
    }));
  }, [tags]);

  const verdictLabel = (v) => v === 1 ? tr("符合") : v === -1 ? tr("不符合") : tr("不確定");
  const verdictClass = (v) => v === 1 ? "pos" : v === -1 ? "neg" : "unc";
  const scorePct = current && current.score != null ? Math.round(current.score * 100) : null;

  return html`
    <div class="labeler-shell">
      <section class="labeler">
        <div class="labeler-head">
          <div class="labeler-tagpick">
            <div class="labeler-select-wrap">
              <${Icon} name="tags" size=${14} />
              ${tag ? html`<span class=${"labeler-tagdot " + tagDotClass} aria-hidden="true"></span>` : null}
              <select class="labeler-select" value=${tagId || ""} aria-label=${tr("切換標記標籤")}
                      disabled=${!tags.length}
                      onChange=${(e) => { setTagId(parseInt(e.target.value)); setRound({ pos: 0, neg: 0, unsure: 0 }); }}>
                ${groupedTagOptions.length > 1
                  ? groupedTagOptions.map(g => html`
                      <optgroup key=${g.name} label=${g.name}>
                        ${g.items.map(t => {
                          const c = labelCounts(t);
                          return html`<option value=${t.id} key=${t.id}>${t.name}（${c.pos}+ / ${c.neg}−）</option>`;
                        })}
                      </optgroup>`)
                  : tags.map(t => {
                      const c = labelCounts(t);
                      return html`<option value=${t.id} key=${t.id}>${t.name}（${c.pos}+ / ${c.neg}−）</option>`;
                    })}
              </select>
            </div>
            ${tag && onGo ? html`
              <button type="button" class="btn-secondary small labeler-gridbtn"
                      title=${tr("改用格狀候選批次標記")}
                      onClick=${() => openTagInOrganize("seed")}>
                <${Icon} name="grid" size=${13} />${tr("格狀批次")}
              </button>
              <button type="button" class="btn-ghost small" title=${tr("到整理頁管理此標籤")}
                      onClick=${() => openTagInOrganize()}>${tr("管理 ↗")}</button>` : null}
          </div>
          <span class="grow"></span>
          <div class="labeler-head-meta">
            ${queue.length ? html`
              <span class="labeler-pospill" title=${QUEUE_MODE[queueMode] ? QUEUE_MODE[queueMode].why : null}>
                <b>${Math.min(pos + 1, queue.length)}</b> / ${queue.length}
                ${QUEUE_MODE[queueMode] ? html`<span class="labeler-mode">· ${QUEUE_MODE[queueMode].label}</span>` : null}
              </span>` : null}
            ${tagId ? html`
              <button type="button" class="btn-ghost small" disabled=${queueLoading}
                      title=${tr("重新載入佇列")} onClick=${() => loadQueue(tagId)}>${tr("換一批")}</button>` : null}
            ${Guides ? html`<${Guides.GuideTriggerButton} onClick=${guide.openGuide} />` : null}
          </div>
        </div>

        ${!tags.length ? html`
          <div class="empty"><div class="empty-inner">
            <span class="empty-icon"><${Icon} name="tags" size=${30} /></span>
            <h3>${tr("先建立一個標籤")}</h3>
            <div class="flow-steps-mini" aria-hidden="true">
              <span class="flow-step active">1 ${tr("建標籤")}</span>
              <span class="flow-arrow">→</span>
              <span class="flow-step">2 ${tr("標照片")}</span>
              <span class="flow-arrow">→</span>
              <span class="flow-step">3 ${tr("AI 學習")}</span>
            </div>
            <div class="row">
              ${onGo ? html`
                <button type="button" class="btn-accent-solid" onClick=${() => onGo("organize", "tags")}>${tr("前往建立標籤")}</button>` : null}
              ${Guides ? html`
                <button type="button" class="btn-ghost" onClick=${guide.openGuide}>${tr("看教學示意")}</button>` : null}
            </div>
          </div></div>`
        : queueLoading || queueTagId !== tagId ? html`
          <div class="empty" role="status"><span class="loading-indicator"><i></i>${tr("正在載入標記佇列…")}</span></div>`
        : queueError ? html`
          <div class="empty" role="alert"><div class="empty-inner">
            <p>${queueError}</p>
            <button type="button" class="btn-primary" onClick=${() => loadQueue(tagId)}>${tr("重試")}</button>
          </div></div>`
        : !queue.length ? html`
          <div class="empty"><div class="empty-inner">
            <span class="empty-icon"><${Icon} name="label" size=${30} /></span>
            <h3>${tr("佇列是空的")}</h3>
            <p>${tr("先建立索引，或這個標籤的圖片都已經標記過了。")}</p>
            ${onGo ? html`
              <div class="row">
                <button type="button" class="btn-secondary" onClick=${() => openTagInOrganize()}>${tr("回到標籤設定")}</button>
              </div>` : null}
          </div></div>`
        : !current ? html`
          <div class="empty"><div class="empty-inner">
            <span class="empty-icon"><${Icon} name="review" size=${30} /></span>
            <h3>${tr("這一批標完了")}</h3>
            <p>${tr("這輪共標記了 {n} 張（符合 {pos} · 不符合 {neg} · 不確定 {unc}）。", {
              n: round.pos + round.neg + round.unsure, pos: round.pos, neg: round.neg, unc: round.unsure })}</p>
            <div class="row">
              <button type="button" class="btn-primary" onClick=${() => loadQueue(tagId)}>${tr("載入下一批")}</button>
              ${trainReady ? html`<button type="button" class="btn-accent-solid" disabled=${training} onClick=${train}>${trainLabel}</button>` : null}
              ${history.length ? html`<button type="button" class="btn-ghost" disabled=${labeling} onClick=${undoLast}>${tr("復原上一張")}</button>` : null}
            </div>
          </div></div>`
        : html`
          <div class="labeler-stage">
            <img class=${"bigimg" + (curIsImage ? " is-clickable" : "")}
                 src=${curIsImage ? imageFileUrl(current.id, current) : current.thumb_url}
                 alt=${current.name}
                 title=${curIsImage ? tr("點一下放大檢視原圖（V）") : current.name}
                 onClick=${() => { if (curIsImage) setInspectItem(current); }} />

            <button type="button" class="labeler-nav prev" disabled=${pos <= 0}
                    aria-label=${tr("上一張（←）")} title=${tr("上一張（←）")}
                    onClick=${() => setPos(p => Math.max(0, p - 1))}>‹</button>
            <button type="button" class="labeler-nav next" disabled=${pos >= queue.length}
                    aria-label=${tr("跳過到下一張（→）")} title=${tr("跳過到下一張（→）")}
                    onClick=${() => setPos(p => Math.min(queue.length, p + 1))}>›</button>

            <div class="labeler-stage-top">
              <div class="labeler-stage-slot">
                ${curVerdict !== null ? html`
                  <span class=${"labeler-verdict-pill " + verdictClass(curVerdict)}>
                    ${tr("本輪已標：{label}", { label: verdictLabel(curVerdict) })}
                  </span>` : null}
              </div>
              ${tag ? html`
                <span class="labeler-question-pill" title=${tagPrompts.join(" · ") || tag.name}>
                  <${Icon} name="tags" size=${12} />${tag.name}？
                </span>` : null}
              <div class="labeler-stage-tools">
                ${current.type === "frame_stack" ? html`
                  <span class="labeler-pill accent">×${current.count} 幀</span>` : null}
                ${curIsImage ? html`
                  <button type="button" class="labeler-pill btn" title=${tr("放大檢視原圖與詳情（V）")}
                          onClick=${() => setInspectItem(current)}>
                    <${Icon} name="zoomIn" size=${12} />${tr("原圖")}
                  </button>` : null}
              </div>
            </div>

            ${flash ? html`
              <div key=${flash.seq} class=${"labeler-flash " + verdictClass(flash.value)} aria-hidden="true">
                ${flash.value === 1 ? "✓ 符合" : flash.value === -1 ? "✕ 不符合" : "? 不確定"}
              </div>` : null}

            <div class="labeler-stage-foot">
              <span class="labeler-pill mono" title=${current.name}>
                ${current.name}${current.type === "frame" ? ` @ ${fmtTime(current.ts)}` : ""}
              </span>
              ${scorePct != null ? html`
                <span class="labeler-pill labeler-conf-pill" title=${tag && tag.classifier ? tr("分類器優先確認中") : null}>
                  <span>AI ${scorePct}%</span>
                  <span class="labeler-conf-track" aria-hidden="true">
                    <i style=${{ width: `${Math.max(4, Math.min(100, scorePct))}%` }}></i>
                  </span>
                </span>` : null}
            </div>
          </div>

          ${current.type === "frame_stack" ? html`
            <div class="labeler-stackbar">
              <span class="mutetext">${current.count} 幀 ${fmtTime(current.ts_list[0])}–${fmtTime(current.ts_list[current.ts_list.length - 1])}（套用整疊）</span>
              <button type="button" class="btn-secondary small" onClick=${expandStack}>${tr("展開逐幀（個別標記）")}</button>
            </div>` : null}

          <div class="labeler-actbar">
            <div class="btnrow">
              <button type="button" class=${"labeler-dec pos" + (curVerdict === 1 ? " is-chosen" : "")} disabled=${labeling}
                      onClick=${() => label(1)}>
                <span class="labeler-dec-ico" aria-hidden="true">✓</span>
                <span>${tr("符合")}</span>
                <span class="kbd">1</span>
              </button>
              <button type="button" class=${"labeler-dec neg" + (curVerdict === -1 ? " is-chosen" : "")} disabled=${labeling}
                      onClick=${() => label(-1)}>
                <span class="labeler-dec-ico" aria-hidden="true">✕</span>
                <span>${tr("不符合")}</span>
                <span class="kbd">2</span>
              </button>
              <button type="button" class=${"labeler-dec unc" + (curVerdict === 0 ? " is-chosen" : "")} disabled=${labeling}
                      onClick=${() => label(0)}>
                <span class="labeler-dec-ico" aria-hidden="true">?</span>
                <span>${tr("不確定")}</span>
                <span class="kbd">3</span>
              </button>
            </div>
            <div class="labeler-subacts">
              <button type="button" class="btn-ghost small" disabled=${labeling || !history.length}
                      title=${tr("復原上一筆標記（Z / Ctrl+Z）")} onClick=${undoLast}>
                ↩ ${tr("復原")} <span class="kbd">Z</span>
              </button>
              <button type="button" class="btn-ghost small" disabled=${pos >= queue.length}
                      title=${tr("先跳過這張（→）")} onClick=${() => setPos(p => Math.min(queue.length, p + 1))}>
                ${tr("略過")} <span class="kbd">→</span>
              </button>
            </div>
          </div>

          <div class="labeler-queue" ref=${stripRef} role="list" aria-label=${tr("標記佇列縮圖")}>
            ${queue.map((it, i) => {
              const k = itemKey(it);
              const v = verdicts[k];
              return html`
                <button key=${k || i} type="button" role="listitem"
                        class=${"labeler-qitem" + (i === pos ? " is-cur" : "") + (v !== undefined ? " is-done " + verdictClass(v) : "")}
                        title=${`${i + 1}. ${it.name}${v !== undefined ? `（${verdictLabel(v)}）` : ""}`}
                        onClick=${() => setPos(i)}>
                  <img src=${(!it.type || it.type === "image") ? imageThumbUrl(it.id, it) : it.thumb_url} loading="lazy" alt="" />
                  ${v !== undefined ? html`<span class=${"labeler-qdot " + verdictClass(v)} aria-hidden="true"></span>` : null}
                </button>`;
            })}
          </div>`}
      </section>

      <aside class="labeler-side">
        <div class="labeler-side-card">
          <div class="labeler-side-head">
            <span class="kicker">${tr("訓練狀態")}</span>
            <span class="mutetext mono" title=${tr("交叉驗證分數要 {n} 張以上才有意義", { n: CV_MIN_LABELS })}>${labelled} / ${CV_MIN_LABELS}</span>
          </div>
          <div class="labeler-pip-grid">
            <div class=${"labeler-pip-box pos" + (posCount >= MIN_PER_CLASS ? " ok" : "")}>
              <div class="labeler-pip-top">
                <span>✓ ${tr("符合")}</span>
                <b>${posCount}</b>
              </div>
              <div class="labeler-pips" aria-hidden="true">
                ${Array.from({ length: MIN_PER_CLASS }).map((_, i) => html`
                  <i key=${i} class=${i < posCount ? "on" : ""}></i>`)}
              </div>
            </div>
            <div class=${"labeler-pip-box neg" + (negCount >= MIN_PER_CLASS ? " ok" : "")}>
              <div class="labeler-pip-top">
                <span>✕ ${tr("不符合")}</span>
                <b>${negCount}</b>
              </div>
              <div class="labeler-pips" aria-hidden="true">
                ${Array.from({ length: MIN_PER_CLASS }).map((_, i) => html`
                  <i key=${i} class=${i < negCount ? "on" : ""}></i>`)}
              </div>
            </div>
          </div>
          <div class="progress labeler-progress"
               title=${`累計 ${posCount}+ / ${negCount}− / ${counts.unsure}?（含影片幀）· ${CV_MIN_LABELS} 張以上驗證較準`}>
            <div style=${{ width: `${Math.min(100, Math.round(labelled / CV_MIN_LABELS * 100))}%` }}></div>
          </div>
          <button type="button"
                  class=${"btn-block " + (trainReady ? "btn-accent-solid" : "btn-secondary")}
                  disabled=${training || !tag || !trainReady}
                  onClick=${train}>${trainLabel}</button>
          ${clf ? html`
            <div class="labeler-clf-chip" title=${new Date(clf.trained_at).toLocaleString()}>
              <span class="labeler-tagdot ready" aria-hidden="true"></span>
              <span>${clf.reliable && clf.cv_score != null ? `PR-AUC ${(clf.cv_score * 100).toFixed(0)}%` : tr("初步模型")}</span>
            </div>` : null}
        </div>

        <div class="labeler-side-sec">
          <div class="labeler-side-head">
            <span class="kicker">${tr("這一輪")}</span>
            ${judgedInBatch ? html`<span class="mutetext">${tr("已標 {n} 張", { n: judgedInBatch })}</span>` : null}
          </div>
          <div class="labeler-counts compact">
            <div class="pos"><b>${round.pos}</b><small>✓</small></div>
            <div class="neg"><b>${round.neg}</b><small>✕</small></div>
            <div class="unc"><b>${round.unsure}</b><small>?</small></div>
          </div>
        </div>

        ${tagPrompts.length ? html`
          <div class="labeler-side-sec">
            <span class="kicker">${tr("搜尋描述")}</span>
            <div class="labeler-prompts">
              ${tagPrompts.slice(0, 4).map((p, i) => html`<span key=${i} class="labeler-prompt-chip">${p}</span>`)}
            </div>
          </div>` : null}

        <div class="labeler-side-sec labeler-shortcuts">
          <span class="kicker">${tr("快捷鍵")}</span>
          <div class="labeler-kbd-grid">
            ${[["1", "符合"], ["2", "不符合"], ["3", "不確定"],
               ["Z", "復原"], ["V", "原圖"], ["←/→", "切換"]].map(([k, what]) => html`
              <div class="shortcut-row" key=${k}><span class="kbd">${k}</span><span>${tr(what)}</span></div>`)}
          </div>
        </div>
      </aside>

      ${inspectItem ? html`
        <${DetailModal} imageId=${inspectItem.id} tags=${tags} toast=${toast}
          items=${queue.filter(x => !x.type || x.type === "image")}
          onStep=${(delta) => {
            const imgs = queue.filter(x => !x.type || x.type === "image");
            const at = imgs.findIndex(x => x.id === inspectItem.id);
            if (at < 0 || !imgs.length) return;
            const next = imgs[(at + delta + imgs.length) % imgs.length];
            if (next) setInspectItem(next);
          }}
          onClose=${() => setInspectItem(null)}
          onLabeled=${() => refreshTags()}
          onTrashed=${() => {
            const goneId = inspectItem.id;
            setInspectItem(null);
            setQueue(q => q.filter(x => x.id !== goneId));
          }} />` : null}

      ${Guides ? html`<${Guides.PageGuideModal} page="label" open=${guide.open} onClose=${guide.closeGuide} />` : null}
    </div>`;
}

// ---------- New Views ----------
if (typeof window !== "undefined" && !window.__lisPwaHooked) {
  window.__lisPwaHooked = true;
  window.__lisInstallPrompt = null;
  window.addEventListener("beforeinstallprompt", (e) => {
    e.preventDefault();
    window.__lisInstallPrompt = e;
    window.dispatchEvent(new Event("lis:pwa-install"));
  });
  window.addEventListener("appinstalled", () => {
    window.__lisInstallPrompt = null;
    window.dispatchEvent(new Event("lis:pwa-install"));
  });
}

function Login({ onLogin }) {
  const [password, setPassword] = useState("");
  const [needsSetup, setNeedsSetup] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    api("/api/auth/status").then(r => setNeedsSetup(r.needs_setup)).catch(() => {});
  }, []);

  const submit = async (e) => {
    e.preventDefault();
    setError(null);
    try {
      await post(needsSetup ? "/api/auth/setup" : "/api/auth/login", { password });
      onLogin();
    } catch(err) {
      setError(err.message);
    }
  };

  return html`
    <main class="main" style=${{maxWidth: 400, margin: "100px auto", textAlign: "center"}}>
      <h2>${needsSetup ? tr("歡迎使用！請設定密碼") : tr("登入")}</h2>
      <form onSubmit=${submit}>
        <input type="text" name="username" value="ownlens" readOnly tabIndex="-1" autocomplete="username" aria-hidden="true"
               style=${{position: "absolute", width: 1, height: 1, opacity: 0, pointerEvents: "none"}} />
        <input type="password" name="password" autocomplete=${needsSetup ? "new-password" : "current-password"}
               placeholder=${tr("密碼")} value=${password} onInput=${e => setPassword(e.target.value)} autoFocus style=${{width: "100%", marginBottom: 12}} />
        <button class="primary" type="submit" style=${{width: "100%"}}>${needsSetup ? tr("完成設定") : tr("登入")}</button>
      </form>
      ${error ? html`<div class="mutetext" style=${{color:"var(--neg)", marginTop: 12}}>${error}</div>` : null}
    </main>`;
}


function SetupWizard({ setup, onComplete }) {
  const defaults = setup.defaults || {};
  const [clipModel, setClipModel] = useState(defaults.clip_model || "SigLIP2-B16");
  const dinoModel = defaults.dino_model && defaults.dino_model !== "off" ? defaults.dino_model : "dinov2-base";
  const [videosEnabled, setVideosEnabled] = useState(Boolean(defaults.videos_enabled));
  const [videoPreset, setVideoPreset] = useState(defaults.video_preset || "中");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState(null);

  const submit = async (e) => {
    e.preventDefault();
    if (!clipModel || saving) return;
    setSaving(true);
    setError(null);
    try {
      const choices = {
        clip_model: clipModel,
        dino_model: dinoModel,
        videos_enabled: videosEnabled,
        video_preset: videoPreset,
      };
      const changes = setup.restarting
        ? Object.fromEntries(Object.entries(choices).filter(([key, value]) => defaults[key] !== value))
        : choices;
      if (Object.keys(changes).length) await post("/api/onboarding/complete", changes);
      onComplete();
    } catch (err) { setError(err.message); }
    finally { setSaving(false); }
  };

  // Show download size and free space before finishing: this is the most common failure point,
  // where users otherwise only see a stalled progress bar.
  const pick = (list, key) => (list || []).find(m => m.key === key) || {};
  const downloadMb = Number(pick(setup.clip_models, clipModel).approx_download_mb || 0)
    + Number(pick(setup.dino_models, dinoModel).approx_download_mb || 0)
    + Number((setup.clothing_parser || {}).approx_download_mb || 0);
  const freeBytes = setup.disk ? setup.disk.free_bytes : null;
  const needBytes = downloadMb * 1024 * 1024 * 1.5;   // Buffer for extraction and cache
  const tight = freeBytes != null && freeBytes < needBytes;
  const downloadNotice = html`
    <div class="notice ${tight ? "warn" : ""}">
      這個組合第一次使用時要下載約 <b>${fmtMb(downloadMb)}</b> 的模型權重(只下載一次,之後完全離線可用)。
      ${freeBytes != null ? html` 目前磁碟剩餘 <b>${fmtBytes(freeBytes)}</b>。` : null}
      ${tight ? html` <b>空間可能不足</b>,建議先清出空間再開始。` : null}
      <div class="mutetext" style=${{ marginTop: 4 }}>下載慢或連不上時,之後可在「設定 → 模型下載」改用鏡像站或改用離線模型包;中斷的下載會續傳。</div>
    </div>`;

  // Four-step wizard (340px step sidebar + content). Because the password is set on the login
  // screen before entering here (none in test mode), mark step 1 as completed/skipped
  // rather than pretending it will be prompted again.
  const STEPS = [
    { title: "設定密碼", hint: "在登入畫面完成（測試模式不使用密碼）" },
    { title: "選擇模型", hint: "決定下載量" },
    { title: "加入資料夾", hint: "完成設定後第一件事" },
    { title: "開始索引", hint: "可以先離開" },
  ];
  const CURRENT = 1;

  return html`
    <div class="wizard-shell setup-wizard">
      <aside class="wizard-aside">
        <div style=${{ display: "flex", alignItems: "center", gap: 9 }}>
          <span class="brand-mark"><${Icon} name="library" size=${18} /></span>
          <span style=${{ fontFamily: "var(--font-heading)", fontWeight: 500, fontSize: 15, letterSpacing: "-.01em" }}>OwnLens</span>
        </div>
        <div>
          <h1>${tr("初次設定")}</h1>
        </div>
        <ol class="wizard-steps">
          ${STEPS.map((s, i) => html`
            <li key=${s.title} class=${"wizard-step" + (i === CURRENT ? " current" : i < CURRENT ? " done" : "")}>
              <span class="num">${i < CURRENT ? "✓" : i + 1}</span>
              <span class="copy"><strong>${s.title}</strong><small>${s.hint}</small></span>
            </li>`)}
        </ol>
        <div style=${{ marginTop: "auto", display: "flex", alignItems: "center", gap: 7,
                       fontSize: 11, color: "var(--color-neutral-500)" }}>
          <${IconLock} size=${13} />本機處理 · 無上傳 · 無遙測
        </div>
      </aside>

      <section class="wizard-body">
      <div class="wizard-inner">
      <div>
        <div class="wizard-kicker">步驟 2 / 4</div>
        <h2>選擇模型</h2>
        <p class="wizard-blurb">${tr("CLIP 為必選，其餘功能可稍後在設定開啟。")}</p>
      </div>
      <form onSubmit=${submit} style=${{ display: "flex", flexDirection: "column", gap: 22 }}>
        <div class="scard">
          <h3>CLIP 搜尋模型 <span class="badge trained">必選</span></h3>
          <div class="desc">負責圖片語意、文字搜尋與標籤分類。首次索引時才會載入或下載模型。</div>
          ${(setup.clip_models || []).map(m => html`
            <label class="modelrow ${clipModel === m.key ? "sel" : ""}" key=${m.key}>
              <input type="radio" name="setup-clip" checked=${clipModel === m.key}
                     onChange=${() => setClipModel(m.key)} />
              <span class="grow"><span class="mname">${m.key}</span>
                ${m.key === "SigLIP2-B16" ? html` <span class="badge">推薦</span>` : null}
                <div class="msub">${m.note} · 約 ${m.approx_download_mb}MB</div>
                <${LicenseChip} license=${m.license} />
              </span>
            </label>`) }
        </div>

        <div class="scard">
          <div class="modelrow">
            <span class="grow"><span class="mname">啟用 DINOv2 視覺相似</span>
              <div class="msub">${tr("比對圖片的構圖與質感。")}</div></span>
          </div>
          <div class="setup-options">
            ${(setup.dino_models || []).map(m => html`
              <div class="modelrow" key=${m.key}>
                <span class="grow"><span class="mname">${m.key}</span>
                  <div class="msub">${m.note} · 約 ${m.approx_download_mb}MB</div>
                  <${LicenseChip} license=${m.license} /></span>
              </div>`) }
          </div>
        </div>

        <div class="scard">
          <label class="modelrow ${videosEnabled ? "sel" : ""}">
            <input type="checkbox" checked=${videosEnabled} onChange=${e => setVideosEnabled(e.target.checked)} />
            <span class="grow"><span class="mname">啟用影片抽幀索引</span>
              <div class="msub">${tr("擷取影片畫面供搜尋。")}</div></span>
          </label>
          ${videosEnabled ? html`
            <label class="setup-inline">抽幀密度
              <select value=${videoPreset} onChange=${e => setVideoPreset(e.target.value)}>
                ${(setup.video_presets || []).map(p => html`<option value=${p}>${p}</option>`)}
              </select>
              <span class="mutetext">短於或等於 12 秒仍至少保留 3 個可搜尋幀。</span>
            </label>` : null}
        </div>

        ${downloadNotice}
        ${error ? html`<div class="notice err">${error}</div>` : null}
        <div class="wizard-nav">
          <button class="btn-primary" type="submit" disabled=${saving || !clipModel}>
            ${saving ? "儲存設定中…" : "下一步：加入資料夾"}
          </button>
        </div>
      </form>
      </div>
      </section>
    </div>`;
}

// ---------- Review queue (PLAN-AUTO-ORGANIZE M2) ----------
function ReviewQueue({ tags, toast, refreshTags, onGo }) {
  const [tagId, setTagId] = useState("");
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [saving, setSaving] = useState(false);
  const savingRef = useRef(false);
  const request = useRef(0);
  const fullPage = useRef(false);
  const [mode, setMode] = useState("list");   // list | focus | grid
  const [cursor, setCursor] = useState(0);
  const [selected, setSelected] = useState(new Set());
  const [inspectItem, setInspectItem] = useState(null);
  const [sessionDone, setSessionDone] = useState(0);
  const [flash, setFlash] = useState(null);
  const flashTimer = useRef(null);
  const stripRef = useRef(null);
  const Guides = typeof window !== "undefined" ? window.V2Guides : null;
  const guide = Guides
    ? Guides.usePageGuide("review")
    : { open: false, openGuide: () => {}, closeGuide: () => {} };
  const eligibleTags = tags.filter(t => t.auto_hi != null);

  const load = useCallback(async () => {
    const generation = ++request.current;
    setLoading(true);
    setError(null);
    setItems([]);
    setCursor(0);
    setSelected(new Set());
    try {
      const params = new URLSearchParams();
      if (tagId) params.set("tag_id", tagId);
      params.set("limit", 100);
      const rows = await api("/api/review-queue?" + params);
      if (generation === request.current) {
        fullPage.current = rows.length === 100;
        setItems(rows);
      }
    } catch (e) {
      if (generation === request.current) setError(e.message);
    } finally {
      if (generation === request.current) setLoading(false);
    }
  }, [tagId]);
  useEffect(() => {
    load();
    return () => { ++request.current; clearTimeout(flashTimer.current); };
  }, [load]);

  const key = (it) => it.image_id + "-" + it.tag_id;
  const applyAction = useCallback(async (targets, action) => {
    if (!targets.length || loading || savingRef.current) return;
    const generation = request.current;
    savingRef.current = true;
    setSaving(true);
    try {
      await post("/api/review-queue/batch", {
        items: targets.map(it => ({ image_id: it.image_id, tag_id: it.tag_id })), action });
      if (generation !== request.current) return;
      const removed = new Set(targets.map(key));
      setItems(prev => prev.filter(x => !removed.has(key(x))));
      setSelected(prev => new Set([...prev].filter(k => !removed.has(k))));
      setCursor(c => Math.max(0, Math.min(c, items.length - targets.length - 1)));
      if (action === "approve" || action === "reject") {
        setSessionDone(d => d + targets.length);
        if (mode === "focus") {
          clearTimeout(flashTimer.current);
          setFlash({ value: action === "approve" ? 1 : -1, seq: Date.now() });
          flashTimer.current = setTimeout(() => setFlash(null), 500);
        }
      }
      if (refreshTags && (action === "approve" || action === "reject")) refreshTags();
      if (fullPage.current && targets.length === items.length) load();
    } catch (e) {
      if (generation === request.current) toast(e.message);
    } finally {
      savingRef.current = false;
      setSaving(false);
    }
  }, [items.length, loading, load, toast, mode, refreshTags]);

  const approveAll = useCallback(async () => {
    if (!items.length || savingRef.current) return;
    if (items.length > 1 && typeof window !== "undefined" && typeof window.v2Confirm === "function") {
      const ok = await window.v2Confirm({
        title: tr("全部接受"),
        message: tr("確認將目前 {n} 筆候選全部標記為符合？", { n: items.length }),
        confirmLabel: tr("全部接受"),
      });
      if (!ok) return;
    }
    applyAction(items, "approve");
  }, [items, applyAction]);

  const scan = async () => {
    try {
      await post("/api/auto-organize/scan");
      toast(tr("已排入自動整理掃描，完成後重新整理此頁看結果"));
    } catch (e) { toast(e.message); }
  };
  const tagName = (id) => (tags.find(t => t.id === id) || {}).name || `#${id}`;
  const current = items[cursor] || null;
  const selectedItems = items.filter(it => selected.has(key(it)));
  const toggleSelected = (it) => setSelected(prev => {
    const next = new Set(prev), k = key(it);
    if (next.has(k)) next.delete(k); else next.add(k);
    return next;
  });
  const later = useCallback(() => {
    if (items.length) setCursor(c => (c + 1) % items.length);
  }, [items.length]);

  useEffect(() => {
    const el = stripRef.current && stripRef.current.querySelector(".labeler-qitem.is-cur");
    if (el && typeof el.scrollIntoView === "function") {
      el.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "center" });
    }
  }, [cursor, items.length, mode]);

  useEffect(() => {
    const onKey = (e) => {
      if (mode !== "focus" || !current || savingRef.current || e.repeat || inspectItem || guide.open) return;
      if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
      if (e.key === "1") applyAction([current], "approve");
      else if (e.key === "2") applyAction([current], "reject");
      else if (e.key === "3" || e.key === "ArrowRight") later();
      else if (e.key === "ArrowLeft") setCursor(c => (c - 1 + items.length) % items.length);
      else if (e.key === "v" || e.key === "V") setInspectItem(current);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [mode, current, items.length, applyAction, later, inspectItem, guide.open]);

  const modalItems = useMemo(() => {
    const seen = new Set();
    const out = [];
    for (const x of items) {
      if (seen.has(x.image_id)) continue;
      seen.add(x.image_id);
      out.push({ ...x, id: x.image_id });
    }
    return out;
  }, [items]);

  const pctOf = (score) => Math.max(0, Math.min(100, Math.round((score || 0) * 100)));
  const lows = eligibleTags.map(t => t.auto_lo).filter(v => v != null);
  const highs = eligibleTags.map(t => t.auto_hi).filter(v => v != null);
  const bandTitle = lows.length && highs.length
    ? tr("信心區間 {lo} – {hi}", { lo: Math.min(...lows).toFixed(2), hi: Math.max(...highs).toFixed(2) })
    : "";

  return html`
    <main class="main pane">
      <div class="strip-bar review-bar">
        <div class="review-bar-stats">
          ${loading || error ? null : html`
            <span class=${"review-count-pill" + (!items.length ? " done" : "")} title=${bandTitle || null}>
              ${items.length ? tr("待覆核 {n}", { n: items.length }) : tr("已清零")}
            </span>`}
          ${sessionDone ? html`
            <span class="review-done-pill">${tr("已處理 {n}", { n: sessionDone })}</span>` : null}
        </div>
        <span class="grow"></span>
        <select value=${tagId} disabled=${saving} aria-label="覆核標籤" onChange=${(e) => setTagId(e.target.value)}
                style=${{ minHeight: 28, fontSize: 12 }}>
          <option value="">${tr("全部自動標籤")}</option>
          ${eligibleTags.map(t => html`<option key=${t.id} value=${t.id}>${t.name}</option>`)}
        </select>
        <div class="segmented">
          <button type="button" class=${mode === "list" ? "active" : ""} onClick=${() => setMode("list")}>${tr("清單")}</button>
          <button type="button" class=${mode === "focus" ? "active" : ""} onClick=${() => setMode("focus")}>${tr("逐張")}</button>
          <button type="button" class=${mode === "grid" ? "active" : ""} onClick=${() => setMode("grid")}>${tr("批次格狀")}</button>
        </div>
        <button type="button" class="btn-ghost small review-scan-btn" title=${tr("重新掃描")} onClick=${scan}>
          <${Icon} name="refresh" size=${13} /><span>${tr("重新掃描")}</span>
        </button>
        <button type="button" class="btn-secondary small" disabled=${saving || !items.length}
                onClick=${approveAll}>${tr("全部接受")}</button>
        ${Guides ? html`<${Guides.GuideTriggerButton} onClick=${guide.openGuide} />` : null}
      </div>

      <div class="scroll-pane">
        ${error ? html`<${LoadFailure} error=${error} onRetry=${load} />` : null}
        ${!loading && !error && !items.length && !eligibleTags.length ? html`
          <div class="empty"><div class="empty-inner">
            <span class="empty-icon"><${Icon} name="review" size=${30} /></span>
            <h3>${tr("尚無自動整理標籤")}</h3>
            <div class="flow-steps-mini" aria-hidden="true">
              <span class="flow-step">1 ${tr("標記")}</span>
              <span class="flow-arrow">→</span>
              <span class="flow-step">2 ${tr("訓練")}</span>
              <span class="flow-arrow">→</span>
              <span class="flow-step active">3 ${tr("自動貼標")}</span>
            </div>
            <div class="row">
              ${onGo ? html`
                <button type="button" class="btn-accent-solid" onClick=${() => onGo("organize", "tags")}>${tr("前往標籤設定 →")}</button>` : null}
              ${Guides ? html`
                <button type="button" class="btn-ghost" onClick=${guide.openGuide}>${tr("教學示意")}</button>` : null}
            </div>
          </div></div>` : null}
        ${loading ? html`<div class="mutetext"><span class="loading-indicator"><i></i>${tr("載入中…")}</span></div>` : null}

        ${mode === "list" && items.length ? html`
          <div class="review-list">
            ${items.map(it => {
              const p = pctOf(it.score);
              return html`
                <div class="review-row" key=${key(it)}>
                  <button type="button" class="review-thumb-btn" title=${tr("放大檢視原圖")}
                          onClick=${() => setInspectItem(it)}>
                    <img src=${imageThumbUrl(it.image_id, it)} loading="lazy" alt=${it.name || ""} />
                    <span class="review-thumb-zoom" aria-hidden="true"><${Icon} name="zoomIn" size=${14} /></span>
                  </button>
                  <span class="grow">
                    <span class="rtitle">
                      <span class="chip">${tagName(it.tag_id)}</span>
                      <span class="review-meter" title=${`${(it.score * 100).toFixed(1)}%`}>
                        <span class="review-meter-track"><i style=${{ width: `${p}%` }}></i></span>
                        <span class="mono">${p}%</span>
                      </span>
                    </span>
                    <span class="rname" title=${it.name}>${it.name}</span>
                  </span>
                  <span class="review-row-acts">
                    <button type="button" class="pos review-btn" disabled=${saving}
                            onClick=${() => applyAction([it], "approve")}>✓ ${tr("接受")}</button>
                    <button type="button" class="neg review-btn" disabled=${saving}
                            onClick=${() => applyAction([it], "reject")}>✕ ${tr("拒絕")}</button>
                    <button type="button" class="btn-ghost small review-skip" disabled=${saving}
                            title=${tr("移出佇列")} aria-label=${tr("跳過")}
                            onClick=${() => applyAction([it], "skip")}>
                      <${Icon} name="close" size=${14} />
                    </button>
                  </span>
                </div>`;
            })}
          </div>` : null}

        ${mode === "focus" && current ? html`
          <div class="review-focus-wrap">
            <div class="review-focus">
              <div class="review-stage">
                <img class="bigimg is-clickable" src=${imageFileUrl(current.image_id, current)} alt=${current.name || ""}
                     title=${tr("點一下放大檢視原圖（V）")}
                     onClick=${() => setInspectItem(current)} />
                <button type="button" class="labeler-nav prev" disabled=${items.length <= 1}
                        aria-label=${tr("上一張（←）")}
                        onClick=${() => setCursor(c => (c - 1 + items.length) % items.length)}>‹</button>
                <button type="button" class="labeler-nav next" disabled=${items.length <= 1}
                        aria-label=${tr("下一張（→）")}
                        onClick=${later}>›</button>
                <div class="labeler-stage-top">
                  <span class="labeler-pill">
                    <${Icon} name="tags" size=${12} />${tagName(current.tag_id)} · ${pctOf(current.score)}%
                  </span>
                  <button type="button" class="labeler-pill btn" title=${tr("放大檢視原圖（V）")}
                          onClick=${() => setInspectItem(current)}>
                    <${Icon} name="zoomIn" size=${12} />${tr("原圖")}
                  </button>
                </div>
                ${flash ? html`
                  <div key=${flash.seq} class=${"labeler-flash " + (flash.value === 1 ? "pos" : "neg")} aria-hidden="true">
                    ${flash.value === 1 ? `✓ ${tr("已接受")}` : `✕ ${tr("已拒絕")}`}
                  </div>` : null}
              </div>
              <div class="review-side">
                <div class="labeler-side-head">
                  <span class="kicker">${tr("覆核建議")}</span>
                  <span class="mutetext mono">${cursor + 1} / ${items.length}</span>
                </div>
                <h2>${tagName(current.tag_id)}</h2>
                <div class="review-meter lg">
                  <span class="review-meter-track"><i style=${{ width: `${pctOf(current.score)}%` }}></i></span>
                  <span class="review-score">${(current.score * 100).toFixed(1)}%</span>
                </div>
                <div class="mutetext rname" title=${current.name}>${current.name}</div>
                <div class="review-side-acts">
                  <button type="button" class="pos review-action" disabled=${saving}
                          onClick=${() => applyAction([current], "approve")}>
                    <span>✓ ${tr("接受")}</span><span class="kbd">1</span>
                  </button>
                  <button type="button" class="neg review-action" disabled=${saving}
                          onClick=${() => applyAction([current], "reject")}>
                    <span>✕ ${tr("拒絕")}</span><span class="kbd">2</span>
                  </button>
                  <button type="button" class="btn-secondary review-action"
                          onClick=${later}>
                    <span>${tr("稍後")}</span><span class="kbd">3</span>
                  </button>
                </div>
                <div class="review-keyhint">
                  <span class="kbd">1</span>${tr("接受")}
                  <span class="kbd">2</span>${tr("拒絕")}
                  <span class="kbd">3</span>${tr("稍後")}
                  <span class="kbd">V</span>${tr("原圖")}
                </div>
              </div>
            </div>
            <div class="labeler-queue" ref=${stripRef} role="list" aria-label=${tr("覆核佇列縮圖")}>
              ${items.map((it, i) => html`
                <button key=${key(it)} type="button" role="listitem"
                        class=${"labeler-qitem" + (i === cursor ? " is-cur" : "")}
                        title=${`${i + 1}. ${tagName(it.tag_id)} · ${pctOf(it.score)}%`}
                        onClick=${() => setCursor(i)}>
                  <img src=${imageThumbUrl(it.image_id, it)} loading="lazy" alt="" />
                </button>`)}
            </div>
          </div>` : null}

        ${mode === "grid" && items.length ? html`
          <div class="review-batchbar">
            <b>${tr("已選 {n}", { n: selected.size })}</b>
            <button type="button" class="pos small" disabled=${saving || !selected.size}
                    onClick=${() => applyAction(selectedItems, "approve")}>✓ ${tr("接受")}</button>
            <button type="button" class="neg small" disabled=${saving || !selected.size}
                    onClick=${() => applyAction(selectedItems, "reject")}>✕ ${tr("拒絕")}</button>
            <button type="button" class="btn-ghost small" disabled=${saving || !selected.size}
                    onClick=${() => applyAction(selectedItems, "skip")}>${tr("略過")}</button>
            <span class="grow"></span>
            <button type="button" class="btn-ghost small" onClick=${() => setSelected(new Set(items.map(key)))}>${tr("全選")}</button>
            <button type="button" class="btn-ghost small" disabled=${!selected.size}
                    onClick=${() => setSelected(new Set())}>${tr("清除")}</button>
          </div>
          <div class="grid review-grid">
            ${items.map(it => {
              const p = pctOf(it.score);
              return html`
                <div class=${"card review-card" + (selected.has(key(it)) ? " selected" : "")}
                     key=${key(it)} onClick=${() => toggleSelected(it)}>
                  <div class="review-card-media">
                    <img src=${imageThumbUrl(it.image_id, it)} loading="lazy" alt=${it.name || ""} />
                    <${SelectCheck} checked=${selected.has(key(it))} label=${`選取 ${it.name || ""}`}
                                    onToggle=${() => toggleSelected(it)} />
                    <button type="button" class="review-card-zoom" title=${tr("放大檢視原圖")}
                            aria-label=${tr("放大檢視")}
                            onClick=${(e) => { e.stopPropagation(); setInspectItem(it); }}>
                      <${Icon} name="zoomIn" size=${13} />
                    </button>
                  </div>
                  <div class="review-card-meta">
                    <b title=${tagName(it.tag_id)}>${tagName(it.tag_id)}</b>
                    <span class="mono">${p}%</span>
                  </div>
                  <div class="review-quick" onClick=${e => e.stopPropagation()}>
                    <button type="button" class="pos small" disabled=${saving}
                            aria-label=${tr("接受")} onClick=${() => applyAction([it], "approve")}>✓</button>
                    <button type="button" class="neg small" disabled=${saving}
                            aria-label=${tr("拒絕")} onClick=${() => applyAction([it], "reject")}>✕</button>
                  </div>
                </div>`;
            })}
          </div>` : null}

        ${!loading && !error && !items.length && eligibleTags.length ? html`
          <div class="empty"><div class="empty-inner">
            <span class="empty-icon review-done-icon"><${Icon} name="check" size=${30} /></span>
            <h3>${tr("全部覆核完成")}</h3>
            <div class="row">
              <button type="button" class="btn-secondary" onClick=${scan}>
                <${Icon} name="refresh" size=${13} />${tr("重新掃描")}
              </button>
            </div>
          </div></div>` : null}
      </div>

      ${inspectItem ? html`
        <${DetailModal} imageId=${inspectItem.image_id} tags=${tags} toast=${toast}
          items=${modalItems}
          onStep=${(delta) => {
            const at = modalItems.findIndex(x => x.id === inspectItem.image_id);
            if (at < 0 || !modalItems.length) return;
            const next = modalItems[(at + delta + modalItems.length) % modalItems.length];
            if (next) setInspectItem(next);
          }}
          onClose=${() => setInspectItem(null)}
          onLabeled=${() => refreshTags && refreshTags()}
          onTrashed=${() => {
            const goneId = inspectItem.image_id;
            setInspectItem(null);
            setItems(prev => prev.filter(x => x.image_id !== goneId));
          }} />` : null}

      ${Guides ? html`<${Guides.PageGuideModal} page="review" open=${guide.open} onClose=${guide.closeGuide} />` : null}
    </main>`;
}

function PeopleView({ toast, onGo }) {
  const [status, setStatus] = useState(null);
  const [people, setPeople] = useState([]);
  const [selected, setSelected] = useState(new Set());
  const [mergeTarget, setMergeTarget] = useState("");
  const [merging, setMerging] = useState(false);
  const [open, setOpen] = useState(null);
  const faceRequest = useRef(0);
  const faceTrigger = useRef(null);
  const splitDialog = useRef(null);
  const [splitting, setSplitting] = useState(false);
  const [pickedFaces, setPickedFaces] = useState(new Set());
  const [showRare, setShowRare] = useState(false);
  const [peopleKind, setPeopleKind] = useState("all");   // all | named | unnamed
  const [loadError, setLoadError] = useState(null);
  const load = useCallback(async () => {
    setLoadError(null);
    try {
      const [s, p] = await Promise.all([api("/api/face/status"), api("/api/persons")]);
      setStatus(s); setPeople(p);
    } catch (e) { setLoadError(e.message); }
  }, []);
  useEffect(() => { load(); }, [load]);
  const rename = async (person) => {
    const name = await window.v2Prompt({ title: "編輯人物名稱", message: "人物名稱（留白可清除）：", defaultValue: person.name || "", confirmLabel: "儲存" });
    if (name == null) return;
    try {
      await patch(`/api/persons/${person.id}`, { name });
      load();
    } catch (e) { toast(e.message); }
  };
  const merge = async () => {
    const target = Number(mergeTarget);
    const sources = people.filter(p => selected.has(p.id) && p.id !== target).map(p => p.id);
    if (merging || !selected.has(target) || !people.some(p => p.id === target) || !sources.length) return;
    setMerging(true);
    try {
      await post("/api/persons/merge", { target_id: target, source_ids: sources });
      setSelected(new Set()); setMergeTarget(""); await load(); toast("人物已合併。");
    } catch (e) { toast(e.message); }
    finally { setMerging(false); }
  };
  const closeFaces = useCallback(() => {
    ++faceRequest.current;
    setOpen(null);
    setPickedFaces(new Set());
    setSplitting(false);
    faceTrigger.current?.focus();
  }, []);
  useEffect(() => () => { ++faceRequest.current; }, []);
  useDialogFocus({
    open: Boolean(open),
    containerRef: splitDialog,
    onClose: closeFaces,
    restoreFocus: false,
    capture: false,
  });
  const showFaces = async (person, trigger) => {
    if (trigger) faceTrigger.current = trigger;
    const generation = ++faceRequest.current;
    setPickedFaces(new Set());
    setOpen({ person, faces: null });
    try {
      const faces = await api(`/api/persons/${person.id}/faces`);
      if (generation === faceRequest.current) setOpen({ person, faces });
    } catch (e) {
      if (generation === faceRequest.current) setOpen({ person, faces: null, error: e.message });
    }
  };
  const split = async () => {
    if (!open || !pickedFaces.size || splitting) return;
    const name = await window.v2Prompt({ title: "拆出新人物", message: "新人物名稱（可留白）：", defaultValue: "", confirmLabel: "拆出" });
    if (name == null) return;
    const generation = faceRequest.current;
    setSplitting(true);
    try {
      await post(`/api/persons/${open.person.id}/split`, { face_ids: [...pickedFaces], name });
      if (generation === faceRequest.current) closeFaces();
      load(); toast("選取的人臉已拆成新人物。");
    } catch (e) {
      if (generation === faceRequest.current) { setSplitting(false); toast(e.message); }
    }
  };
  if (loadError) return html`<main class="main page-pad"><${LoadFailure} error=${loadError} onRetry=${load} /></main>`;
  if (!status) return html`<main class="main page-pad"><div class="page-wrap"><div class="mutetext">載入中…</div></div></main>`;
  if (!status.enabled) return html`
    <main class="main page-pad">
      <div class="empty"><div class="empty-inner">
        <span class="empty-icon"><${Icon} name="people" size=${30} /></span>
        <h3>人物辨識尚未開啟</h3>
        <p>請到設定頁啟用；首次會下載本機 ONNX 模型並建立索引。</p>
        <div class="row"><button class="btn btn-primary" onClick=${() => onGo && onGo("settings", "models")}>去設定頁開啟 →</button></div>
      </div></div>
    </main>`;
  const visiblePeople = people.filter(p => showRare || p.source_count >= 3 || selected.has(p.id));
  const rareCount = people.filter(p => p.source_count < 3 && !selected.has(p.id)).length;
  const named = people.filter(p => p.name).length;
  const kindOf = (p) => (p.name ? "named" : "unnamed");
  const shownPeople = visiblePeople.filter(p => peopleKind === "all" || kindOf(p) === peopleKind);
  const picked = people.filter(p => selected.has(p.id));
  return html`
    <main class="main page-pad">
      <div class="page-wrap">
        <div class="page-head">
          <div>
            <h1>人物</h1>
            <p>${status.persons} 個分群，${named} 個已命名 · ${status.faces} 張已偵測人臉</p>
          </div>
          <div class="seg">
            ${[["all", "全部"], ["named", "已命名"], ["unnamed", "未命名"]].map(([k, label]) => html`
              <label key=${k} class="seg-opt"><input type="radio" name="pk"
                checked=${peopleKind === k} onChange=${() => setPeopleKind(k)} />${label}</label>`)}
          </div>
        </div>

        ${picked.length >= 2 ? html`
          <div class="merge-suggestion">
            <span class="merge-suggestion-avatars">
              <img src=${personThumbUrl(picked[0])} alt="" />
              <img src=${personThumbUrl(picked[1])} alt="" />
            </span>
            <span class="grow">
              <strong>「${picked[0].name || `未命名 #${picked[0].id}`}」和「${picked[1].name || `未命名 #${picked[1].id}`}」${picked.length > 2 ? ` 等 ${picked.length} 個分群` : ""}要合併成同一人嗎？</strong>
              <small>合併後共 ${picked.reduce((n, p) => n + (p.image_count || 0), 0)} 張圖片 · 合併是這裡唯一的破壞性動作，但可以再拆開</small>
            </span>
            <select value=${mergeTarget} disabled=${merging} onChange=${e => setMergeTarget(e.target.value)}
                    style=${{ minHeight: 28, fontSize: 12 }}>
              <option value="">保留哪一個名稱…</option>
              ${picked.map(p => html`<option key=${p.id} value=${p.id}>${p.name || `人物 #${p.id}`}</option>`)}
            </select>
            <button class="btn-primary" disabled=${merging || !picked.some(p => p.id === Number(mergeTarget))} style=${{ fontSize: 12 }} onClick=${merge}>合併</button>
            <button class="btn-ghost" disabled=${merging} style=${{ fontSize: 12 }} onClick=${() => { setSelected(new Set()); setMergeTarget(""); }}>不是</button>
          </div>` : null}

        ${rareCount ? html`<button class="btn-ghost small" style=${{ alignSelf: "flex-start" }}
          onClick=${() => setShowRare(v => !v)}>${showRare ? "收合零星人物" : `展開只出現 1-2 個來源的人物（${rareCount}）`}</button>` : null}

        <div class="people-grid">
          ${shownPeople.map(p => html`
            <div class="person-card" key=${p.id} style=${selected.has(p.id) ? { borderColor: "var(--accent)" } : null}>
              <button type="button" class="person-select" disabled=${merging}
                   aria-label=${tr("選取 {name}", { name: p.name || `#${p.id}` })} aria-pressed=${selected.has(p.id)}
                   onClick=${() => {
                     if (Number(mergeTarget) === p.id) setMergeTarget("");
                     setSelected(s => { const n = new Set(s); n.has(p.id) ? n.delete(p.id) : n.add(p.id); return n; });
                   }}><img src=${personThumbUrl(p)} alt="" /></button>
              <span class=${"pname" + (p.name ? "" : " unnamed")}>${p.name || `未命名 #${p.id}`}</span>
              <small>${p.image_count} 張${p.video_count ? ` · ${p.video_count} 支影片` : ""}</small>
              <div style=${{ display: "flex", gap: 4 }}>
                <button class="btn-ghost small" onClick=${() => rename(p)}>命名</button>
                <button class="btn-ghost small" disabled=${merging} onClick=${e => showFaces(p, e.currentTarget)}>拆分</button>
              </div>
            </div>`)}
        </div>
      </div>
      ${open ? html`
        <div class="modal-backdrop" onClick=${e => e.target === e.currentTarget && closeFaces()}>
          <div class="modal" ref=${splitDialog} role="dialog" aria-modal="true" aria-labelledby="face-split-title" style=${{ display: "block", maxWidth: 800, padding: 18 }}>
            <h3 id="face-split-title">${open.person.name || `人物 #${open.person.id}`} 的人臉</h3>
            <p class="mutetext">勾選被錯誤歸在這裡的人臉，再拆成一個新人物。</p>
            ${open.error ? html`<${LoadFailure} error=${open.error} onRetry=${() => showFaces(open.person)} />`
              : !open.faces ? html`<p role="status">${tr("載入中…")}</p>` : null}
            <div class="face-pick-grid">
              ${(open.faces || []).map(f => html`
                <label class="face-pick" key=${f.id}>
                  <input type="checkbox" disabled=${splitting} checked=${pickedFaces.has(f.id)} onChange=${() => setPickedFaces(s => { const n = new Set(s); n.has(f.id) ? n.delete(f.id) : n.add(f.id); return n; })} />
                  <img src=${f.thumb_url} alt="" />
                </label>`)}
            </div>
            <div style=${{ display: "flex", gap: 8, marginTop: 14 }}><button class="primary" disabled=${splitting || !pickedFaces.size} onClick=${split}>拆成新人物</button><button autoFocus onClick=${closeFaces}>關閉</button></div>
          </div>
        </div>` : null}
    </main>`;
}


// ---------- Model downloads (mirrors, disk space, offline packs) ----------
const fmtMb = (mb) => mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${Math.round(mb)} MB`;

// ---------- Nudity rule editor (used by NudeRulesSection in v2-settings.js) ----------
// Detections are facts, levels are preferences: remapping labels only recomputes columns, never reruns the model.
const NN_ZH = {
  FEMALE_GENITALIA_EXPOSED: "女性陰部露", MALE_GENITALIA_EXPOSED: "男性陰部露", ANUS_EXPOSED: "肛門露",
  FEMALE_BREAST_EXPOSED: "女性胸部露", MALE_BREAST_EXPOSED: "男性胸部露", BUTTOCKS_EXPOSED: "臀部露",
  BELLY_EXPOSED: "腹部露", ARMPITS_EXPOSED: "腋下露", FEET_EXPOSED: "腳露",
  FEMALE_GENITALIA_COVERED: "女性陰部遮", ANUS_COVERED: "肛門遮", FEMALE_BREAST_COVERED: "女性胸部遮",
  BUTTOCKS_COVERED: "臀部遮", BELLY_COVERED: "腹部遮", ARMPITS_COVERED: "腋下遮", FEET_COVERED: "腳遮",
  FACE_FEMALE: "女性臉", FACE_MALE: "男性臉",
};
const NN_GROUPS = [
  ["露", ["FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED", "ANUS_EXPOSED", "FEMALE_BREAST_EXPOSED",
          "MALE_BREAST_EXPOSED", "BUTTOCKS_EXPOSED", "BELLY_EXPOSED", "ARMPITS_EXPOSED", "FEET_EXPOSED"]],
  ["遮", ["FEMALE_GENITALIA_COVERED", "ANUS_COVERED", "FEMALE_BREAST_COVERED", "BUTTOCKS_COVERED",
          "BELLY_COVERED", "ARMPITS_COVERED", "FEET_COVERED"]],
  ["臉", ["FACE_FEMALE", "FACE_MALE"]],
];
const NN_GRADE_NAMES = { none: "無", low: "少", medium: "中", high: "多", unknown: "未判" };
function NudenetPanel({ toast, rulesOnly = true }) {
  const [status, setStatus] = useState(null);
  const [rules, setRules] = useState(null);          // Unsaved rules being edited
  const [busy, setBusy] = useState(false);
  const load = useCallback(async () => {
    try {
      const st = await api("/api/nudenet/status");
      setStatus(st);
      setRules(r => r || st.rules);
    } catch (e) {}
  }, []);
  useEffect(() => { load(); }, [load]);

  const saveRules = async () => {
    if (!rules) return;
    setBusy(true);
    try {
      const out = await put("/api/nudenet/rules", { rules });
      toast(`規則已存，重算了 ${out.rederived} 個人的等級`);
      setRules(out.rules);
      load();
    } catch (e) { toast(e.message); }
    finally { setBusy(false); }
  };
  const dirty = status && rules && JSON.stringify(rules) !== JSON.stringify(status.rules);

  if (!status) return html`<div class="nn-rules-only"><div class="mutetext">載入中…</div></div>`;
  const rulesEditor = rules ? html`
    <div class="axis-detail">
      <small>一個人取最高的那一級；「遮」是「有這個部位但穿著」的證據——內衣泳裝算少／中。部位篩選（露／遮／無）不看這張表。</small>
      ${NN_GROUPS.map(([group, labels]) => html`
        <div class="nn-rule-group" key=${group}>
          <span class="kicker">${group}</span>
          ${labels.map(label => html`
            <label class="nn-rule" key=${label}>
              <span>${NN_ZH[label] || label}</span>
              <select value=${rules.grades[label] || "none"} onChange=${(e) => setRules(r => ({ ...r, grades: { ...r.grades, [label]: e.target.value } }))}>
                ${["none", "low", "medium", "high"].map(g => html`<option key=${g} value=${g}>${NN_GRADE_NAMES[g]}</option>`)}
              </select>
            </label>`)}
        </div>`)}
      <div class="nn-rule-group">
        <label class="nn-rule"><span>框的最低信心</span>
          <input type="number" min="0" max="1" step="0.05" value=${rules.min_score}
                 onChange=${(e) => setRules(r => ({ ...r, min_score: Math.max(0, Math.min(1, parseFloat(e.target.value) || 0)) }))} /></label>
        <label class="nn-rule"><span>只算中心落在骨架框內的框</span>
          <input type="checkbox" checked=${rules.inside_bbox} onChange=${(e) => setRules(r => ({ ...r, inside_bbox: e.target.checked }))} /></label>
      </div>
      <div style=${{ display: "flex", gap: 8 }}>
        <button class="btn-primary small" disabled=${busy || !dirty} onClick=${saveRules}>儲存規則</button>
        <button class="btn-ghost small" disabled=${!dirty} onClick=${() => setRules(status.rules)}>還原</button>
      </div>
    </div>` : null;
  return html`
    <div class="nn-rules-only">
      ${status.rules_stale ? html`<div class="notice warn">有 ${status.rules_stale.toLocaleString()} 個人的等級還是舊規則算的；按下面的「儲存規則」立刻重算。</div>` : null}
      ${rulesEditor}
    </div>`;
}

// ---------- Albums view ----------

// Google Photos-style justified row layout:
// sizes each photo/video by its natural aspect ratio without distorting geometry,
// and left-aligns an incomplete final row at its natural height and width.
function layoutJustified(items, containerWidth, targetHeight = 190, gap = 8) {
  if (!items || !items.length) return [];
  const cw = (containerWidth && containerWidth > 150) ? containerWidth : 1200;
  const result = [];
  let row = [];
  let rowArSum = 0;

  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    const w = Number(it && it.width);
    const h = Number(it && it.height);
    // Clamp aspect ratio to [0.6, 1.85] so extreme panoramas or tall portraits stay balanced
    const ar = (w > 0 && h > 0) ? Math.min(1.85, Math.max(0.6, w / h)) : 1.333;
    row.push({ it, ar });
    rowArSum += ar;

    const gapsTotal = (row.length - 1) * gap;
    const availWidth = cw - gapsTotal;
    const computedH = availWidth / rowArSum;

    // Finalize the row once accumulated items drop near the target height
    if (computedH <= targetHeight * 1.15) {
      const finalH = Math.max(135, Math.min(Math.round(targetHeight * 1.25), Math.round(computedH)));
      let usedWidth = 0;
      for (let j = 0; j < row.length; j++) {
        const itemW = (j === row.length - 1)
          ? Math.max(60, cw - gapsTotal - usedWidth)
          : Math.round(finalH * row[j].ar);
        usedWidth += itemW;
        result.push({
          ...row[j].it,
          ar: row[j].ar,
          layoutWidth: itemW,
          layoutHeight: finalH,
        });
      }
      row = [];
      rowArSum = 0;
    }
  }

  // Incomplete final row: never stretch; render at targetHeight to preserve natural proportions
  if (row.length > 0) {
    for (let j = 0; j < row.length; j++) {
      const itemW = Math.round(targetHeight * row[j].ar);
      result.push({
        ...row[j].it,
        ar: row[j].ar,
        layoutWidth: itemW,
        layoutHeight: targetHeight,
      });
    }
  }

  return result;
}

function AlbumsView({ tags, toast, onSimilarFrame, onSimilarSearch, onPoseDebug, onClothingDebug,
                     openAlbum: openAlbumRequest, onOpenAlbumHandled, onAlbumsChanged, onEditRule,
                     onOpenAlbumChange, restorePlayer, onRestorePlayerHandled, onOpenMoments, onGo, onUploadToAlbum }) {
  const [albums, setAlbums] = useState([]);
  const [albumsLoaded, setAlbumsLoaded] = useState(false);
  const [albKind, setAlbKind] = useState("all");   // all | manual | smart(design §3)
  const [albumQuery, setAlbumQuery] = useState("");
  const [albumListSort, setAlbumListSort] = useState(() => {
    try { return localStorage.getItem("lis.albumListSort") || "name"; }
    catch (e) { return "name"; }
  });
  const [cardMenuId, setCardMenuId] = useState(null);
  const [detailMenuOpen, setDetailMenuOpen] = useState(false);
  const [open, setOpen] = useState(null);
  const [openingId, setOpeningId] = useState(null);
  const albumRequestRef = useRef({ id: null, generation: 0 });
  const recommendationRequestRef = useRef(0);
  const lastSelectedKeyRef = useRef(null);
  const closeAlbum = () => {
    albumRequestRef.current = { id: null, generation: albumRequestRef.current.generation + 1 };
    recommendationRequestRef.current++;
    setOpen(null);
    setOpeningId(null);
    setDetailMenuOpen(false);
    setSelectMode(false);
    setSelAlbumMenu(false);
    setSelected(null); setPlaying(null); setSelection(new Set());
    lastSelectedKeyRef.current = null;
  };
  useEffect(() => () => {
    albumRequestRef.current.generation++;
    recommendationRequestRef.current++;
  }, []);
  // Moments overview (v2-moments.js) has its own sidebar page; the banner above albums is a shortcut.
  const [momentSummary, setMomentSummary] = useState({ total: null, items: [] });
  const [selected, setSelected] = useState(null);
  const [playing, setPlaying] = useState(null);
  useRestorePlayer(restorePlayer, onRestorePlayerHandled, setPlaying);
  const [mediaFilter, setMediaFilter] = useState("all");
  const [recommendation, setRecommendation] = useState({ status: null, items: [], total: 0 });
  const [recommendationFilter, setRecommendationFilter] = useState("all");
  const [recommendationSelection, setRecommendationSelection] = useState(new Set());
  const [recommendationBusy, setRecommendationBusy] = useState(false);
  const [recommendationOpen, setRecommendationOpen] = useState(false);
  const [recColumns, setRecColumns] = useState(() => {
    try { return localStorage.getItem("lis.albumRecCols") === "2" ? 2 : 1; }
    catch (e) { return 1; }
  });
  const updateRecColumns = (cols) => {
    setRecColumns(cols);
    try { localStorage.setItem("lis.albumRecCols", String(cols)); } catch (e) {}
  };
  const [albumThreshold, setAlbumThreshold] = useState(20);
  const [usesGlobalThreshold, setUsesGlobalThreshold] = useState(true);
  const [layoutMode, setLayoutMode] = useState(() => {
    try { return localStorage.getItem("lis.albumLayout") || "justified"; }
    catch (e) { return "justified"; }
  });
  const updateLayoutMode = (mode) => {
    setLayoutMode(mode);
    try { localStorage.setItem("lis.albumLayout", mode); } catch (e) {}
  };
  const [albumDensity, setAlbumDensity] = useState(() => {
    try {
      const v = localStorage.getItem("lis.albumDensity");
      return ["tight", "comfy", "loose"].includes(v) ? v : "comfy";
    } catch (e) { return "comfy"; }
  });
  const updateAlbumDensity = (d) => {
    setAlbumDensity(d);
    try { localStorage.setItem("lis.albumDensity", d); } catch (e) {}
  };
  const [selectMode, setSelectMode] = useState(false);
  const [selection, setSelection] = useState(new Set());
  const [selAlbumMenu, setSelAlbumMenu] = useState(false);
  const [selTargetAlbums, setSelTargetAlbums] = useState([]);
  // Sort modes: added = album order; nudity_desc / nudity_asc = backend NudeNet sort;
  // name_asc / name_desc = natural filename sort on the frontend.
  const [albumSort, setAlbumSort] = useState(() => {
    try { return localStorage.getItem("lis.albumSort") || "added"; }
    catch (e) { return "added"; }
  });
  // Read from ref because openAlbum is called by mount-once effects such as popstate.
  const albumSortRef = useRef(albumSort);
  albumSortRef.current = albumSort;
  const backendSortOf = (s) => (s === "nudity_desc" || s === "nudity_asc" ? s : "added");
  const itemsUrl = (id) => `/api/collections/${id}/items?sort=${backendSortOf(albumSortRef.current)}`;

  // Notify App which album is open so the top search bar can scope queries to it.
  useEffect(() => {
    onOpenAlbumChange && onOpenAlbumChange(open ? { id: open.id, name: open.name, smart: Boolean(open.smart) } : null);
  }, [open?.id, open?.name, open?.smart]);   // eslint-disable-line
  useEffect(() => () => { onOpenAlbumChange && onOpenAlbumChange(null); }, []);   // eslint-disable-line

  // Close card/header "More" and "Add to album" menus on outside click or Esc.
  useEffect(() => {
    if (cardMenuId == null && !detailMenuOpen && !selAlbumMenu) return;
    const onPointerDown = (e) => {
      if (cardMenuId != null && !e.target.closest(".v2-album-more-wrap")) setCardMenuId(null);
      if (detailMenuOpen && !e.target.closest(".v2-album-detail-more")) setDetailMenuOpen(false);
      if (selAlbumMenu && !e.target.closest(".v2-selmenu") && !e.target.closest(".v2-selbar")) setSelAlbumMenu(false);
    };
    const onKey = (e) => {
      if (e.key !== "Escape") return;
      if (selAlbumMenu) { e.preventDefault(); setSelAlbumMenu(false); }
      else if (detailMenuOpen) { e.preventDefault(); setDetailMenuOpen(false); }
      else if (cardMenuId != null) { e.preventDefault(); setCardMenuId(null); }
    };
    document.addEventListener("pointerdown", onPointerDown, true);
    window.addEventListener("keydown", onKey, true);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown, true);
      window.removeEventListener("keydown", onKey, true);
    };
  }, [cardMenuId, detailMenuOpen, selAlbumMenu]);

  const loadAlbums = useCallback(async () => {
    try { setAlbums(await api("/api/collections")); } catch (e) { toast(e.message); }
    finally { setAlbumsLoaded(true); }
    api("/api/video-bookmarks?limit=3").then(setMomentSummary).catch(() => {});
    onAlbumsChanged && onAlbumsChanged();
  }, [toast]);   // eslint-disable-line — onAlbumsChanged is a notifier and should not recreate this callback

  const togglePin = async (album) => {
    try {
      const nextPinned = !album.pinned;
      await patch(`/api/collections/${album.id}/pin`, { pinned: nextPinned });
      setOpen(curr => curr && curr.id === album.id ? { ...curr, pinned: nextPinned } : curr);
      loadAlbums();
      toast(album.pinned ? `已取消釘選「${album.name}」` : `已釘選「${album.name}」到側欄`);
    } catch (e) { toast(e.message); }
  };
  useEffect(() => { loadAlbums(); }, [loadAlbums]);

  const loadRecommendations = useCallback(async (id, filter = "all", { background = false, retrain = false } = {}) => {
    if (id !== albumRequestRef.current.id) return;
    const generation = ++recommendationRequestRef.current;
    const stale = () => generation !== recommendationRequestRef.current
      || id !== albumRequestRef.current.id;
    if (!background) {
      setRecommendationSelection(new Set());
      setRecommendation({ status: { state: "loading" }, items: [], total: 0 });
    }
    try {
      if (retrain) {
        await post(`/api/collections/${id}/recommendations/retrain`);
        if (stale()) return;
      }
      const result = await api(`/api/collections/${id}/recommendations?media=${filter}&limit=120`);
      if (!stale()) {
        setRecommendation(result);
        setOpen(current => current?.id === id ? { ...current, recommendation: result.status } : current);
      }
    } catch (e) {
      if (!stale()) setRecommendation({ status: { state: "request_failed" },
        items: [], total: 0, error: e.message });
    }
  }, []);

  const openAlbum = async (id, push = true) => {
    // Initial load may restore a player from history; only clear prior media when switching albums.
    if (albumRequestRef.current.id != null && albumRequestRef.current.id !== id) {
      setSelected(null); setPlaying(null); setSelection(new Set());
    }
    setCardMenuId(null);
    setDetailMenuOpen(false);
    setSelectMode(false);
    setSelAlbumMenu(false);
    setOpeningId(id);
    recommendationRequestRef.current++;
    const generation = albumRequestRef.current.generation + 1;
    albumRequestRef.current = { id, generation };
    const stale = () => generation !== albumRequestRef.current.generation;
    try {
      const details = await api(itemsUrl(id));
      if (stale()) return;
      setOpen(details);
      setOpeningId(null);
      setAlbumThreshold(details.recommendation?.min_items || 20);
      setUsesGlobalThreshold(details.recommendation_min_items == null);
      setMediaFilter("all");
      setRecommendationFilter("all");
      setSelection(new Set());
      lastSelectedKeyRef.current = null;
      setRecommendationSelection(new Set());
      setRecommendationOpen(false);
      setRecommendation({ status: null, items: [], total: 0 });
    } catch (e) {
      if (!stale()) { setOpeningId(null); toast(e.message); }
      return;
    }
    if (push) window.history.pushState(
      { view: "albums", albumId: id, fromAlbumList: !open }, "", `#albums/${id}`);
  };

  const changeAlbumSort = (value) => {
    const prevBackend = backendSortOf(albumSortRef.current);
    const nextBackend = backendSortOf(value);
    albumSortRef.current = value;       // Refetch immediately without waiting for the next render
    setAlbumSort(value);
    try { localStorage.setItem("lis.albumSort", value); } catch (e) {}
    if (open && prevBackend !== nextBackend) refreshOpenAlbum(open.id);
  };

  const changeAlbumListSort = (value) => {
    setAlbumListSort(value);
    try { localStorage.setItem("lis.albumListSort", value); } catch (e) {}
  };

  const refreshOpenAlbum = async (id = open?.id) => {
    if (!id || id !== albumRequestRef.current.id) return;
    const generation = ++albumRequestRef.current.generation;
    const stale = () => generation !== albumRequestRef.current.generation;
    try {
      const details = await api(itemsUrl(id));
      if (stale()) return;
      setOpen(details);
      setAlbumThreshold(details.recommendation?.min_items || 20);
      setUsesGlobalThreshold(details.recommendation_min_items == null);
      if (recommendationOpen) await loadRecommendations(id, recommendationFilter);
      await loadAlbums();
    } catch (e) { if (!stale()) toast(e.message); }
  };

  useEffect(() => {
    if (open?.id && recommendationOpen) {
      setRecommendationSelection(new Set());
      loadRecommendations(open.id, recommendationFilter);
    } else {
      setRecommendation({ status: null, items: [], total: 0 });
    }
    return () => { recommendationRequestRef.current++; };
  }, [recommendationFilter, recommendationOpen, open?.id, loadRecommendations]);

  useMediaRestored(() => open ? refreshOpenAlbum(open.id) : loadAlbums());
  useEffect(() => {
    if (!open?.id || !recommendationOpen) return;
    if (!["queued", "running"].includes(recommendation.status?.state)) return;
    const timer = setTimeout(() => loadRecommendations(open.id, recommendationFilter, { background: true }), 1800);
    return () => clearTimeout(timer);
  }, [open?.id, recommendationOpen, recommendationFilter, recommendation.status, loadRecommendations]);

  useEffect(() => {
    if (!openAlbumRequest) return;
    if (openAlbumRequest.id == null) closeAlbum();
    else openAlbum(openAlbumRequest.id, false);    // App already pushed the history entry
    onOpenAlbumHandled && onOpenAlbumHandled();
  }, [openAlbumRequest]);   // eslint-disable-line

  useEffect(() => {
    const current = window.history.state || {};
    const routeAlbum = state => {
      const match = /^#albums\/(\d+)$/.exec(window.location.hash);
      return match ? Number(match[1]) : state.view === "albums" ? state.albumId : null;
    };
    const id = routeAlbum(current);
    if (id && !openAlbumRequest) {
      openAlbum(id, false);
      // When returning from similarity search, AlbumsView remounts and must reopen the photo itself.
      if (current.albumSelected != null) setSelected(current.albumSelected);
    }
    const onPop = () => {
      const state = window.history.state || {};
      const id = routeAlbum(state);
      if (id) {
        openAlbum(id, false);
        setSelected(state.albumSelected ?? null);
      } else {
        closeAlbum(); setPlaying(null); setRecommendationOpen(false);
        setRecommendation({ status: null, items: [], total: 0 });
      }
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []); // eslint-disable-line

  const createAlbum = async () => {
    const name = await window.v2Prompt({ title: "新相簿", message: "請輸入新相簿名稱：", confirmLabel: "建立" });
    if (!name || !name.trim()) return;
    try { await post("/api/collections", { name: name.trim() }); loadAlbums(); }
    catch (e) { toast(e.message); }
  };
  const deleteAlbum = async (album) => {
    setCardMenuId(null);
    setDetailMenuOpen(false);
    if (!await window.v2Confirm({ title: "刪除相簿", message: `刪除相簿「${album.name}」？只移除相簿，媒體本身不受影響。`, confirmLabel: "刪除", danger: true })) return;
    try {
      await del(`/api/collections/${album.id}`);
      loadAlbums();
      if (albumRequestRef.current.id === album.id) {
        window.history.replaceState({ view: "albums" }, "", "#albums");
        closeAlbum();
      }
    } catch (e) { toast(e.message); }
  };
  const removeFromAlbum = async (itemId, kind = "image") => {
    try {
      const body = kind === "video"
        ? { image_ids: [], video_ids: [itemId] }
        : { image_ids: [itemId], video_ids: [] };
      await post(`/api/collections/${open.id}/remove`, body);
      await refreshOpenAlbum();
    } catch (e) { toast(e.message); }
  };

  const recommendationPayload = items => items.map(item => item.type === "video"
    ? { type: "video", video_id: item.video_id, rep_ts: item.rep_ts }
    : { type: "image", id: item.id });
  const selectedRecommendations = recommendation.items.filter(
    item => recommendationSelection.has(itemKey(item)));

  const reviewRecommendations = async (action, items) => {
    if (!items.length || recommendationBusy) return;
    setRecommendationBusy(true);
    try {
      const result = await post(`/api/collections/${open.id}/recommendations/${action}`, {
        items: recommendationPayload(items),
      });
      toast(action === "accept"
        ? `已加入 ${result.added_count ?? 0} 筆推薦`
        : action === "skip" ? tr("已略過 {count} 筆；不影響偏好訓練", { count: result.count ?? 0 })
        : tr("已標記 {count} 筆不適合此相簿", { count: result.count ?? 0 }));
      setRecommendationSelection(new Set());
      await refreshOpenAlbum();
    } catch (e) { toast(e.message); }
    finally { setRecommendationBusy(false); }
  };

  // SelectCheck already stops the click from reaching the card, so this only
  // has to move the set.
  const toggleRecommendationSelection = (item) => {
    const key = itemKey(item);
    const next = new Set(recommendationSelection);
    if (next.has(key)) next.delete(key); else next.add(key);
    setRecommendationSelection(next);
  };
  const [bindRecLongPress, consumeRecLongPress] = useLongPress((item) => toggleRecommendationSelection(item));

  const selectAllRecommendations = () => {
    if (!recommendation.items.length) return;
    if (recommendationSelection.size === recommendation.items.length) {
      setRecommendationSelection(new Set());
    } else {
      setRecommendationSelection(new Set(recommendation.items.map(recommendationKey)));
    }
  };

  // The drawer overlays the album, so it takes Escape and the initial focus —
  // but only while no media modal is open on top of it.
  const recDrawerRef = useRef(null);
  useEffect(() => {
    if (recommendationOpen) recDrawerRef.current?.focus();
  }, [recommendationOpen]);
  useEffect(() => {
    if (!recommendationOpen) return;
    const onKey = (event) => {
      if (event.key !== "Escape") return;
      if (selected != null || playing != null) return;
      setRecommendationOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [recommendationOpen, selected, playing]);

  const updateRecommendationSettings = async (body) => {
    setRecommendationBusy(true);
    try {
      await patch(`/api/collections/${open.id}/recommendation-settings`, body);
      toast("推薦設定已更新");
      await refreshOpenAlbum();
    } catch (e) { toast(e.message); }
    finally { setRecommendationBusy(false); }
  };

  const saveRecommendationThreshold = () => updateRecommendationSettings(
    usesGlobalThreshold
      ? { use_global_min: true }
      : { min_items: Math.max(2, Math.min(1000, parseInt(albumThreshold, 10) || 20)) });

  const clearRecommendationFeedback = async () => {
    if (!await window.v2Confirm({ title: "清除負例紀錄", message: "清除這本相簿的所有「不適合」紀錄？清除後這些媒體可能再次被推薦。", confirmLabel: "清除", danger: true })) return;
    setRecommendationBusy(true);
    try {
      const result = await del(`/api/collections/${open.id}/recommendation-feedback`);
      toast(`已清除 ${result.count || 0} 筆負例`);
      await refreshOpenAlbum();
    } catch (e) { toast(e.message); }
    finally { setRecommendationBusy(false); }
  };

  // V2SelectionBar handles Esc-to-clear-selection globally (yielding when detail view or player is open).

  const renameAlbum = async (target = open) => {
    if (!target) return;
    setCardMenuId(null);
    setDetailMenuOpen(false);
    const albumId = target.id;
    const newName = await window.v2Prompt({ title: "相簿重新命名", message: "請輸入相簿新名稱：", defaultValue: target.name, confirmLabel: "儲存" });
    if (!newName || !newName.trim() || newName.trim() === target.name) return;
    try {
      await patch(`/api/collections/${albumId}/rename`, { name: newName.trim() });
      toast(`相簿已更名為「${newName.trim()}」`);
      setOpen(curr => curr?.id === albumId ? { ...curr, name: newName.trim() } : curr);
      loadAlbums();
    } catch (e) { toast(e.message); }
  };

  const itemKeyOf = (item) => item.type === "video" ? `video:${item.video_id}` : `image:${item.id}`;

  const visibleItems = React.useMemo(() => {
    if (!open) return [];
    const filtered = open.items.filter(item => mediaFilter === "all"
      || (mediaFilter === "video" ? item.type === "video" : item.type !== "video"));
    if (albumSort === "name_asc" || albumSort === "name_desc") {
      const dir = albumSort === "name_asc" ? 1 : -1;
      return [...filtered].sort((a, b) => dir * String(a.name || "").localeCompare(String(b.name || ""), undefined, { numeric: true, sensitivity: "base" }));
    }
    return filtered;
  }, [open, mediaFilter, albumSort]);

  const toggleItemSelection = (item, event) => {
    const key = itemKeyOf(item);
    const next = new Set(selection);
    if (event && event.shiftKey && lastSelectedKeyRef.current) {
      const keys = visibleItems.map(itemKeyOf);
      const from = keys.indexOf(lastSelectedKeyRef.current);
      const to = keys.indexOf(key);
      if (from >= 0 && to >= 0) {
        const [lo, hi] = from <= to ? [from, to] : [to, from];
        const add = !selection.has(key);
        for (let idx = lo; idx <= hi; idx++) {
          if (add) next.add(keys[idx]);
          else next.delete(keys[idx]);
        }
        setSelection(next);
        lastSelectedKeyRef.current = key;
        return;
      }
    }
    if (next.has(key)) next.delete(key);
    else next.add(key);
    setSelection(next);
    lastSelectedKeyRef.current = key;
  };
  const [bindAlbumLongPress, consumeAlbumLongPress] = useLongPress((item) => toggleItemSelection(item));

  const clearSelection = () => {
    setSelection(new Set());
    setSelAlbumMenu(false);
    setSelectMode(false);
    lastSelectedKeyRef.current = null;
  };

  const selectAllVisible = () => {
    if (selection.size === visibleItems.length) {
      setSelection(new Set());
    } else {
      const next = new Set();
      for (const item of visibleItems) next.add(itemKeyOf(item));
      setSelection(next);
    }
  };

  const selectedPayload = () => {
    const imageIds = [];
    const videoIds = [];
    if (!open) return { imageIds, videoIds };
    for (const item of open.items) {
      if (selection.has(itemKeyOf(item))) {
        if (item.type === "video") videoIds.push(item.video_id);
        else imageIds.push(item.id);
      }
    }
    return { imageIds, videoIds };
  };

  const openSelAlbumMenu = async () => {
    if (selAlbumMenu) { setSelAlbumMenu(false); return; }
    setSelAlbumMenu(true);
    const { imageIds, videoIds } = selectedPayload();
    try {
      const res = await post("/api/collections/membership", { image_ids: imageIds, video_ids: videoIds });
      const list = (res && Array.isArray(res.collections) ? res.collections : [])
        .filter(c => !open || c.id !== open.id);
      setSelTargetAlbums(list);
    } catch (e) {
      setSelTargetAlbums(albums.filter(a => !a.smart && (!open || a.id !== open.id)));
    }
  };

  const addSelectedToOtherAlbum = async (targetId, targetName) => {
    const { imageIds, videoIds } = selectedPayload();
    if (!imageIds.length && !videoIds.length) return;
    setSelAlbumMenu(false);
    try {
      const r = await post(`/api/collections/${targetId}/add`, { image_ids: imageIds, video_ids: videoIds });
      const added = r.added_count ?? r.added ?? (imageIds.length + videoIds.length);
      toast(tr("已加入 {n} 個項目到「{name}」", { n: added, name: targetName }));
      loadAlbums();
    } catch (e) { toast(e.message); }
  };

  const createAlbumFromSelection = async () => {
    setSelAlbumMenu(false);
    const name = await window.v2Prompt({ title: "新相簿", message: "請輸入新相簿名稱：", confirmLabel: "建立並加入" });
    if (!name || !name.trim()) return;
    const { imageIds, videoIds } = selectedPayload();
    try {
      const created = await post("/api/collections", { name: name.trim() });
      await post(`/api/collections/${created.id}/add`, { image_ids: imageIds, video_ids: videoIds });
      toast(tr("已建立「{name}」並加入 {n} 個項目", { name: name.trim(), n: imageIds.length + videoIds.length }));
      loadAlbums();
    } catch (e) { toast(e.message); }
  };

  const batchRemoveFromAlbum = async () => {
    if (!selection.size || !open) return;
    const count = selection.size;
    if (!await window.v2Confirm({ title: "從相簿移除", message: `確定要從「${open.name}」移除選取的 ${count} 個項目？\n（媒體本身不受影響，不會被刪除）`, confirmLabel: "移除", danger: true })) return;
    const { imageIds, videoIds } = selectedPayload();
    try {
      await post(`/api/collections/${open.id}/remove`, { image_ids: imageIds, video_ids: videoIds });
      toast(`已從相簿移除 ${count} 個項目`);
      setSelection(new Set());
      setSelectMode(false);
      await refreshOpenAlbum();
    } catch (e) { toast(e.message); }
  };

  // Album justified layout measures its own grid width (previously misplaced in Library;
  // clientWidth is in CSS px and unaffected by body zoom).
  const gridContainerRef = useRef(null);
  const [containerWidth, setContainerWidth] = useState(0);
  useEffect(() => {
    const el = gridContainerRef.current;
    if (!el) return;
    const update = () => { const w = el.clientWidth; if (w > 0) setContainerWidth(Math.floor(w)); };
    update();
    if (typeof ResizeObserver === "undefined") {
      window.addEventListener("resize", update);
      return () => window.removeEventListener("resize", update);
    }
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, [open && open.id, visibleItems.length > 0, layoutMode]);
  const densityRowHeights = { tight: 150, comfy: 200, loose: 264 };
  const targetRowHeight = (containerWidth > 0 && containerWidth < 680)
    ? Math.round((densityRowHeights[albumDensity] || 200) * 0.72)
    : (densityRowHeights[albumDensity] || 200);
  const layoutedItems = React.useMemo(() => {
    if (layoutMode !== "justified") return visibleItems;
    return layoutJustified(visibleItems, containerWidth, targetRowHeight, 8);
  }, [visibleItems, containerWidth, targetRowHeight, layoutMode]);

  const itemCardStyle = (item) => {
    if (layoutMode === "justified" && item.layoutWidth && item.layoutHeight) {
      return {
        width: `${item.layoutWidth}px`,
        height: `${item.layoutHeight}px`,
        "--ar": item.ar ? item.ar.toFixed(3) : "1.333",
      };
    }
    return cardStyle(item);
  };
  const photoCount = open ? open.items.filter(i => i.type !== "video").length : 0;
  const videoCount = open ? open.items.filter(i => i.type === "video").length : 0;
  const selectedPhotos = open ? open.items.filter(i => i.type !== "video" && selection.has(`image:${i.id}`)).length : 0;
  const selectedVideos = open ? open.items.filter(i => i.type === "video" && selection.has(`video:${i.video_id}`)).length : 0;
  const recommendationStatus = recommendation.status || open?.recommendation || {};
  const statusText = {
    disabled: "已停用",
    below_threshold: "未達門檻",
    waiting_for_index: "等待索引",
    queued: "已排隊",
    running: "訓練中",
    ready: "可用",
    stale: "模型過期",
    failed: "訓練失敗",
    untrained: "尚未訓練",
    loading: "載入推薦中",
    request_failed: "推薦載入失敗",
  }[recommendationStatus.state] || "檢查中";
  const recommendationTraining = ["queued", "running"].includes(recommendationStatus.state);
  const recommendationPaused = recommendationTraining && recommendationStatus.job?.paused;
  const recommendationCanRetrain = ["stale", "untrained", "failed"].includes(recommendationStatus.state);
  const candidateCount = recommendationStatus.candidate_count || recommendation.total || 0;
  // The trigger has to explain itself when it has no count to show, otherwise a
  // quiet button reads as "there is nothing here" rather than "not ready yet".
  const recTriggerHint = recommendationStatus.state === "below_threshold"
    ? `未達門檻：${recommendationStatus.item_count || 0} / ${recommendationStatus.min_items || albumThreshold} 筆`
    : recommendationStatus.state === "ready"
      ? `${candidateCount} 筆候選待覆核`
      : statusText;

  const openMoments = () => onOpenMoments && onOpenMoments();

  const formatMediaBreakdown = (photos, videos, total) => {
    const parts = [];
    if (photos > 0) parts.push(tr("{n} 張照片", { n: photos.toLocaleString() }));
    if (videos > 0) parts.push(tr("{n} 部影片", { n: videos.toLocaleString() }));
    if (!parts.length) return total ? tr("{n} 個項目", { n: total.toLocaleString() }) : tr("尚無項目");
    return parts.join(" · ");
  };

  if (open) {
    const openAlbumRow = albums.find(a => a.id === open.id);
    const openPinned = Boolean(open.pinned ?? openAlbumRow?.pinned);
    const heroCoverItem = open.items.find(i => i.type !== "video") || open.items[0] || null;
    const heroCoverUrl = heroCoverItem
      ? (heroCoverItem.type === "video"
        ? (heroCoverItem.rep_ts != null ? videoThumbUrl(heroCoverItem.video_id, heroCoverItem.rep_ts) : null)
        : imageThumbUrl(heroCoverItem.id, heroCoverItem))
      : null;
    const isSelecting = selection.size > 0 || selectMode;
    const selBarActions = [
      { label: tr("加到其他相簿"), icon: "album", onClick: openSelAlbumMenu },
      !open.smart ? {
        label: tr("從相簿移除（{n}）", { n: selection.size }),
        icon: "remove",
        title: `從相簿移除（${selectedPhotos} 照片 · ${selectedVideos} 影片）`,
        onClick: batchRemoveFromAlbum,
      } : null,
    ].filter(Boolean);
    const recThresholdMin = Math.max(1, recommendationStatus.min_items || albumThreshold || 20);
    const recThresholdCur = Math.min(recThresholdMin, recommendationStatus.item_count || 0);
    const recThresholdPct = Math.round((recThresholdCur / recThresholdMin) * 100);

    return html`
    <main class="main album-detail-main v2-album-detail">
      <div class="v2-album-topbar">
        <button type="button" class="btn-ghost v2-album-back" aria-label="回相簿列表" onClick=${() => {
            if (window.history.state?.fromAlbumList) window.history.back();
            else {
              window.history.replaceState({ view: "albums" }, "", "#albums");
              closeAlbum(); loadAlbums();
            }
        }}>
          <${Icon} name="chevronLeft" size=${15} />
          <span>${tr("相簿")}</span>
        </button>
        <span class="v2-album-topbar-name" title=${open.name}>${open.name}</span>
        <span class="grow"></span>
        <div class="v2-album-topbar-actions">
          ${open.smart ? null : html`
            <button type="button" class=${`rec-trigger btn-secondary ${recommendationOpen ? "active" : ""}`}
                    aria-expanded=${recommendationOpen} title=${recTriggerHint}
                    onClick=${() => setRecommendationOpen(!recommendationOpen)}>
              <${Icon} name="lucky" size=${14} />
              <span>相簿推薦</span>
              ${candidateCount
                ? html`<span class="rec-trigger-count">${candidateCount}</span>`
                : html`<span class="rec-trigger-state">${statusText}</span>`}
            </button>`}
          ${!open.smart && onUploadToAlbum ? html`
            <button type="button" class="btn-secondary v2-album-upload-btn" title=${tr("上傳照片或影片並加入這本相簿")}
                    onClick=${() => onUploadToAlbum(open.id)}>
              <${Icon} name="upload" size=${13} />
              <span>${tr("上傳")}</span>
            </button>` : null}
          <button type="button" class="btn-secondary v2-album-search-btn" title="用上方的搜尋框只搜這本相簿，結果在圖庫顯示"
                  onClick=${() => {
                    onOpenAlbumChange && onOpenAlbumChange({ id: open.id, name: open.name });
                    const el = document.getElementById("q");
                    if (el) el.focus();
                  }}>
            <${IconSearch} size=${13} />
            <span>在相簿中搜尋</span>
          </button>
          ${open.smart && onEditRule ? html`
            <button type="button" class="btn-secondary" title="在圖庫用篩選條件調整這本智慧相簿的規則"
                    onClick=${() => onEditRule({ id: open.id, name: open.name, rule: open.rule || {} })}>編輯規則</button>` : null}
          <button type="button" class=${"btn-icon btn-quiet v2-album-pin-btn" + (openPinned ? " on" : "")}
                  aria-pressed=${openPinned ? "true" : "false"}
                  title=${openPinned ? "取消釘選(從側欄移除)" : "釘選到側欄"}
                  aria-label=${openPinned ? `取消釘選 ${open.name}` : `釘選 ${open.name} 到側欄`}
                  onClick=${() => togglePin({ id: open.id, name: open.name, pinned: openPinned })}>
            <${Icon} name="pin" size=${15} />
          </button>
          <div class="v2-album-detail-more">
            <button type="button" class=${"btn-icon btn-quiet" + (detailMenuOpen ? " active" : "")}
                    aria-haspopup="menu" aria-expanded=${detailMenuOpen}
                    aria-label=${tr("更多相簿動作")} title=${tr("更多相簿動作")}
                    onClick=${() => setDetailMenuOpen(v => !v)}>
              <${Icon} name="more" size=${16} />
            </button>
            ${detailMenuOpen ? html`
              <div class="v2-album-menu" role="menu" aria-label=${tr("相簿動作")}>
                <button type="button" role="menuitem" onClick=${() => renameAlbum(open)}>
                  <span>${tr("重新命名相簿")}</span>
                </button>
                <button type="button" role="menuitem" onClick=${() => { setDetailMenuOpen(false); togglePin({ id: open.id, name: open.name, pinned: openPinned }); }}>
                  <span>${openPinned ? tr("取消釘選") : tr("釘選到側欄")}</span>
                </button>
                ${open.smart && onEditRule ? html`
                  <button type="button" role="menuitem" onClick=${() => { setDetailMenuOpen(false); onEditRule({ id: open.id, name: open.name, rule: open.rule || {} }); }}>
                    <span>${tr("編輯智慧規則")}</span>
                  </button>` : null}
                <div class="v2-album-menu-sep"></div>
                <button type="button" role="menuitem" class="danger" onClick=${() => deleteAlbum({ id: open.id, name: open.name })}>
                  <span>${tr("刪除相簿")}</span>
                </button>
              </div>` : null}
          </div>
        </div>
      </div>

      <header class="v2-album-hero">
        ${heroCoverUrl ? html`
          <div class="v2-album-hero-bg" aria-hidden="true">
            <img src=${heroCoverUrl} alt="" />
          </div>` : null}
        <div class="v2-album-hero-inner">
          <div class="v2-album-hero-eyebrow">
            <span class=${"v2-album-kind-pill" + (open.smart ? " smart" : "")}>
              ${open.smart ? tr("智慧相簿") : tr("手動相簿")}
            </span>
            ${openPinned ? html`<span class="v2-album-pinned-tag"><${Icon} name="pin" size=${11} />${tr("已釘選")}</span>` : null}
          </div>
          <div class="v2-album-hero-title-row">
            <h1>${open.name}</h1>
            <button type="button" class="album-rename-trigger" title="重新命名相簿" aria-label="重新命名相簿" onClick=${() => renameAlbum(open)}>
              <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/>
                <path d="M18.5 2.5a2.121 2.121 0 0 1 3 3L12 15l-4 1 1-4 9.5-9.5z"/>
              </svg>
            </button>
          </div>
          <div class="v2-album-hero-meta">
            <span>${formatMediaBreakdown(photoCount, videoCount, open.items.length)}</span>
            ${open.smart ? html`<span class="v2-dot">·</span><span>${tr("符合規則的新檔案會自動加入")}</span>` : null}
          </div>
          ${open.smart ? html`
            <div class=${"v2-album-hero-rule" + (open.rule_error ? " err" : "")}>
              <${Icon} name="filter" size=${13} />
              <span class="mono" title=${open.rule_error || open.rule_text}>${open.rule_error ? `規則失效：${open.rule_error}` : open.rule_text}</span>
              ${onEditRule ? html`
                <button type="button" class="btn-ghost small" onClick=${() => onEditRule({ id: open.id, name: open.name, rule: open.rule || {} })}>${tr("調整規則")}</button>` : null}
            </div>` : null}
        </div>
      </header>

      <div class="v2-album-detail-body">
        <${window.V2SelectionBar} count=${selection.size} onClear=${clearSelection}
          onSelectAll=${selectAllVisible} escBlocked=${selected != null || playing != null || selAlbumMenu}
          actions=${selBarActions} />
        ${selection.size && selAlbumMenu ? html`
          <div class="v2-selmenu" role="menu" aria-label=${tr("加到其他相簿")}>
            <span class="v2-kicker">${tr("加到其他相簿")} · ${selection.size}</span>
            <div class="v2-selmenu-list">
              ${selTargetAlbums.length ? selTargetAlbums.map(c => html`
                <button key=${c.id} type="button" role="menuitem" disabled=${Boolean(c.all_selected)}
                        onClick=${() => addSelectedToOtherAlbum(c.id, c.name)}>
                  <span class="grow">${c.name}</span>
                  <small>${c.all_selected ? tr("已全部加入") : c.matched_count ? tr("已加入 {m}/{t}", { m: c.matched_count, t: c.total_selected }) : ""}</small>
                </button>`) : html`<span class="v2-fnote dim" style=${{ padding: "6px 8px" }}>${tr("沒有其他手動相簿")}</span>`}
            </div>
            <button type="button" class="btn-secondary small" onClick=${createAlbumFromSelection}>＋ ${tr("建立新相簿")}</button>
          </div>` : null}

        ${open.smart && (open.truncated || (open.warnings || []).length) ? html`
          <div class="notice warn" style=${{ marginBottom: 14 }}>
            ${open.truncated ? `符合規則的有 ${open.total.toLocaleString()} 個，這裡只列出前 ${open.items.length.toLocaleString()} 個。` : ""}
            ${(open.warnings || []).join(" ")}
          </div>` : null}

        <div class="v2-album-controls">
          <div class="v2-album-controls-left">
            <div class="segmented" role="group" aria-label=${tr("媒體類型篩選")}>
              <button type="button" class=${mediaFilter === "all" ? "active" : ""} onClick=${() => setMediaFilter("all")}>
                <span>全部</span><small class="v2-tab-n">${open.items.length}</small>
              </button>
              <button type="button" class=${mediaFilter === "photo" ? "active" : ""} onClick=${() => setMediaFilter("photo")}>
                <span>照片</span><small class="v2-tab-n">${photoCount}</small>
              </button>
              <button type="button" class=${mediaFilter === "video" ? "active" : ""} onClick=${() => setMediaFilter("video")}>
                <span>影片</span><small class="v2-tab-n">${videoCount}</small>
              </button>
            </div>
            ${visibleItems.length ? html`
              <button type="button" class=${"btn-ghost small v2-album-sel-toggle" + (isSelecting ? " active" : "")}
                      aria-pressed=${isSelecting}
                      onClick=${() => {
                        if (isSelecting) clearSelection();
                        else setSelectMode(true);
                      }}>
                <${Icon} name="check" size=${13} />
                <span>${isSelecting ? tr("完成選取") : tr("選取")}</span>
              </button>` : null}
            ${selectMode && selection.size === 0 ? html`
              <span class="v2-album-sel-hint">${tr("點選項目選取 · 按住 Shift 可連選")}</span>` : null}
          </div>
          <div class="album-toolbar-right">
            <select aria-label="排序" class="v2-sort" value=${albumSort}
                    title="裸露程度依 NudeNet 的判定：全裸 › 有露點 › 內衣 › 無露點；還沒判定的排最後"
                    onChange=${(e) => changeAlbumSort(e.target.value)}>
              <option value="added">${open.smart ? "拍攝時間" : "加入時間"}</option>
              <option value="name_asc">${tr("檔名（A→Z）")}</option>
              <option value="name_desc">${tr("檔名（Z→A）")}</option>
              <option value="nudity_desc">裸露程度（高→低）</option>
              <option value="nudity_asc">裸露程度（低→高）</option>
            </select>
            <div class="v2-album-density" role="group" aria-label=${tr("縮圖大小")}>
              ${[["tight", tr("密")], ["comfy", tr("中")], ["loose", tr("疏")]].map(([k, lbl]) => html`
                <button key=${k} type="button" class=${albumDensity === k ? "active" : ""}
                        aria-pressed=${albumDensity === k}
                        title=${tr("縮圖大小：{size}", { size: lbl })}
                        onClick=${() => updateAlbumDensity(k)}>${lbl}</button>`)}
            </div>
            <div class="album-view-switcher" role="group" aria-label="排版模式">
              <button type="button" class=${`album-view-btn ${layoutMode === "justified" ? "active" : ""}`}
                      title="自適應長寬比（流式排版）"
                      onClick=${() => updateLayoutMode("justified")}>
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><rect x="3" y="4" width="11" height="7" rx="1.5"/><rect x="16" y="4" width="5" height="7" rx="1.5"/><rect x="3" y="13" width="6" height="7" rx="1.5"/><rect x="11" y="13" width="10" height="7" rx="1.5"/></svg>
                <span>自適應</span>
              </button>
              <button type="button" class=${`album-view-btn ${layoutMode === "grid" ? "active" : ""}`}
                      title="正方形格線排版"
                      onClick=${() => updateLayoutMode("grid")}>
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></svg>
                <span>方格</span>
              </button>
            </div>
          </div>
        </div>

        ${!visibleItems.length ? html`
          <div class="empty"><div class="empty-inner">
            <span class="empty-icon"><${Icon} name="albums" size=${30} /></span>
            <h3>${open.items.length ? "這個檢視沒有媒體" : open.smart ? "目前沒有符合規則的媒體" : "這本相簿還是空的"}</h3>
            <p>${open.items.length ? "切換成全部、照片或影片查看其他內容。"
              : open.smart ? "之後新增或新索引的檔案符合規則時，會自動出現在這裡。"
              : "從圖庫或影片播放器把內容加入這本相簿。"}</p>
            <div class="row">
              ${open.items.length ? html`
                <button type="button" class="btn-secondary" onClick=${() => setMediaFilter("all")}>${tr("顯示全部")}</button>`
              : open.smart && onEditRule ? html`
                <button type="button" class="btn-secondary" onClick=${() => onEditRule({ id: open.id, name: open.name, rule: open.rule || {} })}>${tr("調整規則")}</button>`
              : onGo ? html`
                <button type="button" class="btn-primary" onClick=${() => onGo("library")}>${tr("前往圖庫挑選")}</button>` : null}
            </div>
          </div></div>`
        : html`<div ref=${gridContainerRef} class=${`${layoutMode === "justified" ? "media-flow-justified" : "grid media-grid"} dens-${albumDensity} album-current-grid ${isSelecting ? "is-selecting" : ""}`}>
            ${layoutedItems.map(item => {
              if (item.type === "video") {
                const key = `video:${item.video_id}`;
                const checked = selection.has(key);
                const activateVideo = (e) => {
                  if (consumeAlbumLongPress()) return;
                  if (e.ctrlKey || e.metaKey || e.shiftKey || isSelecting) {
                    toggleItemSelection(item, e);
                    return;
                  }
                  setPlaying(item);
                };
                return html`
                  <div class=${`card card-video ${checked ? "selected" : ""}`}
                       key=${key} style=${itemCardStyle(item)}
                       role="button" tabIndex="0" aria-label=${`播放 ${item.name}`}
                       ...${bindAlbumLongPress(item)}
                       onClick=${activateVideo}
                       onKeyDown=${(e) => {
                         if (e.key === "Enter" || e.key === " ") { e.preventDefault(); activateVideo(e); }
                       }}>
                    ${item.rep_ts != null
                      ? html`<${VideoPeek} video=${item} ts=${item.rep_ts} alt=${item.name} />`
                      : html`<div class="media-placeholder"><${Icon} name="play" size=${24} /></div>`}
                    <span class="video-duration-pill" title="影片長度">
                      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5v14l11-7z"/></svg>
                      <span>${fmtTime(item.duration)}</span>
                    </span>
                    <${SelectCheck} checked=${checked} label=${`選取 ${item.name}`}
                                    onToggle=${(e) => toggleItemSelection(item, e)} />
                    ${!isSelecting && !open.smart ? html`
                      <button type="button" class="card-remove" aria-label=${`從相簿移除 ${item.name}`} title="從相簿移除（影片不刪除）"
                              onClick=${(event) => { event.stopPropagation(); removeFromAlbum(item.video_id, "video"); }}>
                        <${Icon} name="close" size=${12} />
                      </button>
                    ` : null}
                    <div class="meta"><span class="name" title=${item.name}>${item.name}</span></div>
                  </div>`;
              } else {
                const key = `image:${item.id}`;
                const checked = selection.has(key);
                return html`
                  <div class=${`card ${checked ? "selected" : ""}`}
                       key=${key} style=${itemCardStyle(item)}
                       ...${bindAlbumLongPress(item)}
                       onClick=${(e) => {
                         if (consumeAlbumLongPress()) return;
                         if (e.ctrlKey || e.metaKey || e.shiftKey || isSelecting) { toggleItemSelection(item, e); return; }
                         e.currentTarget.querySelector(".card-open").focus({ preventScroll: true });
                         setSelected(item.id);
                       }}>
                    <button type="button" class="card-open" aria-label=${`開啟 ${item.name}`}>
                      <img src=${imageThumbUrl(item.id, item)} loading="lazy" alt=${item.name} />
                    </button>
                    <${SelectCheck} checked=${checked} label=${`選取 ${item.name}`}
                                    onToggle=${(e) => toggleItemSelection(item, e)} />
                    ${!isSelecting && !open.smart ? html`
                      <button type="button" class="card-remove" aria-label=${`從相簿移除 ${item.name}`} title="從相簿移除（照片不刪除）"
                              onClick=${(event) => { event.stopPropagation(); removeFromAlbum(item.id, "image"); }}>
                        <${Icon} name="close" size=${12} />
                      </button>
                    ` : null}
                    <div class="meta"><span class="name" title=${item.name}>${item.name}</span></div>
                  </div>`;
              }
            })}
          </div>`}
      </div>

      ${!recommendationOpen ? null : html`
        <div class="drawer-scrim" onClick=${() => setRecommendationOpen(false)}></div>
        <aside class="drawer rec-drawer" role="dialog" aria-label="相簿推薦"
               tabindex="-1" ref=${recDrawerRef}>
          <header class="drawer-head">
            <div>
              <div class="page-context">相簿推薦</div>
              <h2>可能適合「${open.name}」</h2>
            </div>
            <button type="button" class="drawer-close" aria-label="關閉推薦"
                    onClick=${() => setRecommendationOpen(false)}>✕</button>
          </header>

          <div class="drawer-toolbar">
            <span class=${`badge recommendation-state state-${recommendationStatus.state || "loading"}`}>${statusText}</span>
            <span class="mutetext">${recommendation.total || 0} 筆等待覆核</span>
            <div class="drawer-toolbar-right">
              ${recommendation.items.length ? html`
                <button type="button" class="btn-ghost small" onClick=${selectAllRecommendations}>
                  ${recommendationSelection.size === recommendation.items.length ? tr("取消全選") : tr("全選")}
                </button>
                <div class="v2-rec-cols" role="group" aria-label=${tr("推薦欄數")}>
                  <button type="button" class=${recColumns === 1 ? "active" : ""} title=${tr("單欄詳覽")}
                          aria-label=${tr("單欄詳覽")} onClick=${() => updateRecColumns(1)}>1</button>
                  <button type="button" class=${recColumns === 2 ? "active" : ""} title=${tr("雙欄快審")}
                          aria-label=${tr("雙欄快審")} onClick=${() => updateRecColumns(2)}>2</button>
                </div>` : null}
              <div class="segmented">
                <button type="button" class=${recommendationFilter === "all" ? "active" : ""} onClick=${() => setRecommendationFilter("all")}>全部</button>
                <button type="button" class=${recommendationFilter === "photo" ? "active" : ""} onClick=${() => setRecommendationFilter("photo")}>照片</button>
                <button type="button" class=${recommendationFilter === "video" ? "active" : ""} onClick=${() => setRecommendationFilter("video")}>影片</button>
              </div>
            </div>
          </div>

          ${recommendationSelection.size ? html`
            <div class="drawer-batchbar">
              <strong>已選 ${recommendationSelection.size} 筆</strong>
              <span class="mutetext">${tr("略過不影響訓練；不適合會影響此相簿的推薦")}</span>
              <div class="drawer-batchbar-btns">
                <button type="button" disabled=${recommendationBusy} class="primary small" onClick=${() => reviewRecommendations("accept", selectedRecommendations)}>批次加入</button>
                <button type="button" disabled=${recommendationBusy} class="small" onClick=${() => reviewRecommendations("skip", selectedRecommendations)}>${tr("批次略過")}</button>
                <button type="button" disabled=${recommendationBusy} class="small danger-quiet" onClick=${() => reviewRecommendations("dismiss", selectedRecommendations)}>${tr("批次不適合此相簿")}</button>
                <button type="button" class="small btn-ghost" onClick=${() => setRecommendationSelection(new Set())}>清除選取</button>
              </div>
            </div>` : null}

          <div class="drawer-body">
            ${recommendation.error ? html`
              <div class="notice err" role="alert">
                <strong>推薦載入失敗</strong><p>${recommendation.error}</p>
                <button type="button" class="small" onClick=${() => loadRecommendations(open.id, recommendationFilter)}>重試推薦</button>
              </div>` : null}
            ${recommendationStatus.state === "ready" ? html`
              <p class="mutetext rec-lead">${recommendationStatus.ranking_mode === "positive_neighbors"
                ? tr("依收藏內容找相似項目。略過不影響喜好。")
                : "依收藏範例與「不適合」回饋排序；略過不影響偏好。"}</p>` : null}
            ${recommendationStatus.state === "below_threshold" ? html`
              <div class="rec-threshold-card">
                <div class="rec-threshold-head">
                  <span>${tr("正在累積訓練樣本")}</span>
                  <strong class="mono">${recThresholdCur} / ${recThresholdMin}</strong>
                </div>
                <div class="rec-threshold-bar" role="progressbar" aria-valuenow=${recThresholdCur} aria-valuemin="0" aria-valuemax=${recThresholdMin}>
                  <i style=${{ width: `${recThresholdPct}%` }}></i>
                </div>
                <p class="mutetext">再加入 ${Math.max(0, recThresholdMin - recThresholdCur)} 筆可索引媒體後會自動訓練。</p>
              </div>` : null}
            ${recommendationStatus.state === "waiting_for_index" ? html`
              <div class="notice warn">相簿已達門檻，但目前 CLIP 空間的可用照片向量或影片幀仍不足；索引完成後會自動訓練。</div>` : null}
            ${recommendationStatus.state === "failed" ? html`
              <div class="notice err" role="alert">${recommendationStatus.job?.error || "模型訓練未完成。"}</div>` : null}
            ${recommendationPaused ? html`
              <div class="notice warn">分類工作佇列已暫停。恢復後會繼續訓練。</div>` : recommendationTraining ? html`
              <div class="recommendation-progress"><i></i><span>${statusText}，完成後會自動刷新候選。</span></div>` : null}

            ${recommendation.error ? null : recommendationStatus.state !== "ready" ? html`
              <div class="empty recommendation-empty"><div class="empty-icon">✦</div><strong>${statusText}</strong>
                ${recommendationCanRetrain ? html`
                  <button type="button" class="small" onClick=${() => loadRecommendations(open.id, recommendationFilter, { retrain: true })}>${recommendationStatus.state === "untrained" ? "訓練推薦模型" : "重訓推薦模型"}</button>`
                  : recommendationStatus.state === "loading" ? html`<span>正在取得目前篩選的候選。</span>` : null}
              </div>`
            : !recommendation.items.length ? html`
              <div class="empty recommendation-empty"><div class="empty-icon">✓</div><strong>目前沒有待覆核推薦</strong><span>新媒體完成索引或模型重訓後，這裡會自動更新。</span></div>`
            : html`<div class=${"rec-list" + (recColumns === 2 ? " cols-2" : "") + (recommendationSelection.size ? " is-selecting" : "")}>
                ${recommendation.items.map(item => {
                  const key = itemKey(item);
                  const checked = recommendationSelection.has(key);
                  return html`
                    <div class=${`card rec-candidate ${checked ? "selected" : ""}`} key=${key} style=${cardStyle(item)}
                         ...${bindRecLongPress(item)}>
                      <button type="button" class="card-open"
                              aria-label=${item.type === "video" ? `播放 ${item.name}` : `開啟 ${item.name}`}
                              onClick=${() => {
                                if (consumeRecLongPress()) return;
                                if (recommendationSelection.size) { toggleRecommendationSelection(item); return; }
                                item.type === "video" ? setPlaying(item) : setSelected(item.id);
                              }}>
                        ${item.type === "video"
                          ? html`<${VideoThumbnail} videoId=${item.video_id} ts=${item.rep_ts} alt=${item.name} />`
                          : html`<img src=${imageThumbUrl(item.id, item)} loading="lazy" alt=${item.name} />`}
                      </button>
                      <${SelectCheck} checked=${checked} label=${`選取 ${item.name}`}
                                      onToggle=${() => toggleRecommendationSelection(item)} />
                      <div class="card-badges">
                        <span class="media-type-badge">${item.type === "video" ? `影片 · ${fmtTime(item.rep_ts)}` : "照片"}</span>
                        <span class="rec-score" title=${tr("用於排序，並非喜好機率")}>${tr("排序 {score}", { score: Number(item.score).toFixed(3) })}</span>
                      </div>
                      <div class="meta"><span class="name" title=${item.name}>${item.name}</span></div>
                      ${item.type === "video" && item.segments?.length ? html`
                        <div class="recommendation-segments">命中片段：${item.segments.slice(0, 3).map(segment => fmtTime(segment.rep_ts ?? segment.start)).join("、")}</div>` : null}
                      <div class="recommendation-actions">
                        <button type="button" class="small primary" disabled=${recommendationBusy}
                                onClick=${() => reviewRecommendations("accept", [item])}>${recColumns === 2 ? tr("加入") : tr("加入相簿")}</button>
                        <button type="button" class="small" disabled=${recommendationBusy}
                                title=${tr("暫時移出此相簿的候選，可還原，不影響訓練")}
                                onClick=${() => reviewRecommendations("skip", [item])}>${tr("略過")}</button>
                        <button type="button" class="small danger-quiet" disabled=${recommendationBusy}
                                title=${tr("不適合此相簿")}
                                onClick=${() => reviewRecommendations("dismiss", [item])}>${recColumns === 2 ? tr("不適合") : tr("不適合此相簿")}</button>
                      </div>
                    </div>`;
                })}
              </div>`}
          </div>

          <div class="drawer-footer">
            ${window.AlbumRecommendationSkips ? html`<${window.AlbumRecommendationSkips}
              collectionId=${open.id} revision=${recommendationStatus.skipped_count}
              onChanged=${refreshOpenAlbum} toast=${toast} />` : null}
            <details class="drawer-advanced">
              <summary>推薦設定與統計</summary>
              <div class="recommendation-metrics">
                <span><b>${recommendationStatus.item_count || 0}</b> / ${recommendationStatus.min_items || albumThreshold} 筆門檻</span>
                <span><b>${recommendationStatus.usable_count || 0}</b> 筆已有目前 CLIP 索引</span>
                <span><b>${candidateCount}</b> 筆候選</span>
              </div>
              <p class="mutetext">照片各算一筆；影片以最符合主題的少量片段訓練與排序，不會用整支影片平均分數。</p>
              <div class="recommendation-settings">
                <label><input type="checkbox" checked=${Boolean(recommendationStatus.enabled)} disabled=${recommendationBusy}
                              onChange=${(event) => updateRecommendationSettings({ enabled: event.target.checked })} /> 啟用自動推薦</label>
                <label><input type="checkbox" checked=${usesGlobalThreshold} disabled=${recommendationBusy}
                              onChange=${(event) => setUsesGlobalThreshold(event.target.checked)} /> 使用全域門檻</label>
                <label>啟動門檻
                  <input type="number" min="2" max="1000" value=${albumThreshold}
                         disabled=${usesGlobalThreshold || recommendationBusy}
                         onInput=${(event) => setAlbumThreshold(event.target.value)} />
                </label>
                <button type="button" class="small" disabled=${recommendationBusy} onClick=${saveRecommendationThreshold}>儲存門檻</button>
                <button type="button" class="small danger-quiet" disabled=${recommendationBusy} onClick=${clearRecommendationFeedback}>清除「不適合」紀錄</button>
                ${recommendationStatus.skipped_count ? html`<button type="button" class="small" disabled=${recommendationBusy}
                  onClick=${async () => {
                    setRecommendationBusy(true);
                    try {
                      await del(`/api/collections/${open.id}/recommendation-skips`);
                      toast("已恢復略過的候選，推薦更新後會重新顯示");
                      await refreshOpenAlbum();
                    } catch (e) { toast(e.message); }
                    finally { setRecommendationBusy(false); }
                  }}>恢復略過的 ${recommendationStatus.skipped_count} 筆</button>` : null}
              </div>
            </details>
          </div>
        </aside>`}

      ${selected != null ? html`
        <${DetailModal} imageId=${selected} tags=${tags} toast=${toast} viewSource="album"
          items=${visibleItems}
          onStep=${visibleItems.length > 1
            && visibleItems.some(x => x.type !== "video" && Number(x.id) === Number(selected)) ? (delta) => {
              const at = visibleItems.findIndex(x => x.type !== "video" && Number(x.id) === Number(selected));
              if (at < 0) return;
              const next = visibleItems[(at + delta + visibleItems.length) % visibleItems.length];
              if (!next) return;
              if (next.type === "video") { setSelected(null); setPlaying(next); }
              else { setPlaying(null); setSelected(next.id); }
            } : null}
          onPlayVideo=${(it) => { setSelected(null); setPlaying({ ...it, startTs: it.rep_ts ?? 0 }); }}
          onClose=${() => setSelected(null)}
          onPoseDebug=${onPoseDebug}
          onClothingDebug=${onClothingDebug}
          onSimilar=${(id, space) => {
            // As in Library: save the active photo back into the current history entry
            // so Back restores the album together with this photo.
            try {
              window.history.replaceState(
                { ...(window.history.state || {}), view: "albums", playerReturn: null,
                  albumId: open && open.id, albumSelected: id }, "", window.location.href);
            } catch (e) {}
            onSimilarSearch && onSimilarSearch(id, space);
          }}
          onTrashed=${(id) => setOpen(current => current && ({ ...current, items: current.items.filter(item => item.type === "video" || item.id !== id) }))} />` : null}
      ${playing != null ? html`
        <${VideoPlayerModal} video=${playing} tags=${tags} startTs=${playing.rep_ts || 0} viewSource="album"
          items=${visibleItems}
          onStep=${visibleItems.length > 1
            && visibleItems.some(x => x.type === "video" && Number(x.video_id) === Number(playing.video_id ?? playing.id)) ? (delta) => {
              const vid = playing.video_id ?? playing.id;
              const at = visibleItems.findIndex(x => x.type === "video" && Number(x.video_id) === Number(vid));
              if (at < 0) return;
              const next = visibleItems[(at + delta + visibleItems.length) % visibleItems.length];
              if (!next) return;
              if (next.type === "video") { setSelected(null); setPlaying(next); }
              else { setPlaying(null); setSelected(next.id); }
            } : null}
          onOpenMedia=${(it) => {
            if (it.type === "video") { setSelected(null); setPlaying({ ...it, startTs: it.rep_ts ?? 0 }); }
            else { setPlaying(null); setSelected(it.id); }
          }}
          onTrashed=${(id) => setOpen(current => current && ({ ...current, items: current.items.filter(item => item.video_id !== id) }))}
          onClose=${() => setPlaying(null)} toast=${toast} onSimilarFrame=${onSimilarFrame} />` : null}
    </main>`;
  }

  const totalItems = albums.reduce((n, a) => n + (a.count || 0), 0);
  const manualCount = albums.filter(a => !a.smart).length;
  const smartCount = albums.filter(a => a.smart).length;

  const sortAlbumList = (list) => {
    const arr = [...list];
    if (albumListSort === "count_desc") {
      arr.sort((a, b) => (b.count || 0) - (a.count || 0) || String(a.name).localeCompare(String(b.name), undefined, { numeric: true }));
    } else if (albumListSort === "count_asc") {
      arr.sort((a, b) => (a.count || 0) - (b.count || 0) || String(a.name).localeCompare(String(b.name), undefined, { numeric: true }));
    } else {
      arr.sort((a, b) => String(a.name).localeCompare(String(b.name), undefined, { numeric: true }));
    }
    return arr;
  };

  const queryNorm = albumQuery.trim().toLowerCase();
  const filteredAlbums = sortAlbumList(
    albums.filter(a => {
      if (albKind === "smart" && !a.smart) return false;
      if (albKind === "manual" && a.smart) return false;
      if (queryNorm) {
        const hay = `${a.name || ""} ${a.rule_text || ""}`.toLowerCase();
        if (!hay.includes(queryNorm)) return false;
      }
      return true;
    })
  );

  // Adaptive 0/1/2/3+ cover collage, single pin button + overflow menu, clean counts, and rule truncation.
  const albumCard = (album) => {
    const covers = (album.covers || []).slice(0, 3);
    const coverLayout = covers.length === 0 ? "c-0" : covers.length === 1 ? "c-1" : covers.length === 2 ? "c-2" : "c-3";
    const menuOpen = cardMenuId === album.id;
    const isOpening = openingId === album.id;
    return html`
    <article key=${album.id} class=${"v2-album" + (album.pinned ? " pinned" : "") + (menuOpen ? " menu-open" : "") + (isOpening ? " is-opening" : "")}>
      <button type="button" class=${`v2-album-collage ${coverLayout}`} aria-label=${`打開相簿 ${album.name}`}
              onClick=${() => openAlbum(album.id)}>
        ${covers.length === 0 ? html`
          <span class="v2-album-empty-state" aria-hidden="true">
            <${Icon} name="albums" size=${24} />
          </span>`
        : covers.map((c, i) => html`
          <span key=${i} class="v2-album-tile">
            ${c.type === "video"
              ? html`<${VideoThumbnail} videoId=${c.video_id} ts=${c.ts} alt="" />
                <span class="album-cover-video-tag" title="影片"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5v14l11-7z"/></svg></span>`
              : html`<img src=${imageThumbUrl(c.id)} loading="lazy" alt="" />`}
          </span>`)}
        ${album.smart ? html`
          <span class=${"v2-album-cover-badge" + (album.rule_error ? " err" : "")}>
            <${Icon} name="filter" size=${10} />
            <span>${album.rule_error ? tr("規則失效") : tr("智慧")}</span>
          </span>` : null}
        ${album.count > 0 ? html`
          <span class="v2-album-cover-count">${album.count.toLocaleString()}</span>` : null}
      </button>
      <div class="v2-album-body">
        <div class="v2-album-namerow">
          <button type="button" class="v2-album-name" title=${album.name} onClick=${() => openAlbum(album.id)}>${album.name}</button>
          ${album.name === "收藏" ? html`<span class="badge trained">收藏</span>` : null}
          <button type="button" class=${"v2-album-pin" + (album.pinned ? " on" : "")}
                  aria-pressed=${album.pinned ? "true" : "false"}
                  title=${album.pinned ? "取消釘選(從側欄移除)" : "釘選到側欄"}
                  aria-label=${album.pinned ? `取消釘選 ${album.name}` : `釘選 ${album.name} 到側欄`}
                  onClick=${() => togglePin(album)}><${Icon} name="pin" size=${13} /></button>
          <div class="v2-album-more-wrap">
            <button type="button" class=${"v2-album-more" + (menuOpen ? " on" : "")}
                    aria-haspopup="menu" aria-expanded=${menuOpen}
                    aria-label=${tr("更多動作：{name}", { name: album.name })}
                    title=${tr("更多動作")}
                    onClick=${(e) => { e.stopPropagation(); setCardMenuId(menuOpen ? null : album.id); }}>
              <${Icon} name="more" size=${14} />
            </button>
            ${menuOpen ? html`
              <div class="v2-album-menu" role="menu" aria-label=${tr("相簿動作")}>
                <button type="button" role="menuitem" onClick=${() => renameAlbum(album)}>
                  <span>${tr("重新命名")}</span>
                </button>
                <button type="button" role="menuitem" onClick=${() => { setCardMenuId(null); togglePin(album); }}>
                  <span>${album.pinned ? tr("取消釘選") : tr("釘選到側欄")}</span>
                </button>
                ${album.smart && onEditRule ? html`
                  <button type="button" role="menuitem" onClick=${() => { setCardMenuId(null); onEditRule({ id: album.id, name: album.name, rule: album.rule || {} }); }}>
                    <span>${tr("編輯智慧規則")}</span>
                  </button>` : null}
                <div class="v2-album-menu-sep"></div>
                <button type="button" role="menuitem" class="danger" onClick=${() => deleteAlbum(album)}>
                  <span>${tr("刪除相簿")}</span>
                </button>
              </div>` : null}
          </div>
        </div>
        ${album.smart ? html`
          <span class="v2-album-meta">${tr("{n} 個項目", { n: (album.count || 0).toLocaleString() })} · ${tr("自動更新")}</span>
          <span class=${"v2-album-rule mono" + (album.rule_error ? " err" : "")} title=${album.rule_error || album.rule_text}>
            ${album.rule_error ? `規則失效：${album.rule_error}` : album.rule_text}
          </span>` : html`
          <span class="v2-album-meta">${formatMediaBreakdown(album.image_count || 0, album.video_count || 0, album.count || 0)}</span>`}
      </div>
    </article>`;
  };

  const showMomentsBanner = Boolean(onOpenMoments) && albKind !== "smart"
    && (!queryNorm || "時刻收藏影片".includes(queryNorm) || "moments".includes(queryNorm));
  const momentsStrip = showMomentsBanner ? html`
    <button type="button" class="v2-moments-banner" onClick=${openMoments}>
      <div class="v2-moments-banner-thumbs" aria-hidden="true">
        ${[0, 1, 2].map(i => {
          const m = momentSummary.items[i];
          return m && !m.stale
            ? html`<span key=${i} class="v2-moments-banner-thumb"><img src=${`/api/videos/${m.video_id}/moment-thumb/${m.ts_ms}`} loading="lazy" alt="" /></span>`
            : html`<span key=${i} class="v2-moments-banner-thumb empty"><${Icon} name="moment" size=${14} /></span>`;
        })}
      </div>
      <div class="v2-moments-banner-copy">
        <div class="v2-moments-banner-title">
          <strong>時刻收藏</strong>
          <span class="badge-moments">影片時刻</span>
        </div>
        <span class="v2-moments-banner-meta" role="status">${momentSummary.total == null
          ? "正在載入時刻…" : `${momentSummary.total.toLocaleString()} 個時刻 · 在影片播放器按「收藏這一刻」加入`}</span>
      </div>
      <span class="v2-moments-banner-go" aria-hidden="true"><${Icon} name="chevronRight" size=${16} /></span>
    </button>` : null;

  const albumGroups = [
    { k: "pinned", title: "釘選", note: "釘選的相簿也會出現在左側導覽", items: filteredAlbums.filter(a => a.pinned) },
    { k: "all", title: "全部相簿", note: "", items: filteredAlbums.filter(a => !a.pinned) },
  ].filter(g => g.items.length);

  return html`
    <main class="main albums-main v2-albums">
      <div class="v2-albums-wrap">
        <div class="v2-albums-head">
          <div class="v2-albums-head-info">
            <span class="v2-albums-sum">
              <b>${albums.length}</b> ${tr("本相簿")} · <b>${totalItems.toLocaleString()}</b> ${tr("個項目")}
            </span>
          </div>
          <div class="v2-albums-head-tools">
            ${albums.length >= 3 ? html`
              <div class="v2-albums-filter">
                <${IconSearch} size=${13} />
                <input type="search" value=${albumQuery} aria-label=${tr("篩選相簿")}
                       placeholder=${tr("篩選相簿名稱或規則…")}
                       onInput=${(e) => setAlbumQuery(e.target.value)} />
                ${albumQuery ? html`
                  <button type="button" class="v2-albums-filter-clear" aria-label=${tr("清除篩選")}
                          onClick=${() => setAlbumQuery("")}>
                    <${Icon} name="close" size=${11} />
                  </button>` : null}
              </div>` : null}
            ${smartCount ? html`
              <div class="segmented" role="group" aria-label="相簿種類">
                ${[["all", "全部", albums.length], ["manual", "手動", manualCount], ["smart", "智慧", smartCount]].map(([k, label, cnt]) => html`
                  <button key=${k} type="button" class=${albKind === k ? "active" : ""} aria-pressed=${albKind === k}
                          onClick=${() => setAlbKind(k)}>
                    <span>${label}</span><small class="v2-tab-n">${cnt}</small>
                  </button>`)}
              </div>` : null}
            ${albums.length >= 2 ? html`
              <select aria-label=${tr("相簿排序")} class="v2-sort" value=${albumListSort}
                      onChange=${(e) => changeAlbumListSort(e.target.value)}>
                <option value="name">${tr("名稱（A→Z）")}</option>
                <option value="count_desc">${tr("項目最多")}</option>
                <option value="count_asc">${tr("項目最少")}</option>
              </select>` : null}
            <button type="button" class="btn-primary v2-albums-new-btn" onClick=${createAlbum}>
              <${Icon} name="plus" size=${14} />
              <span>新增相簿</span>
            </button>
          </div>
        </div>

        ${momentsStrip}

        ${!albumsLoaded ? html`
          <div class="v2-album-grid" aria-busy="true" aria-label=${tr("正在載入相簿")}>
            ${[0, 1, 2, 3, 4, 5].map(i => html`
              <div key=${i} class="v2-album v2-album-skel">
                <div class="skeleton-media v2-album-skel-cover"></div>
                <div class="v2-album-body">
                  <div class="skeleton-line"></div>
                  <div class="skeleton-line short"></div>
                </div>
              </div>`)}
          </div>`
        : !albums.length ? html`
          <div class="empty">
            <div class="empty-inner">
              <span class="empty-icon"><${Icon} name="albums" size=${30} /></span>
              <h3>還沒有相簿</h3>
              <p>建立一本相簿，或從照片詳情與影片播放器加入收藏。</p>
              <div class="row"><button type="button" class="btn-primary" onClick=${createAlbum}>建立第一本相簿</button></div>
            </div>
          </div>`
        : !albumGroups.length ? html`
          <div class="empty">
            <div class="empty-inner">
              <span class="empty-icon"><${IconSearch} size=${26} /></span>
              <h3>${tr("找不到符合條件的相簿")}</h3>
              <p>${tr("試著清除篩選關鍵字，或切換相簿類型。")}</p>
              <div class="row">
                <button type="button" class="btn-secondary" onClick=${() => { setAlbumQuery(""); setAlbKind("all"); }}>${tr("重設篩選")}</button>
              </div>
            </div>
          </div>`
        : albumGroups.map(g => html`
          <section key=${g.k} class="v2-album-sec">
            <div class="v2-album-sec-head">
              <h2>${g.title}</h2>
              <span class="v2-album-sec-count">${g.items.length}</span>
              ${g.note ? html`<span class="v2-album-sec-note">${g.note}</span>` : null}
            </div>
            <div class="v2-album-grid">${g.items.map(albumCard)}</div>
          </section>`)}
      </div>
    </main>`;
}

function readPoseDebugId() {
  const hash = window.location.hash.replace(/^#/, "");
  const match = hash.match(/^pose-debug\/(\d+)$/);
  if (match) return Number(match[1]);
  const state = window.history.state;
  return state && state.poseDebugId ? Number(state.poseDebugId) : null;
}
function readClothingDebugId() {
  const match = window.location.hash.replace(/^#/, "").match(/^clothing-debug\/(\d+)$/);
  return match ? Number(match[1]) : null;
}

// NudeNet nudity filter has three values matching /api/search nudity=none,exposed,full.
// Drop legacy levels/breast/genitalia/buttocks sub-filters on load.
const NUDITY_CLASSES = [["none", "無露點"], ["exposed", "有露點"], ["full", "全裸"]];
function normalizeNudity(raw) {
  const src = raw && typeof raw === "object" ? raw : {};
  const classes = Array.isArray(src.classes)
    ? src.classes.filter(v => NUDITY_CLASSES.some(([k]) => k === v)) : [];
  return { classes };
}
function nudityActive(n) { return !!n && n.classes.length > 0; }
function toggleIn(list, value) { return list.includes(value) ? list.filter(v => v !== value) : list.concat(value); }

function ClothingDebugView({ imageId, onBack, toast }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const load = useCallback(async () => {
    setError(null);
    try { setData(await api(`/api/clothing/debug/${imageId}`)); }
    catch (e) { setData(null); setError(e.message || "衣物解析失敗"); }
  }, [imageId]);
  useEffect(() => { load(); }, [load]);
  if (!data && !error) return html`<main class="main clothing-debug-main"><div class="pose-debug-loading"><span class="loading-indicator"><i></i>正在解析衣物 mask…</span></div></main>`;
  if (!data) return html`<main class="main clothing-debug-main"><div class="pose-debug-topbar"><button class="small" onClick=${onBack}>← 回到圖庫</button></div><div class="empty pose-debug-empty"><strong>${error}</strong><span>請確認這張圖已完成姿態索引，且衣物解析模型可用。</span><button class="small" onClick=${load}>重試</button></div></main>`;
  return html`<main class="main clothing-debug-main">
    <div class="pose-debug-topbar"><div><button class="small" onClick=${onBack}>← 回到圖庫</button><div class="page-context">衣物解析檢查台</div><h1>確認真正送進衣著特徵的是什麼</h1><p>${data.note}</p></div><button class="small" onClick=${load}>重新解析</button></div>
    ${data.people.length ? data.people.map(person => html`<section class="clothing-debug-person" key=${person.instance_id}>
      <div class="pose-debug-section-head"><div><div class="eyebrow">PERSON ${person.person_idx + 1}</div><h2>人物 ROI</h2></div><span class="mutetext">pose instance #${person.instance_id}</span></div>
      <div class="clothing-debug-grid"><figure><img src=${person.roi} alt="人物原始 ROI"/><figcaption>原始人物 ROI</figcaption></figure>
        ${person.parts.map(part => html`<article class="clothing-debug-part" key=${part.part}><div class="clothing-debug-part-head"><b>${part.part === "upper" ? "上半身" : "下半身"}</b><span>${Math.round(part.coverage * 100)}% ROI · ${part.mask_pixels.toLocaleString()} px</span></div><div class="clothing-debug-images"><figure><img src=${part.overlay} alt="衣物 mask 疊圖"/><figcaption>綠色：mask 內衣物</figcaption></figure><figure><img src=${part.mask} alt="衣物二值 mask"/><figcaption>二值 mask</figcaption></figure></div><div class="clothing-palette"><span>送入顏色 histogram 的代表色</span><div>${part.palette.length ? part.palette.map(color => html`<i title=${color.hex + " · " + Math.round(color.share * 100) + "%"} style=${{ background: color.hex }}><b>${color.hex}</b><small>${Math.round(color.share * 100)}%</small></i>`) : html`<em>沒有辨識到此部位的衣物</em>`}</div></div></article>`)}</div>
    </section>`) : html`<div class="empty pose-debug-empty"><strong>沒有可用的人物 ROI</strong><span>姿態關鍵點或人物框不足以安全送入衣物解析。</span></div>`}
  </main>`;
}



// ---------- root ----------
function App() {
  // Moments previously lived under albums (#albums/moments); keep legacy URLs and history working.
  const legacyMoments = (state) => window.location.hash === "#albums/moments" || Boolean(state && state.albumMoments);
  const initialView = () => {
    const state = window.history.state;
    if (legacyMoments(state)) return "moments";
    const stateView = state && state.view;
    const hashView = window.location.hash.replace(/^#/, "").split("/")[0];
    return stateView || hashView || "library";
  };
  const [view, setView] = useState(initialView);
  // Second hash segment (#settings/jobs, #organize/trash): sub-tab for settings and organize.
  const [subView, setSubView] = useState(() => window.location.hash.replace(/^#/, "").split("/")[1] || null);
  const [tags, setTags] = useState([]);
  const [toastMsg, toast, undoTrash] = useToast();
  const toastText = toastMsg?.text ?? toastMsg;
  const [authed, setAuthed] = useState(null); // null = checking the existing local session
  const [testMode, setTestMode] = useState(false);
  const [onboarding, setOnboarding] = useState(null);
  // Keep "I'm feeling lucky" picks for the session so unmounting Explore does not reroll them.
  const [exploreLucky, setExploreLucky] = useState(null);
  const [exploreLuckyMedia, setExploreLuckyMedia] = useState("all");
  const exploreLuckyMediaRef = useRef("all");
  exploreLuckyMediaRef.current = exploreLuckyMedia;
  const [exploreLuckyLoading, setExploreLuckyLoading] = useState(false);
  const [exploreLuckyError, setExploreLuckyError] = useState(null);
  const exploreLuckyReq = useRef(0);
  const luckyRemoved = useRef(new Set());
  const luckyDraw = useRef(null);
  useMediaRestored(keys => {
    for (const key of keys) luckyRemoved.current.delete(key);
    setExploreLucky(pruneLucky(luckyDraw.current, luckyRemoved.current));
  });
  useEffect(() => {
    const onRemoved = ({ detail }) => {
      for (const key of detail) luckyRemoved.current.add(key);
      setExploreLucky(prev => pruneLucky(prev, detail));
    };
    window.addEventListener("media-trashed", onRemoved);
    return () => window.removeEventListener("media-trashed", onRemoved);
  }, []);
  const loadExploreLucky = useCallback(async (exclude, mediaOverride) => {
    const gen = ++exploreLuckyReq.current;
    const media = mediaOverride || exploreLuckyMediaRef.current || "all";
    setExploreLuckyLoading(true);
    setExploreLuckyError(null);
    try {
      const params = new URLSearchParams({ limit: "12", media });
      if (exclude) params.set("exclude", exclude);
      const data = await api(`/api/lucky?${params.toString()}`);
      if (exploreLuckyReq.current === gen) {
        luckyDraw.current = data;
        const ids = new Set(data.items.map(it => it.type === "video" ? `video:${it.video_id}` : `image:${it.id}`));
        luckyRemoved.current = new Set([...luckyRemoved.current].filter(key => ids.has(key)));
        setExploreLucky(pruneLucky(data, luckyRemoved.current));
      }
    } catch (e) {
      if (exploreLuckyReq.current === gen) setExploreLuckyError(e.message);
    } finally {
      if (exploreLuckyReq.current === gen) setExploreLuckyLoading(false);
    }
  }, []);
  const changeExploreLuckyMedia = useCallback((nextMedia) => {
    exploreLuckyMediaRef.current = nextMedia;
    setExploreLuckyMedia(nextMedia);
    loadExploreLucky("", nextMedia);
  }, [loadExploreLucky]);
  const exploreLuckyReady = Boolean(authed && onboarding && (onboarding.complete || onboarding.restarting));
  useEffect(() => {
    if (exploreLuckyReady) loadExploreLucky();
    else {
      luckyDraw.current = null;
      luckyRemoved.current.clear();
      setExploreLucky(null);
      setExploreLuckyError(null);
      setExploreLuckyLoading(false);
    }
    return () => { ++exploreLuckyReq.current; };
  }, [exploreLuckyReady, loadExploreLucky]);
  const [frameSearch, setFrameSearch] = useState(null);
  const [restorePlayer, setRestorePlayer] = useState(null);   // Video player to reopen on Back navigation
  const [poseDebugId, setPoseDebugId] = useState(readPoseDebugId);
  const [clothingDebugId, setClothingDebugId] = useState(readClothingDebugId);
  // Album list shared by the sidebar "Pinned" section and the "Albums" row count.
  // null = not loaded yet (hide badge rather than showing a premature 0).
  const [albums, setAlbums] = useState(null);
  // Pass a fresh object on each sidebar click so re-selecting the same album still triggers.
  const [albumToOpen, setAlbumToOpen] = useState(null);
  // Currently open album ({id, name} | null): top search bar scopes to it by default.
  // albumScopeOff = user clicked x to search the whole library; resets when switching albums.
  const [openAlbumInfo, setOpenAlbumInfo] = useState(null);
  const [uploadModal, setUploadModal] = useState({ open: false, albumId: null });
  const openUpload = useCallback((albumId = null) => {
    setUploadModal({ open: true, albumId });
  }, []);
  const closeUpload = useCallback(() => {
    setUploadModal({ open: false, albumId: null });
  }, []);
  const [albumScopeOff, setAlbumScopeOff] = useState(false);
  const onOpenAlbumChange = useCallback((info) => {
    setOpenAlbumInfo(info);
    setAlbumScopeOff(false);
  }, []);

  const navigate = useCallback((next, sub = null) => {
    if (next === "albums" && view === "albums" && !sub && /^#albums\/\d+$/.test(window.location.hash)) {
      window.history.pushState({ view: "albums" }, "", "#albums");
      setAlbumToOpen({ id: null });
      setSubView(null);
      return;
    }
    if (next === view && (sub || null) === (subView || null)) return;
    if (next !== "pose-debug") setPoseDebugId(null);
    if (next !== "clothing-debug") setClothingDebugId(null);
    if (next !== "library") setFrameSearch(null);
    setRestorePlayer(null);
    window.history.pushState({ view: next }, "", sub ? `#${next}/${sub}` : `#${next}`);
    setView(next);
    setSubView(sub || null);
  }, [view, subView]);
  // Switching tabs updates the URL without pushing history so Back does not step through every tab.
  const changeSubView = useCallback((sub) => {
    try { window.history.replaceState({ ...(window.history.state || {}), view }, "", `#${view}/${sub}`); } catch (e) {}
    setSubView(sub);
  }, [view]);
  const goJobs = useCallback(() => navigate("settings", "jobs"), [navigate]);
  useEffect(() => {
    const onPop = () => {
      const state = window.history.state || {};
      setPoseDebugId(readPoseDebugId());
      setClothingDebugId(readClothingDebugId());
      const hashParts = window.location.hash.replace(/^#/, "").split("/");
      const hashView = hashParts[0];
      const nextView = legacyMoments(state) ? "moments" : (state.view || hashView || "library");
      setView(nextView);
      setSubView(hashView === nextView ? (hashParts[1] || null) : null);
      // Video "Find similar clips": forward reruns the search; back reopens the source video.
      setFrameSearch(state.frameSearch ? { ...state.frameSearch } : null);
      setRestorePlayer(state.playerReturn && state.playerReturn.view === nextView
        ? { ...state.playerReturn, token: Date.now() } : null);
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  // navigate() no-ops when already on the target view, but clicking a sidebar album while on
  // Albums must switch content—push a history entry matching AlbumsView's format
  // (#albums/<id>) so Back lands in the right place.
  const goAlbum = useCallback((id) => {
    setPoseDebugId(null);
    setFrameSearch(null);
    setRestorePlayer(null);
    window.history.pushState({ view: "albums", albumId: id, fromAlbumList: window.location.hash === "#albums" }, "", `#albums/${id}`);
    setView("albums");
    setSubView(String(id));
    setAlbumToOpen({ id });
  }, []);

  const openFrameSearch = useCallback((videoId, ts, live = false, sourceVideo = null) => {
    const current = window.history.state || {};
    const fromView = current.view || window.location.hash.replace(/^#/, "").split("/")[0] || "library";
    const search = { videoId, ts, live: Boolean(live) };
    try {
      // Record the return anchor on the current entry before pushing the search-results entry,
      // ensuring Back works even if already on the library view (where navigate() does not push).
      window.history.replaceState(
        { ...current, view: fromView,
          playerReturn: sourceVideo ? { view: fromView, video: sourceVideo, ts }
                                    : (current.playerReturn || null) },
        "", window.location.href);
      window.history.pushState({ view: "library", frameSearch: search }, "", "#library");
    } catch (e) {}
    setPoseDebugId(null);
    setRestorePlayer(null);
    setFrameSearch(search);
    setView("library");
    setSubView(null);
  }, []);
  const openPoseDebug = useCallback((imageId) => {
    const id = Number(imageId);
    if (!Number.isFinite(id)) return;
    setFrameSearch(null);
    setPoseDebugId(id);
    window.history.pushState({ view: "pose-debug", poseDebugId: id }, "",
      `#pose-debug/${id}`);
    setView("pose-debug");
  }, []);
  const openClothingDebug = useCallback((imageId) => {
    const id = Number(imageId);
    if (!Number.isFinite(id)) return;
    setFrameSearch(null); setPoseDebugId(null); setClothingDebugId(id);
    window.history.pushState({ view: "clothing-debug", clothingDebugId: id }, "", `#clothing-debug/${id}`);
    setView("clothing-debug");
  }, []);

  useEffect(() => {
    const onAuth = () => setAuthed(false);
    window.addEventListener("unauthorized", onAuth);
    return () => window.removeEventListener("unauthorized", onAuth);
  }, []);

  useEffect(() => {
    api("/api/auth/status")
      .then(result => { setTestMode(Boolean(result.test_mode)); setAuthed(Boolean(result.authenticated)); })
      .catch(() => setAuthed(false));
  }, []);

  useEffect(() => {
    if (!authed) { setOnboarding(null); return; }
    api("/api/onboarding/status")
      .then(setOnboarding)
      .catch(() => setOnboarding({ complete: true }));
  }, [authed]);

  const refreshTags = useCallback(async () => {
    if (!authed) return;
    try { setTags(await api("/api/tags")); } catch (e) {}
  }, [authed]);
  useEffect(() => { refreshTags(); }, [refreshTags]);

  // Nav badge counts. Cheap, already-computed numbers only (/api/stats, a
  // plain /api/collections list) — no dup-groups or review-queue scan just to
  // decorate a sidebar row.
  const [navStats, setNavStats] = useState(null);
  const [trashCount, setTrashCount] = useState(null);
  const [momentCount, setMomentCount] = useState(null);
  const refreshAlbums = useCallback(() => {
    api("/api/collections").then(list => setAlbums(Array.isArray(list) ? list : [])).catch(() => {});
  }, []);
  // Trash tracks its own count; refetch /api/stats for library and video totals since
  // restoring items puts them back.
  const onTrashChanged = useCallback((total) => {
    setTrashCount(typeof total === "number" ? total : null);
    api("/api/stats").then(setNavStats).catch(() => {});
  }, []);
  useMediaRestored(() => { onTrashChanged(); refreshAlbums(); });
  useEffect(() => {
    if (!authed || !onboarding || !onboarding.complete) return;
    api("/api/stats").then(setNavStats).catch(() => {});
    refreshAlbums();
    api("/api/trash").then(t => setTrashCount(t && typeof t.total === "number" ? t.total : null)).catch(() => {});
    api("/api/video-bookmarks?limit=1").then(r => setMomentCount(r && typeof r.total === "number" ? r.total : null)).catch(() => {});
  }, [authed, onboarding, view, refreshAlbums]);
  // Sidebar composition badge = slot count. Draft lives in composition.js localStorage
  // and emits lis:composition when updated from the detail view or player.
  const [compCount, setCompCount] = useState(() => window.compositionSlotCount ? window.compositionSlotCount() : 0);
  useEffect(() => {
    const onChange = () => setCompCount(window.compositionSlotCount ? window.compositionSlotCount() : 0);
    window.addEventListener("lis:composition", onChange);
    return () => window.removeEventListener("lis:composition", onChange);
  }, []);

  // ---- V2 top-bar search ----
  // Single search entry point in the top bar. Library owns full search state directly;
  // other views hold lightweight text and persist query state for Library to read on mount.
  // Match scopes (filename / semantic / OCR text) are shared via localStorage.
  const [scopes, setScopes] = useState(() => window.v2ReadScopes());
  const changeScopes = useCallback((next) => { setScopes(next); window.v2WriteScopes(next); }, []);
  const [globalQ, setGlobalQ] = useState("");
  const openLibraryWith = useCallback((patchSearch, keepComposition = false) => {
    if (!keepComposition && window.compositionApplied?.()) window.compositionSetApplied(false);
    try {
      const saved = readSavedLibrarySearch();
      sessionStorage.setItem("lis:last-library-search", JSON.stringify({
        ...saved, ...CLEAR_LIBRARY_CONDITIONS, q: "", queryUsed: "", similarTo: null, similarSpace: "image", frameSource: null,
        editingAlbum: null, ...patchSearch,
      }));
    } catch (e) {}
    setGlobalQ("");
    setFrameSearch(null);
    setRestorePlayer(null);
    window.history.pushState({ view: "library" }, "", "#library");
    setView("library");
    setSubView(null);
  }, []);
  const openSimilarSearch = useCallback((imageId, space = "image") => {
    openLibraryWith({ similarTo: imageId, similarSpace: space || "image" });
  }, [openLibraryWith]);
  // When "Start composition search" is triggered from the player outside Library, navigate to Library.
  const viewRef = useRef(view);
  viewRef.current = view;
  useEffect(() => {
    const onRun = () => { if (viewRef.current !== "library") openLibraryWith({}, true); };
    window.addEventListener("lis:composition-run", onRun);
    return () => window.removeEventListener("lis:composition-run", onRun);
  }, [openLibraryWith]);
  // Ctrl/Cmd+K focuses the search input (#q) available on every page.
  useEffect(() => {
    const onKey = (e) => {
      if (!((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k")) return;
      const el = document.getElementById("q");
      if (!el) return;
      e.preventDefault();
      if (getComputedStyle(el).visibility === "hidden") {
        window.dispatchEvent(new Event("lis:clear-selection"));
        requestAnimationFrame(() => {
          const input = document.getElementById("q");
          if (input) { input.focus(); input.select && input.select(); }
        });
        return;
      }
      el.focus();
      el.select && el.select();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  if (authed === null) {
    return html`<div class="auth-loading" aria-live="polite"><span class="loading-indicator"><i></i>正在確認本機登入狀態…</span></div>`;
  }
  if (!authed) {
    return html`<${Login} onLogin=${() => setAuthed(true)} />`;
  }
  if (onboarding === null) {
    return html`<div class="auth-loading" aria-live="polite"><span class="loading-indicator"><i></i>正在載入首次設定…</span></div>`;
  }
  if (!onboarding.complete) {
    return html`<${SetupWizard} setup=${onboarding}
      onComplete=${() => { setOnboarding({ ...onboarding, complete: true }); navigate("settings", "folders"); }} />`;
  }

  // ---- V2 navigation: condensed from 17 to 9 items ----
  // Explore / Library / Albums / (pinned albums) / Label / Review / Organize / Settings.
  // Legacy routes (#home #lucky #people #videos #tags #dups #trash #composition and debug tools)
  // remain accessible by URL but no longer occupy sidebar slots.
  const organizeTab = ["tags", "dups", "trash"].includes(view) ? view : (subView || "tags");
  const Explore = window.ExploreView;
  const Organize = window.OrganizeView;
  const SettingsPage = window.SettingsV2;
  const exploreView = Explore ? html`<${Explore} tags=${tags} toast=${toast} onGo=${navigate}
      restorePlayer=${restorePlayer} onRestorePlayerHandled=${() => setRestorePlayer(null)}
      lucky=${exploreLucky} luckyMedia=${exploreLuckyMedia} onLuckyMediaChange=${changeExploreLuckyMedia}
      luckyLoading=${exploreLuckyLoading} luckyError=${exploreLuckyError}
      onRerollLucky=${loadExploreLucky} onTrashChanged=${onTrashChanged} onAlbumsChanged=${refreshAlbums}
      onOpenLibrary=${openLibraryWith} onSimilarFrame=${openFrameSearch} onSimilarSearch=${openSimilarSearch}
      onPoseDebug=${openPoseDebug} onClothingDebug=${openClothingDebug} />` : null;
  const organizeView = Organize ? html`<${Organize} tab=${organizeTab}
      onTab=${(t) => (view === "organize" ? changeSubView(t) : navigate("organize", t))}
      tags=${tags} refreshTags=${refreshTags} toast=${toast} onGo=${navigate} onOpenLibrary=${openLibraryWith}
      onTrashChanged=${onTrashChanged} trashCount=${trashCount} />` : null;
  const views = {
    explore: exploreView,
    home: exploreView,
    library: html`<${Library} tags=${tags} toast=${toast} frameSearch=${frameSearch} onTrashChanged=${onTrashChanged}
      onFrameSearch=${openFrameSearch} onFrameSearchHandled=${() => setFrameSearch(null)}
      restorePlayer=${restorePlayer} onRestorePlayerHandled=${() => setRestorePlayer(null)}
      scopes=${scopes} onScopes=${changeScopes} onOpenUpload=${openUpload}
      onGo=${navigate} onOpenAlbum=${goAlbum} onPoseDebug=${openPoseDebug} onClothingDebug=${openClothingDebug} />`,
    "pose-debug": html`<${PoseDebugView} imageId=${poseDebugId} onBack=${() => navigate("library")} toast=${toast} />`,
    "clothing-debug": html`<${ClothingDebugView} imageId=${clothingDebugId} onBack=${() => navigate("library")} toast=${toast} />`,
    label: html`<${Labeler} tags=${tags} toast=${toast} refreshTags=${refreshTags}
      initialTagId=${view === "label" && subView ? Number(subView) : null} onGo=${navigate} />`,
    albums: html`<${AlbumsView} tags=${tags} toast=${toast} onSimilarFrame=${openFrameSearch}
      onSimilarSearch=${openSimilarSearch}
      openAlbum=${albumToOpen} onOpenAlbumHandled=${() => setAlbumToOpen(null)}
      onOpenAlbumChange=${onOpenAlbumChange}
      onEditRule=${(album) => {
        // Edit rule: open Library loaded with the rule; save via the banner at the top.
        const { search, extra } = ruleToLibrarySearch(album.rule);
        openLibraryWith({ ...search, editingAlbum: { id: album.id, name: album.name, extra } });
      }}
      onAlbumsChanged=${refreshAlbums}
      restorePlayer=${restorePlayer} onRestorePlayerHandled=${() => setRestorePlayer(null)}
      onOpenMoments=${() => navigate("moments")}
      onUploadToAlbum=${(id) => openUpload(id)}
      onGo=${navigate}
      onPoseDebug=${openPoseDebug} onClothingDebug=${openClothingDebug} />`,
    moments: window.V2MomentsView ? html`<${window.V2MomentsView} tags=${tags} toast=${toast}
      onSimilarFrame=${openFrameSearch} onTotal=${setMomentCount}
      restorePlayer=${restorePlayer} onRestorePlayerHandled=${() => setRestorePlayer(null)} />` : null,
    people: html`<${PeopleView} toast=${toast} onGo=${navigate} />`,
    review: html`<${ReviewQueue} tags=${tags} toast=${toast} refreshTags=${refreshTags} onGo=${navigate} />`,
    organize: organizeView,
    tags: organizeView,
    dups: organizeView,
    trash: organizeView,
    settings: SettingsPage ? html`<${SettingsPage} toast=${toast} tab=${subView} onTab=${changeSubView} onGo=${navigate}
      onPoseDebug=${openPoseDebug} onClothingDebug=${openClothingDebug}
      onRestartWizard=${async () => {
        const origin = window.location.href;
        try {
          const latest = await api("/api/onboarding/status");
          if (window.location.href === origin) setOnboarding({ ...latest, restarting: latest.complete, complete: false });
        } catch (err) {
          toast(err.message);
        }
      }} />` : null,
  };

  // Sort by name instead of most-recently-pinned so sidebar positions stay predictable.
  const pinnedAlbums = (albums || []).filter(a => a.pinned);
  const libraryCount = navStats
    ? (navStats.images || 0) + (navStats.videos_enabled ? (navStats.videos || 0) : 0) : null;
  const navActive = (k) => k === view
    || (k === "organize" && ["tags", "dups", "trash"].includes(view))
    || (k === "explore" && ["home", "people"].includes(view))
    || (k === "settings" && ["pose-debug", "clothing-debug"].includes(view));
  const NAV_GROUPS = [
    ["找", [["explore", "探索", "explore", null]]],
    ["瀏覽", [
      ["library", "圖庫", "timeline", fmtCount(libraryCount)],
      ["albums", "相簿", "folderOpen", fmtCount(albums && albums.length)],
      ...(!navStats || navStats.videos_enabled || momentCount
        ? [["moments", "時刻收藏", "moment", fmtCount(momentCount)]] : []),
    ]],
    ["標記", [
      ["label", "標記", "labelLines", null],
      ["review", "覆核", "check", null],
    ]],
  ];
  const navRow = ([k, label, icon, count]) => html`
    <button key=${k} data-view=${k} class=${"nav-row" + (navActive(k) ? " active" : "")}
            aria-current=${navActive(k) ? "page" : null} onClick=${() => navigate(k)}>
      <${Icon} name=${icon} />
      <span>${label}</span>
      ${count ? html`<span class="nav-count">${count}</span>` : null}
    </button>`;
  const PAGE_TITLES = {
    explore: "探索", home: "探索", library: "圖庫", "pose-debug": "姿態檢查台", "clothing-debug": "衣物解析檢查台",
    label: "標記", albums: "相簿", moments: "時刻收藏",
    people: "人物", review: "覆核", organize: "整理", tags: "整理", dups: "整理", trash: "整理", settings: "設定",
  };
  const PAGE_SUBS = {
    library: libraryCount != null ? `${fmtCount(libraryCount)} 個項目` : "",
    explore: "沒有明確目標時從這裡逛", home: "沒有明確目標時從這裡逛",
    albums: albums ? `${albums.length} 個相簿` : "",
    moments: "影片裡收藏下來的那一刻",
    people: "命名、合併與拆分人物",
  };
  const searchAlbum = view === "albums" && openAlbumInfo && !albumScopeOff ? openAlbumInfo : null;
  const globalSearch = html`<${window.V2SearchBar} q=${globalQ} onQ=${setGlobalQ}
      scopes=${scopes} onScopes=${changeScopes} onGoJobs=${goJobs}
      albumScope=${searchAlbum && { name: searchAlbum.name, onClear: () => setAlbumScopeOff(true) }}
      onOpenFilters=${() => {
        window.__lisOpenFilterModal = true;
        openLibraryWith({ albumIds: searchAlbum ? [searchAlbum.id] : [] });
      }}
      onSubmit=${() => openLibraryWith({ q: globalQ.trim(), queryUsed: globalQ.trim(),
        albumIds: searchAlbum ? [searchAlbum.id] : [] })}
      onImageFile=${(file) => {
        if (!file) return;
        const error = imageFileError(file);
        if (error) { toast(error); return; }
        window.__lisPendingImageFile = file;
        openLibraryWith({ albumIds: searchAlbum ? [searchAlbum.id] : [] });
      }} />`;

  return html`
    <div class="app-shell">
      <a class="skip-link" href="#main-content" onClick=${event => {
        event.preventDefault();
        document.getElementById("main-content")?.focus();
      }}>跳到主要內容</a>
      <nav class=${"app-nav" + (view === "library" ? " narrow" : "")} aria-label="主要導覽">
        <button class="brand" onClick=${() => navigate("library")} aria-label="回到圖庫">
          <span class="brand-mark" aria-hidden="true"><${Icon} name="timeline" size=${17} /></span>
          <span class="brand-copy"><strong>OwnLens</strong></span>
        </button>
        ${NAV_GROUPS.slice(0, 2).map(([title, rows]) => html`
          <div class="nav-group" key=${title}>
            <div class="nav-group-label">${title}</div>
            ${rows.map(navRow)}
          </div>`)}
        ${pinnedAlbums.length ? html`
          <div class="nav-group">
            <div class="nav-group-label">釘選</div>
            ${pinnedAlbums.map(a => {
              const pinnedActive = view === "albums" && openAlbumInfo && openAlbumInfo.id === a.id;
              const favorite = a.name === "收藏";
              const label = favorite ? tr("我的最愛") : a.name;
              return html`
                <button key=${a.id} class=${"nav-row" + (pinnedActive ? " active" : "")}
                        aria-current=${pinnedActive ? "page" : undefined} title=${label} onClick=${() => goAlbum(a.id)}>
                  <${Icon} name=${favorite ? "star" : "pin"} />
                  <span>${label}</span>
                  <span class="nav-count">${fmtCount(a.count || 0)}</span>
                </button>`;
            })}
          </div>` : null}
        ${NAV_GROUPS.slice(2).map(([title, rows]) => html`
          <div class="nav-group" key=${title}>
            <div class="nav-group-label">${title}</div>
            ${rows.map(navRow)}
          </div>`)}
        <div class="nav-foot">
          ${navRow(["organize", "整理", "organize", null])}
          ${navRow(["settings", "設定", "gear", null])}
          <div class="nav-privacy"><${IconLock} size=${12} />本機處理 · 不上傳</div>
        </div>
      </nav>
      <div class="app-main">
        <header class="topstrip v2">
          <div class="v2-head-left">
            <span class="v2-head-title">${PAGE_TITLES[view] || ""}</span>
            ${PAGE_SUBS[view] ? html`<span class="v2-head-sub">${PAGE_SUBS[view]}</span>` : null}
          </div>
          ${view === "library"
            ? html`<div id="topstrip-search" class="v2-head-center"></div>`
            : html`<div class="v2-head-center">${globalSearch}</div>`}
          <div class="v2-head-right">
            <button type="button" class="v2-upload-btn"
                    aria-label=${tr("上傳媒體")} title=${tr("上傳照片或影片到本機圖庫")}
                    onClick=${() => openUpload(view === "albums" && openAlbumInfo && !openAlbumInfo.smart ? openAlbumInfo.id : null)}>
              <${Icon} name="upload" size=${14} />
              <span class="v2-upload-btn-label">${tr("上傳")}</span>
            </button>
            <${window.V2JobPill} onClick=${goJobs} />
            ${testMode ? html`<span class="test-mode-badge"
                title="測試資料：test_img，與正式圖庫完全隔離">TEST / test_img</span>` : null}
            <${window.V2ThemeToggle} />
          </div>
          <div id="v2-selbar-slot" class="v2-selbar-slot"></div>
        </header>
        ${testMode ? html`
          <div class="test-mode-notice">測試模式：自動掃描 test_img，資料保存於 data-test；不使用密碼，也不會讀寫正式圖庫。</div>` : null}
        <div id="main-content" class="app-content" tabindex="-1" key=${view}>${views[view] || views.library}</div>
      </div>
        ${React.createElement("nav", {"className": "mobile-nav", "aria-label": "Mobile navigation"},
          [["library", "圖庫", "timeline"], ["explore", "探索", "explore"], ["moments", "時刻收藏", "moment"], ["albums", "相簿", "folderOpen"], ["settings", "更多", "more"]].map(([k, label, icon]) =>
            React.createElement("button", {"key": k, "className": navActive(k) ? "active" : "", "aria-current": navActive(k) ? "page" : null,
              "onClick": () => navigate(k, k === "settings" ? "general" : null)},
              React.createElement("span", {"className": "mobile-nav-icon"}, html`<${Icon} name=${icon} size=${19} />`),
              React.createElement("span", null, label))))}
      <${window.SearchRecipeNameDialog} />
      <${window.V2DialogHost} />
      ${window.V2UploadHost ? html`
        <${window.V2UploadHost}
          enabled=${Boolean(authed && onboarding && (onboarding.complete || onboarding.restarting))}
          modalOpen=${uploadModal.open}
          initialAlbumId=${uploadModal.albumId}
          activeAlbum=${view === "albums" ? openAlbumInfo : null}
          albums=${albums || []}
          toast=${toast}
          onCloseModal=${closeUpload}
          onGoJobs=${goJobs} />` : null}
      <div class="toast-announcer" role="status" aria-live="polite" aria-atomic="true">${toastText}</div>
      ${toastMsg ? html`<div class="toast"><span>${toastText}</span>
        ${toastMsg.undoItems ? html`<button type="button" class="btn-secondary toast-action" onClick=${undoTrash}>${toastMsg.retry ? tr("重試") : tr("復原")}</button>` : null}
        <button type="button" class="toast-close"
          aria-label=${tr("關閉通知")} title=${tr("關閉通知")} onClick=${() => toast(null)}><${Icon} name="close" size=${14} /></button></div>` : null}
    </div>`;
}

ReactDOM.createRoot(document.getElementById("root")).render(html`<${App} />`);
