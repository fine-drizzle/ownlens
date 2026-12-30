/* Organize > Tags: tag list, summary metrics, examples, and expandable settings.
   window.V2OrganizeTags({ tags, refreshTags, toast, onGo, onOpenLibrary })

   Supports status filtering and semantic status dots on the left; metric cards, quick tagging
   entry points, expandable example gallery, and fast batch review ("candidate grid / new
   photo suggestions") on the right.
   Backend invariant: retrieval only ranks candidates; writing a tag always requires explicit user action.
   app.js helpers (api / post / patch / del / imageThumbUrl / imageFileUrl / DetailModal)
   are resolved at render time (loaded before app.js, same as v2-organize.js). */
(() => {
  const { useState, useEffect, useCallback, useMemo, useRef } = React;
  const html = htm.bind(React.createElement);

  const MIN_PER_CLASS = 2;              // = app/classifiers.py MIN_PER_CLASS
  const UNGROUPED = "";
  const SEL_KEY = "lis.organize.tagSel";

  // ---------- Status derivation (all from existing /api/tags fields) ----------

  const posCount = (t) => (t.n_pos || 0) + (t.n_pos_frames || 0);
  const negCount = (t) => (t.n_neg || 0) + (t.n_neg_frames || 0);
  const countText = (t) => t.n_matching == null ? "還沒打分" : `${t.n_matching.toLocaleString()} 張`;
  function needText(t) {
    const p = Math.max(0, MIN_PER_CLASS - posCount(t));
    const n = Math.max(0, MIN_PER_CLASS - negCount(t));
    if (p && n) return `尚差 ${p} 張符合、${n} 張不符合`;
    if (p) return `尚差 ${p} 張符合`;
    if (n) return `尚差 ${n} 張不符合`;
    return "";
  }
  // key: start | learning | untrained (enough labels, not yet trained) | training | stale | usable | watch
  function tagStage(t) {
    const gs = t.gate_status;
    if (gs === "training") return { key: "training", label: "訓練中", tone: "accent" };
    if (gs === "stale") return { key: "stale", label: "需重訓", tone: "warn" };
    if (gs === "ready") return { key: "watch", label: "可使用", tone: "ok" };
    if (gs === "review_only") return { key: "usable", label: "人工覆核", tone: "ok" };
    if (!posCount(t) && !negCount(t)) return { key: "start", label: "待標記", tone: "muted" };
    const need = needText(t);
    if (need) return { key: "learning", label: posCount(t) < MIN_PER_CLASS ? "待補符合" : "待補不符合", tone: "warn" };
    return { key: "untrained", label: "可訓練", tone: "accent" };
  }
  const tagNeedsAttention = (t) => {
    const st = tagStage(t);
    return !!(t.suggestion_count || t.prompt_warning || !["watch", "usable"].includes(st.key));
  };
  const pct = (v) => v == null ? "—" : `${Math.round(v * 100)}%`;

  function groupList(tags) {
    const by = new Map();
    tags.forEach(t => {
      const g = t.group_name || UNGROUPED;
      if (!by.has(g)) by.set(g, []);
      by.get(g).push(t);
    });
    const names = [...by.keys()].filter(g => g !== UNGROUPED).sort((a, b) => a.localeCompare(b, "zh-Hant"));
    if (by.has(UNGROUPED)) names.push(UNGROUPED);
    return names.map(g => ({ name: g, tags: by.get(g).slice().sort((a, b) => a.name.localeCompare(b.name, "zh-Hant")) }));
  }

  // ---------- Small components ----------

  function Popover({ open, onClose, children, label }) {
    if (!open) return null;
    return html`<${React.Fragment}>
      <div class="v2o-scrim" onClick=${onClose}></div>
      <div class="v2o-menu" role="menu" aria-label=${label}
           onKeyDown=${(e) => { if (e.key === "Escape") onClose(); }}>${children}</div>
    <//>`;
  }

  function PromptWarning({ warning, onAddEnglish, onGo }) {
    if (!warning) return null;
    return html`
      <div class="v2t-note v2t-note-warn" role="note">
        <div><b>${warning.primary_model}</b> 不支援中文描述，建議補上一兩句英文描述讓候選排序更準。</div>
        <div class="v2t-note-acts">
          ${onAddEnglish ? html`<button type="button" class="btn-secondary small" onClick=${onAddEnglish}>加英文描述</button>` : null}
          <button type="button" class="btn-ghost small" onClick=${() => onGo && onGo("settings", "models")}>模型設定</button>
        </div>
      </div>`;
  }

  const STATE_TEXT = { yes: tr("符合"), no: tr("不符合"), skip: tr("略過"), pending: tr("未判斷") };
  const STATE_BADGE = { yes: "✓ 符合", no: "✕ 不符合", skip: "⊘ 略過" };

  function PickGrid({ items, marks, setMarks, busy, onInspect }) {
    const stateOf = (id) => marks[id] || "pending";
    const togglePhoto = (id) => {
      if (busy) return;
      setMarks(m => ({ ...m, [id]: m[id] === "yes" ? "pending" : "yes" }));
    };
    return html`
      <div class="v2t-pickgrid">
        ${items.map(it => {
          const s = stateOf(it.image_id);
          return html`
            <article key=${it.image_id} class=${"v2t-pick-card v2t-pick-" + s} aria-label=${it.name}>
              <div class="v2t-pick-photo" role="button" tabIndex=${0}
                   title=${tr("點一下快速切換「符合」")}
                   onClick=${() => togglePhoto(it.image_id)}
                   onKeyDown=${(e) => {
                     if (e.key === "Enter" || e.key === " ") { e.preventDefault(); togglePhoto(it.image_id); }
                   }}>
                <img src=${imageThumbUrl(it.image_id, it)} loading="lazy" alt=${it.name} />
                ${s !== "pending" ? html`<span class=${"v2t-pick-badge is-" + s}>${STATE_BADGE[s]}</span>` : null}
                ${onInspect ? html`
                  <button type="button" class="v2t-pick-zoom" aria-label=${tr("放大檢視")} title=${tr("放大檢視")}
                          onClick=${(e) => { e.stopPropagation(); onInspect(it); }}>${tr("放大")}</button>` : null}
              </div>
              <span class="v2t-pick-name" title=${it.name}>${it.name}</span>
              <div class="v2t-pick-actions" role="group" aria-label=${`判斷 ${it.name}`}>
                ${["yes", "no", "skip"].map(k => html`
                  <button key=${k} type="button" class=${"v2t-pick-btn is-" + k} disabled=${busy} aria-pressed=${s === k}
                          onClick=${() => setMarks(m => ({ ...m, [it.image_id]: s === k ? "pending" : k }))}>
                    ${k === "yes" ? "✓ " : k === "no" ? "✕ " : ""}${STATE_TEXT[k]}
                  </button>`)}
              </div>
            </article>`;
        })}
      </div>`;
  }

  function tally(items, marks) {
    const out = { yes: [], no: [], skip: [], pending: [] };
    items.forEach(it => out[marks[it.image_id] || "pending"].push(it));
    return out;
  }

  function PickBulkActions({ items, marks, setMarks, busy }) {
    const t = tally(items, marks);
    const fillPending = (state) => {
      setMarks(prev => {
        const next = { ...prev };
        items.forEach(it => {
          if (!next[it.image_id] || next[it.image_id] === "pending") next[it.image_id] = state;
        });
        return next;
      });
    };
    const setAll = (state) => setMarks(Object.fromEntries(items.map(it => [it.image_id, state])));
    return html`
      <div class="v2t-bulkbar">
        <span class="mutetext v2t-bulk-hint">${tr("點照片可快速切換「符合」，選完後可一鍵把其餘標為不符合：")}</span>
        <div class="v2t-bulk-btns">
          <button type="button" class="btn-secondary small" disabled=${busy || !t.pending.length}
                  onClick=${() => fillPending("no")}>${tr("其餘標為不符合")} (${t.pending.length})</button>
          <button type="button" class="btn-ghost small" disabled=${busy || !t.pending.length}
                  onClick=${() => fillPending("skip")}>${tr("其餘略過")}</button>
          <button type="button" class="btn-ghost small" disabled=${busy || !items.length}
                  onClick=${() => setAll("yes")}>${tr("全部符合")}</button>
          <button type="button" class="btn-ghost small" disabled=${busy || t.pending.length === items.length}
                  onClick=${() => setMarks({})}>${tr("重設")}</button>
        </div>
      </div>`;
  }

  function PickSummaryPills({ t }) {
    return html`
      <div class="v2t-tally" aria-live="polite">
        <span class="v2t-tally-pill is-yes">✓ ${tr("符合")} <b>${t.yes.length}</b></span>
        <span class="v2t-tally-pill is-no">✕ ${tr("不符合")} <b>${t.no.length}</b></span>
        ${t.skip.length ? html`<span class="v2t-tally-pill is-skip">⊘ ${tr("略過")} <b>${t.skip.length}</b></span>` : null}
        <span class="v2t-tally-pill is-pending">${tr("未判斷")} <b>${t.pending.length}</b></span>
      </div>`;
  }

  // ---------- Full-bleed view: seed first batch ----------

  function SeedView({ tag, tags, toast, refreshTags, onBack, onGo, onEditPrompts }) {
    const [data, setData] = useState(null);
    const [error, setError] = useState(null);
    const [marks, setMarks] = useState({});
    const [busy, setBusy] = useState(false);
    const [result, setResult] = useState(null);
    const [inspect, setInspect] = useState(null);

    const load = useCallback(async () => {
      setData(null); setError(null); setMarks({}); setResult(null); setInspect(null);
      try { setData(await api(`/api/tags/${tag.id}/seed-candidates?limit=48`)); }
      catch (e) { setError(e.message); }
    }, [tag.id]);
    useEffect(() => { load(); }, [load]);

    const items = data ? data.items : [];
    const t = tally(items, marks);
    const submit = async () => {
      if (!t.yes.length && !t.no.length && !t.skip.length) { onBack(); return; }
      setBusy(true);
      try {
        if (t.skip.length) {
          await post("/api/labels/batch", { image_ids: t.skip.map(x => x.image_id), tag_id: tag.id, value: 0 });
        }
        if (t.yes.length || t.no.length) {
          const r = await post(`/api/tags/${tag.id}/seed`, {
            positive_ids: t.yes.map(x => x.image_id), negative_ids: t.no.map(x => x.image_id) });
          setResult(r);
          refreshTags();
        } else {
          toast(`已略過 ${t.skip.length} 張，載入下一批候選`);
          refreshTags();
          await load();
        }
      } catch (e) { toast(e.message); }
      finally { setBusy(false); }
    };

    const resultText = (r) => {
      const p = Math.max(0, r.min_per_class - r.n_pos_total), n = Math.max(0, r.min_per_class - r.n_neg_total);
      if (!p && !n) return r.training_queued
        ? `已儲存 ${r.positive + r.negative} 筆 · 背景訓練中`
        : `已儲存 ${r.positive + r.negative} 筆 · 已達門檻可訓練`;
      return `已儲存 ${r.positive + r.negative} 筆 · 尚差 ${[p ? `${p} 張符合` : "", n ? `${n} 張不符合` : ""].filter(Boolean).join("、")}`;
    };

    const modalItems = useMemo(() => items.map(x => ({ ...x, id: x.image_id })), [items]);

    return html`
      <section class="v2t-full" aria-label=${`為「${tag.name}」找候選`}>
        <div class="v2t-full-head">
          <button type="button" class="btn-ghost small" onClick=${onBack}>← ${tag.name}</button>
          <h2>${tr("候選格狀標記")}</h2>
          ${data && !result && items.length ? html`<span class="mutetext">${tr("共 {n} 張候選", { n: items.length })}</span>` : null}
          <span class="grow"></span>
          ${data && !result ? html`
            <button type="button" class="btn-ghost small" disabled=${busy} onClick=${onEditPrompts}>${tr("編輯描述")}</button>` : null}
        </div>
        ${data ? html`
          <div class="v2t-prompts-used">
            <span class="mutetext">${tr("依描述排序：")}</span>
            ${(data.prompts || []).map((p, i) => html`<span key=${i} class="v2t-chip v2t-chip-static">${p}</span>`)}
          </div>
          <${PromptWarning} warning=${data.prompt_warning} onAddEnglish=${onEditPrompts} onGo=${onGo} />` : null}
        ${error ? html`<div class="v2t-note v2t-note-warn" role="alert">${error}<button type="button" class="btn-secondary small" onClick=${load}>重試</button></div>` : null}
        ${!data && !error ? html`<div class="v2o-loading"><span class="loading-indicator"><i></i>挑選候選照片中…</span></div>` : null}
        ${result ? html`
          <div class="v2t-note v2t-note-ok" role="status">
            <div>${resultText(result)}</div>
            <div class="v2t-note-acts">
              <button type="button" class="btn-primary small" onClick=${load}>再來一批</button>
              <button type="button" class="btn-ghost small" onClick=${onBack}>回到標籤</button>
            </div>
          </div>` : null}
        ${data && !result && !items.length ? html`
          <div class="v2t-note">沒有未標記的候選照片</div>` : null}
        ${data && !result && items.length ? html`
          <${PickBulkActions} items=${items} marks=${marks} setMarks=${setMarks} busy=${busy} />
          <${PickGrid} items=${items} marks=${marks} setMarks=${setMarks} busy=${busy}
                       onInspect=${(it) => setInspect({ ...it, id: it.image_id })} />
          <div class="v2t-submitbar">
            <${PickSummaryPills} t=${t} />
            <span class="grow"></span>
            <button type="button" class="btn-primary" disabled=${busy || t.pending.length === items.length} onClick=${submit}>
              ${busy ? "儲存中…" : t.skip.length && !t.yes.length && !t.no.length ? `略過 ${t.skip.length} 張並換下一批` : `儲存 ${t.yes.length + t.no.length} 筆${t.skip.length ? `（略過 ${t.skip.length}）` : ""}`}
            </button>
          </div>` : null}
        ${inspect ? html`
          <${DetailModal} imageId=${inspect.id} tags=${tags || []} toast=${toast}
            items=${modalItems}
            onStep=${(delta) => {
              const at = modalItems.findIndex(x => x.id === inspect.id);
              if (at < 0 || !modalItems.length) return;
              setInspect(modalItems[(at + delta + modalItems.length) % modalItems.length]);
            }}
            onClose=${() => setInspect(null)}
            onLabeled=${() => refreshTags()} />` : null}
      </section>`;
  }

  // ---------- Full-bleed view: new photo suggestions ----------

  function SuggestView({ tag, tags, toast, refreshTags, onBack }) {
    const [items, setItems] = useState(null);
    const [marks, setMarks] = useState({});
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState(null);
    const [inspect, setInspect] = useState(null);

    const load = useCallback(async () => {
      setItems(null); setMarks({}); setError(null); setInspect(null);
      try { setItems(await api(`/api/tag-suggestions?tag_id=${tag.id}&limit=60`)); }
      catch (e) { setError(e.message); setItems([]); }
    }, [tag.id, toast]);
    useEffect(() => { load(); }, [load]);

    const list = items || [];
    const t = tally(list, marks);
    const submit = async () => {
      setBusy(true);
      try {
        for (const [action, group] of [["approve", t.yes], ["reject", t.no], ["skip", t.skip]]) {
          if (!group.length) continue;
          await post("/api/tag-suggestions/batch", {
            items: group.map(x => ({ image_id: x.image_id, tag_id: tag.id })), action });
        }
        toast(`已儲存：${t.yes.length} 張符合、${t.no.length} 張不符合 · 略過 ${t.skip.length} 張`);
        refreshTags();
        load();
      } catch (e) { toast(e.message); }
      finally { setBusy(false); }
    };
    const modalItems = useMemo(() => list.map(x => ({ ...x, id: x.image_id })), [list]);

    return html`
      <section class="v2t-full" aria-label=${`新照片裡可能是「${tag.name}」的照片`}>
        <div class="v2t-full-head">
          <button type="button" class="btn-ghost small" onClick=${onBack}>← ${tag.name}</button>
          <h2>${tr("確認新照片")}${items ? ` · ${tr("{n} 張", { n: list.length })}` : ""}</h2>
        </div>
        ${error ? html`<div class="v2t-note v2t-note-warn" role="alert">${error}<button type="button" class="btn-secondary small" onClick=${load}>重試</button></div>` : null}
        ${items == null ? html`<div class="v2o-loading"><span class="loading-indicator"><i></i>載入中…</span></div>` : null}
        ${items && !list.length && !error ? html`
          <div class="v2t-note v2t-note-ok">
            <div>沒有待確認的新照片</div>
            <div class="v2t-note-acts"><button type="button" class="btn-secondary small" onClick=${onBack}>回到標籤</button></div>
          </div>` : null}
        ${list.length ? html`
          <${PickBulkActions} items=${list} marks=${marks} setMarks=${setMarks} busy=${busy} />
          <${PickGrid} items=${list} marks=${marks} setMarks=${setMarks} busy=${busy}
                       onInspect=${(it) => setInspect({ ...it, id: it.image_id })} />
          <div class="v2t-submitbar">
            <${PickSummaryPills} t=${t} />
            <span class="grow"></span>
            <button type="button" class="btn-primary" disabled=${busy || t.pending.length === list.length} onClick=${submit}>
              ${busy ? "儲存中…" : `儲存 ${list.length - t.pending.length} 筆`}</button>
          </div>` : null}
        ${inspect ? html`
          <${DetailModal} imageId=${inspect.id} tags=${tags || []} toast=${toast}
            items=${modalItems}
            onStep=${(delta) => {
              const at = modalItems.findIndex(x => x.id === inspect.id);
              if (at < 0 || !modalItems.length) return;
              setInspect(modalItems[(at + delta + modalItems.length) % modalItems.length]);
            }}
            onClose=${() => setInspect(null)}
            onLabeled=${() => refreshTags()} />` : null}
      </section>`;
  }

  // ---------- Full-bleed view: create tag ----------

  function NewTagView({ tags, groups, toast, refreshTags, onCreated, onCancel, defaultGroup }) {
    const [name, setName] = useState("");
    const [group, setGroup] = useState(defaultGroup || "");
    const [prompts, setPrompts] = useState("");
    const [busy, setBusy] = useState(false);
    const [err, setErr] = useState("");
    const active = useRef(true);
    useEffect(() => {
      active.current = true;
      return () => { active.current = false; };
    }, []);
    const groupNames = groups.map(g => g.name).filter(Boolean);

    const submit = async (e) => {
      e.preventDefault();
      const n = name.trim();
      if (!n) { setErr("先輸入標籤名稱"); return; }
      if (tags.some(t => t.name === n)) { setErr(`已經有「${n}」這個標籤了`); return; }
      setBusy(true);
      try {
        const lines = prompts.split("\n").map(s => s.trim()).filter(Boolean);
        const r = await post("/api/tags", { name: n, group: group.trim() || null, prompts: lines.length ? lines : null });
        await refreshTags();
        if (active.current) onCreated(r.id);
      } catch (e2) { setErr(e2.message); }
      finally { setBusy(false); }
    };

    return html`
      <section class="v2t-full" aria-label="新增標籤">
        <div class="v2t-full-head">
          ${onCancel ? html`<button type="button" class="btn-ghost small" onClick=${onCancel}>← 返回</button>` : null}
          <h2>新增標籤</h2>
        </div>
        <form class="v2t-form" onSubmit=${submit}>
          <label>
            <span>名稱</span>
            <input type="text" value=${name} autoFocus placeholder="例如：旗袍"
                   onInput=${(e) => { setName(e.target.value); setErr(""); }} />
          </label>
          <label>
            <span>群組 <small>選填 · 同類標籤放一起可設互斥</small></span>
            <input type="text" value=${group} list="v2t-grouplist" placeholder="衣著"
                   onInput=${(e) => setGroup(e.target.value)} />
            <datalist id="v2t-grouplist">${groupNames.map(g => html`<option key=${g} value=${g} />`)}</datalist>
          </label>
          <label>
            <span>搜尋描述 <small>選填 · 每行一句，決定「找第一批」的候選準確度</small></span>
            <textarea rows="3" value=${prompts} placeholder=${"a woman wearing a qipao\ncheongsam dress"}
                      onInput=${(e) => setPrompts(e.target.value)}></textarea>
          </label>
          ${err ? html`<div class="v2t-err" role="alert">${err}</div>` : null}
          <div class="v2t-form-acts">
            <button type="submit" class="btn-primary" disabled=${busy}>${busy ? "建立中…" : "建立標籤"}</button>
            ${onCancel ? html`<button type="button" class="btn-ghost" onClick=${onCancel}>取消</button>` : null}
          </div>
        </form>
      </section>`;
  }

  // ---------- Detail panel sections ----------

  // One primary action; keep candidate grid, one-by-one labeling, and library links directly visible.
  function NextAction({ tag, stage, quality, onSeed, onSuggest, onLabel, onTrain, onGo, onOpenLibrary, training }) {
    const sug = tag.suggestion_count || 0;
    const review = quality ? quality.review_queue_count || 0 : 0;
    let primary = "label", label = "逐張標記", action = onLabel;
    if (stage.key === "training" || training) { primary = "train"; action = onTrain; label = "訓練中…"; }
    else if (stage.key === "stale") { primary = "train"; action = onTrain; label = "重新訓練"; }
    else if (sug) { primary = "suggest"; action = onSuggest; label = `確認新照片 · ${sug}`; }
    else if (stage.key === "start" || stage.key === "learning") {
      primary = "seed"; action = onSeed; label = stage.key === "start" ? "找第一批候選" : "格狀補標候選";
    } else if (stage.key === "untrained") { primary = "train"; action = onTrain; label = "訓練分類器"; }

    return html`
      <div class="v2t-actions">
        <button type="button" class="btn-primary" disabled=${training || stage.key === "training"} onClick=${action}>${label}</button>
        ${primary !== "seed" ? html`
          <button type="button" class="btn-secondary small" onClick=${onSeed}>${tr("候選格狀標記")}</button>` : null}
        ${primary !== "label" ? html`
          <button type="button" class="btn-secondary small" onClick=${onLabel}>${tr("逐張標記")}</button>` : null}
        ${sug && primary !== "suggest" ? html`
          <button type="button" class="btn-secondary small" onClick=${onSuggest}>確認新照片 · ${sug}</button>` : null}
        ${review ? html`
          <button type="button" class="btn-secondary small" onClick=${() => onGo && onGo("review")}>覆核 · ${review}</button>` : null}
        ${tag.n_matching != null ? html`
          <button type="button" class="btn-ghost small v2t-matching"
                  onClick=${() => onOpenLibrary && onOpenLibrary({ filters: { [tag.id]: "and" } })}>${tr("在圖庫查看")} ${countText(tag)} ↗</button>` : null}
      </div>`;
  }

  function TagMetrics({ tag, stage, quality, onOpenLibrary }) {
    const pos = posCount(tag), neg = negCount(tag);
    const posMissing = Math.max(0, MIN_PER_CLASS - pos);
    const negMissing = Math.max(0, MIN_PER_CLASS - neg);
    const autoOn = quality && quality.auto_hi != null;
    const prec = tag.validation_precision;
    return html`
      <div class="v2t-metrics">
        <div class="v2t-metric">
          <span class="v2t-metric-k">${tr("符合標記")}</span>
          <b class="is-pos">${pos}</b>
          <small>${posMissing ? `還差 ${posMissing} 張` : "已達門檻"}</small>
        </div>
        <div class="v2t-metric">
          <span class="v2t-metric-k">${tr("不符合標記")}</span>
          <b class="is-neg">${neg}</b>
          <small>${negMissing ? `還差 ${negMissing} 張` : "已達門檻"}</small>
        </div>
        <button type="button" class="v2t-metric v2t-metric-btn" disabled=${tag.n_matching == null}
                onClick=${() => tag.n_matching != null && onOpenLibrary && onOpenLibrary({ filters: { [tag.id]: "and" } })}>
          <span class="v2t-metric-k">${tr("圖庫符合")}</span>
          <b>${tag.n_matching != null ? tag.n_matching.toLocaleString() : "—"}</b>
          <small>${tag.n_matching != null ? "點一下前往圖庫 ↗" : "訓練後自動打分"}</small>
        </button>
        <div class="v2t-metric">
          <span class="v2t-metric-k">${tr("模型狀態")}</span>
          <b>${prec != null ? `精確率 ${pct(prec)}` : stage.label}</b>
          <small>${autoOn ? "自動貼標已開啟" : tag.validation_recall != null ? `召回率 ${pct(tag.validation_recall)}` : (needText(tag) || "可開始訓練")}</small>
        </div>
      </div>`;
  }

  function Accuracy({ tag }) {
    const p = tag.validation_precision, r = tag.validation_recall;
    if (p == null) return null;
    return html`
      <div class="v2t-sub">
        人工校準資料的精確率 <b>${pct(p)}</b>${r != null ? html` · 召回率 <b>${pct(r)}</b>` : null}。
        <span class="mutetext">（${tag.n_calibration || 0} 個未參與訓練的人工標記；證據不足時維持人工確認）</span>
      </div>`;
  }

  function Prompts({ tag, onSave, inputRef, onGo, initialOpen }) {
    const list = tag.prompts && tag.prompts.length ? tag.prompts : tag.prompt ? [tag.prompt] : [];
    const signature = JSON.stringify(list);
    const [draft, setDraft] = useState(list.join("\n"));
    const [busy, setBusy] = useState(false);
    const detailsRef = useRef(null);
    useEffect(() => { setDraft(list.join("\n")); }, [tag.id, signature]);
    useEffect(() => {
      if (!initialOpen || !detailsRef.current) return;
      detailsRef.current.open = true;
      inputRef.current && inputRef.current.focus();
    }, [initialOpen]);
    const save = async (e) => {
      e.preventDefault(); setBusy(true);
      try {
        const prompts = [...new Set(draft.split("\n").map(p => p.trim()).filter(Boolean))];
        await onSave(prompts);
      } finally { setBusy(false); }
    };
    return html`
      <details class="v2t-disclosure" ref=${detailsRef}>
        <summary>
          <span>搜尋描述</span>
          <span class="v2t-summary-meta">${list.length ? list.slice(0, 2).join(" · ") + (list.length > 2 ? ` 等 ${list.length} 句` : "") : "使用標籤名稱"}</span>
          ${tag.prompt_warning ? html`<span class="v2t-warntext">需調整</span>` : null}
        </summary>
        <div class="v2t-disclosure-body">
          <form class="v2t-prompts-form" onSubmit=${save}>
            <label>描述<textarea ref=${inputRef} rows="3" value=${draft} aria-label="搜尋描述"
              placeholder=${tag.name} disabled=${busy} onInput=${e => setDraft(e.target.value)} /></label>
            <div class="v2t-prompt-actions"><span class="mutetext">每行一句${!list.length ? " · 留空使用名稱" : ""}</span>
              <button type="submit" class="btn-secondary small" disabled=${busy}>${busy ? "儲存中…" : "儲存描述"}</button></div>
          </form>
        </div>
      </details>`;
  }

  function Examples({ tag, examples, limit, onMore, error, onRetry, onRemove, onInspect }) {
    const [kind, setKind] = useState("pos");
    const list = examples ? (kind === "pos" ? examples.positive : examples.negative) : null;
    const total = kind === "pos" ? posCount(tag) : negCount(tag);
    const hasMore = list && total > list.length && limit < 60;
    return html`
      <section class="v2t-examples" aria-label="已標記範例">
        <div class="v2t-examples-head">
          <h3>${tr("已標記範例")}</h3>
          <div class="v2t-example-tabs" role="group" aria-label="範例類別">
            <button type="button" aria-pressed=${kind === "pos"} onClick=${() => setKind("pos")}>
              <span class="v2t-dot is-ok"></span>符合 ${posCount(tag)}
            </button>
            <button type="button" aria-pressed=${kind === "neg"} onClick=${() => setKind("neg")}>
              <span class="v2t-dot is-bad"></span>不符合 ${negCount(tag)}
            </button>
          </div>
        </div>
        ${error ? html`<div class="v2t-note v2t-note-warn" role="alert">${error}<button type="button" class="btn-secondary small" onClick=${onRetry}>重試</button></div>`
          : !list ? html`<div class="v2o-loading">載入中…</div>` : html`
          <div class=${"v2t-strip v2t-strip-" + kind}>
            ${list.map(x => html`
              <div key=${x.image_id} class="v2t-ex" title=${`${x.name} · 點一下放大檢視`}>
                <button type="button" class="v2t-ex-imgbtn" aria-label=${`檢視 ${x.name}`}
                        onClick=${() => onInspect && onInspect(x, list)}>
                  <img src=${imageThumbUrl(x.image_id, x)} loading="lazy" alt=${x.name} />
                </button>
                ${x.source === "exclusive" ? html`<span class="v2t-ex-auto">互斥</span>` : null}
                <button type="button" class="v2t-ex-x" aria-label=${`移除「${x.name}」這筆標記`} title="移除標記"
                  onClick=${(e) => { e.stopPropagation(); onRemove(x); }}>×</button>
              </div>`)}
            ${!list.length ? html`<span class="mutetext v2t-strip-empty">尚無${kind === "pos" ? "符合" : "不符合"}的照片標記</span>` : null}
          </div>
          ${hasMore ? html`
            <div>
              <button type="button" class="btn-ghost small" onClick=${onMore}>
                ${tr("顯示更多（目前 {shown} / {total}）", { shown: list.length, total })}
              </button>
            </div>` : null}`}
      </section>`;
  }

  function Advanced({ tag, quality, error, onRetry, toast, onChanged, onTrain, training }) {
    const [hi, setHi] = useState("");
    const [lo, setLo] = useState("");
    const autoOn = quality && quality.auto_hi != null;
    useEffect(() => {
      if (!quality) return;
      setHi(quality.auto_hi != null ? String(quality.auto_hi) : "0.9");
      setLo(quality.auto_lo != null ? String(quality.auto_lo) : "0.6");
    }, [quality && quality.auto_hi, quality && quality.auto_lo, tag.id]);   // eslint-disable-line

    const saveAuto = async () => {
      const h = parseFloat(hi), l = parseFloat(lo);
      if (!(l >= 0 && h <= 1 && l <= h)) { toast("門檻要在 0～1 之間，而且「送覆核」不能高於「直接貼上」"); return; }
      try { await patch(`/api/tags/${tag.id}`, { auto_hi: h, auto_lo: l }); onChanged(); toast("自動貼標門檻已儲存"); }
      catch (e) { toast(e.message); }
    };
    const toggleAuto = async () => {
      try {
        if (autoOn) {
          if (!await window.v2Confirm({ title: "關閉自動貼標", message: `關掉「${tag.name}」的自動貼標？已經貼上的不受影響，可以用「撤銷自動貼上的標記」清掉。`, confirmLabel: "關閉" })) return;
          await del(`/api/tags/${tag.id}/auto-organize`);
        } else {
          await patch(`/api/tags/${tag.id}`, { auto_hi: 0.9, auto_lo: 0.6 });
        }
        onChanged();
      } catch (e) { toast(e.message); }
    };
    const clearAuto = async () => {
      if (!await window.v2Confirm({ title: "撤銷自動貼標", message: `撤銷「${tag.name}」所有自動貼上的標記？你手動標的和在覆核按過的不受影響。`, confirmLabel: "撤銷", danger: true })) return;
      try { const r = await del(`/api/labels/auto?tag_id=${tag.id}`); toast(`已撤銷 ${r.count} 筆自動標記`); onChanged(); }
      catch (e) { toast(e.message); }
    };

    const q = quality;
    const rows = q ? [
      ["標記", `是 ${q.n_pos} · 不是 ${q.n_neg} · 不確定 ${q.n_uncertain}`],
      ["互斥自動補的反例", q.exclusive_neg_ratio != null ? `佔反例的 ${pct(q.exclusive_neg_ratio)}` : "—"],
      ["驗證（校準集）", q.validation_precision != null ? `精確率 ${pct(q.validation_precision)} · 召回率 ${pct(q.validation_recall)}` : "—"],
      ["測試集", q.test_precision != null ? `精確率 ${pct(q.test_precision)} · 召回率 ${pct(q.test_recall)}` : "—"],
      ["資料切分", `訓練 ${q.n_train} · 校準 ${q.n_calibration} · 測試 ${q.n_test}`],
      ["判定門檻", q.gate_threshold != null ? q.gate_threshold.toFixed(3) : "—"],
      ["目前分數分佈", `高 ${q.score_buckets.high} · 中 ${q.score_buckets.mid} · 低 ${q.score_buckets.low}`],
      ["上次訓練", q.trained_at ? q.trained_at.slice(0, 16).replace("T", " ") : "還沒訓練"],
      ["狀態代碼", `${q.gate_status}${q.gate_reason ? ` · ${q.gate_reason}` : ""}`],
      ["DINO", `${q.dino_mode || "off"}${q.dino_available ? "" : "（未提供）"}`],
    ] : [];

    return html`
      <details class="v2t-disclosure v2t-adv">
        <summary>
          <span>${tr("自動貼標與進階數據")}</span>
          <span class="v2t-summary-meta">${autoOn ? "自動貼標已開啟" : "未開啟自動貼標"}</span>
        </summary>
          <div class="v2t-adv-body">
            ${error ? html`<div class="v2t-note v2t-note-warn" role="alert">${error}<button type="button" class="btn-secondary small" onClick=${onRetry}>重試</button></div>`
              : !q ? html`<div class="v2o-loading"><span class="loading-indicator"><i></i>載入中…</span></div>` : html`
              <div class="v2t-auto">
                <label class="v2t-switch">
                  <input type="checkbox" checked=${autoOn} onChange=${toggleAuto} />
                  <span>自動貼標</span>
                </label>
                <div class="v2t-sub">
                  高分自動貼標，中等分數送覆核。
                  ${autoOn && !q.auto_label_allowed ? html` <span class="v2t-warntext">暫停 · 待獨立人工驗證</span>` : null}
                </div>
                ${autoOn ? html`
                  <div class="v2t-auto-row">
                    <label>直接貼上 ≥ <input type="number" min="0" max="1" step="0.01" value=${hi} onInput=${(e) => setHi(e.target.value)} /></label>
                    <label>送覆核 ≥ <input type="number" min="0" max="1" step="0.01" value=${lo} onInput=${(e) => setLo(e.target.value)} /></label>
                    <button type="button" class="btn-secondary small" onClick=${saveAuto}>儲存門檻</button>
                    <button type="button" class="btn-ghost small" onClick=${clearAuto}>撤銷自動貼上的標記</button>
                  </div>` : null}
              </div>
              <${Accuracy} tag=${tag} />
              <dl class="v2t-stats">
                ${rows.map(([k, v]) => html`<${React.Fragment} key=${k}><dt>${k}</dt><dd>${v}</dd><//>`)}
              </dl>
              <div><button type="button" class="btn-secondary small" disabled=${training || posCount(tag) < MIN_PER_CLASS || negCount(tag) < MIN_PER_CLASS}
                onClick=${onTrain}>${training ? "訓練中…" : "重新訓練"}</button></div>`}
          </div>
      </details>`;
  }

  function GroupSettings({ tag, exclusiveGroups, reloadExclusive, refreshTags, toast }) {
    const [busy, setBusy] = useState(false);
    const group = tag.group_name;
    const exclusive = exclusiveGroups.includes(group);
    if (!group) return null;
    const toggle = async () => {
      setBusy(true);
      try { await post("/api/tags/exclusive-groups", { group, exclusive: !exclusive }); await reloadExclusive(); }
      catch (e) { toast(e.message); }
      finally { setBusy(false); }
    };
    const revert = async () => {
      if (!await window.v2Confirm({ title: "撤銷互斥自動標記", message: `撤銷「${group}」的互斥自動標記？手動標記會保留。`, confirmLabel: "撤銷", danger: true })) return;
      setBusy(true);
      try { const r = await del(`/api/labels/exclusive?group=${encodeURIComponent(group)}`); await refreshTags(); toast(`已撤銷 ${r.count} 筆`); }
      catch (e) { toast(e.message); }
      finally { setBusy(false); }
    };
    return html`<details class="v2t-disclosure"><summary>
      <span>${tr("群組設定")}</span>
      <span class="v2t-summary-meta">${group}${exclusive ? " · 互斥" : ""}</span>
    </summary>
      <div class="v2t-disclosure-body">
        <label class="v2t-switch"><input type="checkbox" checked=${exclusive} disabled=${busy} onChange=${toggle} />互斥標籤</label>
        <span class="mutetext">符合一個標籤時，其餘自動記為不符合；保留手動標記。</span>
        ${exclusive ? html`<div><button type="button" class="btn-ghost small" disabled=${busy} onClick=${revert}>撤銷互斥自動標記</button></div>` : null}
      </div></details>`;
  }

  // ---------- Detail panel ----------

  function TagDetail({ tag, tags, groups, toast, refreshTags, onGo, onOpenLibrary, onSeed, onSuggest, onDeleted,
                       initialPromptsOpen, exclusiveGroups, reloadExclusive }) {
    const stage = tagStage(tag);
    const [examples, setExamples] = useState(null);
    const [exampleLimit, setExampleLimit] = useState(12);
    const [examplesError, setExamplesError] = useState(null);
    const [quality, setQuality] = useState(null);
    const [qualityError, setQualityError] = useState(null);
    const [editingName, setEditingName] = useState(false);
    const [nameDraft, setNameDraft] = useState(tag.name);
    const [newGroup, setNewGroup] = useState(null);      // null = not typing a new group name
    const [menu, setMenu] = useState(false);
    const [training, setTraining] = useState(false);
    const [promptsOpen, setPromptsOpen] = useState(!!initialPromptsOpen);
    const [inspect, setInspect] = useState(null);        // { item, list }
    const promptInput = useRef(null);
    const labelSig = `${posCount(tag)}/${negCount(tag)}`;

    useEffect(() => {
      setEditingName(false); setNewGroup(null); setMenu(false); setNameDraft(tag.name);
      setExampleLimit(12); setInspect(null); setPromptsOpen(!!initialPromptsOpen);
    }, [tag.id, initialPromptsOpen]);   // eslint-disable-line
    const loadExamples = useCallback(async () => {
      try { setExamplesError(null); setExamples(await api(`/api/tags/${tag.id}/examples?limit=${exampleLimit}`)); }
      catch (e) { setExamplesError(e.message || "載入範例失敗"); setExamples({ positive: [], negative: [] }); }
    }, [tag.id, exampleLimit]);
    const loadQuality = useCallback(async () => {
      try { setQualityError(null); const rows = await api(`/api/tags/quality?tag_id=${tag.id}`); setQuality(rows[0] || null); }
      catch (e) { setQualityError(e.message || "載入品質資訊失敗"); setQuality(null); }
    }, [tag.id]);
    useEffect(() => { setExamples(null); setExamplesError(null); setQuality(null); setQualityError(null); }, [tag.id]);
    useEffect(() => { loadExamples(); }, [loadExamples, labelSig]);
    useEffect(() => { loadQuality(); }, [loadQuality, labelSig, tag.gate_status]);

    const patchTag = async (body) => {
      try { await patch(`/api/tags/${tag.id}`, body); await refreshTags(); return true; }
      catch (e) { toast(e.message); return false; }
    };
    const saveName = async () => {
      const v = nameDraft.trim();
      setEditingName(false);
      if (v && v !== tag.name) await patchTag({ name: v });
      else setNameDraft(tag.name);
    };
    const changeGroup = (v) => {
      if (v === "__new__") { setNewGroup(""); return; }
      if (v !== (tag.group_name || "")) patchTag({ group: v });
    };
    const saveNewGroup = async (e) => {
      e.preventDefault();
      const v = (newGroup || "").trim();
      setNewGroup(null);
      if (v) await patchTag({ group: v });
    };
    const removeTag = async () => {
      setMenu(false);
      if (!await window.v2Confirm({ title: "刪除標籤", message: `刪除標籤「${tag.name}」？它的標記與學到的東西會一起移除，磁碟上的照片不受影響。`, confirmLabel: "刪除", danger: true })) return;
      try { await del(`/api/tags/${tag.id}`); await refreshTags(); onDeleted(); }
      catch (e) { toast(e.message); }
    };
    const train = async () => {
      setTraining(true);
      try { await post(`/api/tags/${tag.id}/train`); toast(`「${tag.name}」學好了`); }
      catch (e) { toast(e.message); }
      finally { setTraining(false); refreshTags(); loadQuality(); }
    };
    const removeExample = async (x) => {
      try {
        await del(`/api/labels/${x.image_id}/${tag.id}`);
        toast(`已移除「${x.name}」這筆標記`);
        refreshTags();
        loadExamples();
      } catch (e) { toast(e.message); }
    };
    const onLabel = () => onGo && onGo("label", String(tag.id));
    const groupNames = groups.map(g => g.name).filter(Boolean);

    return html`
      <section class="v2t-detail" aria-label=${`標籤「${tag.name}」`}>
        <header class="v2t-head">
          ${editingName ? html`
            <input class="v2t-name-input" value=${nameDraft} autoFocus aria-label="標籤名稱"
                   onInput=${(e) => setNameDraft(e.target.value)} onBlur=${saveName}
                   onKeyDown=${(e) => { if (e.key === "Enter") e.target.blur(); if (e.key === "Escape") { setNameDraft(tag.name); setEditingName(false); } }} />`
          : html`
            <button type="button" class="v2t-name" title="點一下改名" onClick=${() => setEditingName(true)}>
              <span>${tag.name}</span><span class="v2t-name-pen" aria-hidden="true">✎</span>
            </button>`}
          ${newGroup != null ? html`
            <form class="v2t-newgroup" onSubmit=${saveNewGroup}>
              <input value=${newGroup} autoFocus placeholder="新群組名稱" aria-label="新群組名稱"
                     onInput=${(e) => setNewGroup(e.target.value)}
                     onKeyDown=${(e) => { if (e.key === "Escape") setNewGroup(null); }} />
              <button type="submit" class="btn-secondary small">確定</button>
            </form>`
          : html`
            <select class="v2t-groupsel" aria-label="群組" value=${tag.group_name || ""}
                    onChange=${(e) => changeGroup(e.target.value)}>
              <option value="">未分組</option>
              ${groupNames.map(g => html`<option key=${g} value=${g}>${g}</option>`)}
              <option value="__new__">＋ 新群組…</option>
            </select>`}
          <span class="v2t-head-right">
            <span class=${"v2t-stage-pill is-" + stage.tone}>
              <span class=${"v2t-dot is-" + stage.tone}></span>${stage.label}
            </span>
            <span class="v2t-menuwrap">
              <button type="button" class="btn-ghost small" aria-haspopup="menu" aria-expanded=${menu}
                      aria-label=${`「${tag.name}」更多操作`} onClick=${() => setMenu(v => !v)}>⋯</button>
              <${Popover} open=${menu} onClose=${() => setMenu(false)} label="標籤操作">
                <button type="button" role="menuitem" onClick=${() => { setMenu(false); setEditingName(true); }}>重新命名</button>
                <button type="button" role="menuitem" onClick=${() => { setMenu(false); onSeed(); }}>候選格狀標記</button>
                <button type="button" role="menuitem" onClick=${() => { setMenu(false); onLabel(); }}>逐張標記</button>
                <button type="button" role="menuitem" class="v2o-menu-danger" onClick=${removeTag}>刪除標籤</button>
              <//>
            </span>
          </span>
        </header>

        <${PromptWarning} warning=${tag.prompt_warning} onGo=${onGo}
          onAddEnglish=${() => { setPromptsOpen(true); setTimeout(() => promptInput.current && promptInput.current.focus(), 40); }} />

        <${TagMetrics} tag=${tag} stage=${stage} quality=${quality} onOpenLibrary=${onOpenLibrary} />

        <${NextAction} tag=${tag} stage=${stage} quality=${quality} training=${training}
          onSeed=${onSeed} onSuggest=${onSuggest} onLabel=${onLabel} onTrain=${train} onGo=${onGo} onOpenLibrary=${onOpenLibrary} />

        <${Examples} tag=${tag} examples=${examples} limit=${exampleLimit}
          onMore=${() => setExampleLimit(60)}
          error=${examplesError} onRetry=${loadExamples} onRemove=${removeExample}
          onInspect=${(item, list) => setInspect({
            item: { ...item, id: item.image_id },
            list: list.map(x => ({ ...x, id: x.image_id })),
          })} />
        <${Prompts} tag=${tag} inputRef=${promptInput} onGo=${onGo} initialOpen=${promptsOpen}
          onSave=${async (list) => { if (await patchTag({ prompts: list })) toast("描述已儲存"); }} />
        <${Advanced} tag=${tag} quality=${quality} error=${qualityError} onRetry=${loadQuality} toast=${toast} training=${training || stage.key === "training"} onTrain=${train}
          onChanged=${() => { loadQuality(); refreshTags(); }} />
        <${GroupSettings} tag=${tag} exclusiveGroups=${exclusiveGroups} reloadExclusive=${reloadExclusive}
          refreshTags=${refreshTags} toast=${toast} />

        ${inspect ? html`
          <${DetailModal} imageId=${inspect.item.id} tags=${tags || []} toast=${toast}
            items=${inspect.list}
            onStep=${(delta) => {
              const list = inspect.list || [];
              const at = list.findIndex(x => x.id === inspect.item.id);
              if (at < 0 || !list.length) return;
              setInspect({ item: list[(at + delta + list.length) % list.length], list });
            }}
            onClose=${() => setInspect(null)}
            onLabeled=${() => { refreshTags(); loadExamples(); }}
            onTrashed=${() => { setInspect(null); refreshTags(); loadExamples(); }} />` : null}
      </section>`;
  }

  // ---------- Left list ----------

  function GroupHeader({ group, collapsed, onToggle, exclusive, toast, refreshTags, reloadExclusive, onAddHere }) {
    const [menu, setMenu] = useState(false);
    const [renaming, setRenaming] = useState(null);
    const named = group.name !== UNGROUPED;
    const rename = async (e) => {
      e.preventDefault();
      const v = (renaming || "").trim();
      setRenaming(null);
      if (!v || v === group.name) return;
      try { await post("/api/tags/rename-group", { old: group.name, new: v }); refreshTags(); }
      catch (err) { toast(err.message); }
    };
    const dissolve = async () => {
      setMenu(false);
      if (!await window.v2Confirm({ title: "解散群組", message: `解散群組「${group.name}」？底下的標籤會移到「未分組」，標籤本身不受影響。`, confirmLabel: "解散", danger: true })) return;
      try { await post("/api/tags/rename-group", { old: group.name, new: "" }); refreshTags(); reloadExclusive(); }
      catch (err) { toast(err.message); }
    };
    const toggleExclusive = async () => {
      setMenu(false);
      try { await post("/api/tags/exclusive-groups", { group: group.name, exclusive: !exclusive }); reloadExclusive(); }
      catch (err) { toast(err.message); }
    };
    const revertExclusive = async () => {
      setMenu(false);
      if (!await window.v2Confirm({ title: "撤銷互斥反例", message: `撤銷群組「${group.name}」所有自動補上的「不是」？你手動標的不受影響。`, confirmLabel: "撤銷", danger: true })) return;
      try { const r = await del(`/api/labels/exclusive?group=${encodeURIComponent(group.name)}`); toast(`已撤銷 ${r.count} 筆自動補的反例`); refreshTags(); }
      catch (err) { toast(err.message); }
    };

    if (renaming != null) return html`
      <form class="v2t-gh v2t-gh-edit" onSubmit=${rename}>
        <input value=${renaming} autoFocus aria-label="群組名稱" onInput=${(e) => setRenaming(e.target.value)}
               onBlur=${rename} onKeyDown=${(e) => { if (e.key === "Escape") setRenaming(null); }} />
      </form>`;
    return html`
      <div class="v2t-gh">
        <button type="button" class="v2t-gh-toggle" aria-expanded=${!collapsed} onClick=${onToggle}>
          <span class="v2t-caret" aria-hidden="true">${collapsed ? "▸" : "▾"}</span>
          <span class="v2t-gh-name">${named ? group.name : "未分組"}</span>
          ${exclusive ? html`<span class="v2t-gh-excl" title="互斥：一張照片只會是其中一種">互斥</span>` : null}
          <span class="v2t-gh-n">${group.tags.length}</span>
        </button>
        ${named ? html`
          <span class="v2t-menuwrap">
            <button type="button" class="btn-ghost small v2t-gh-more" aria-haspopup="menu" aria-expanded=${menu}
                    aria-label=${`群組「${group.name}」操作`} onClick=${() => setMenu(v => !v)}>⋯</button>
            <${Popover} open=${menu} onClose=${() => setMenu(false)} label="群組操作">
              <button type="button" role="menuitem" onClick=${() => { setMenu(false); onAddHere(); }}>在這個群組新增標籤</button>
              <button type="button" role="menuitem" onClick=${() => { setMenu(false); setRenaming(group.name); }}>重新命名</button>
              <button type="button" role="menuitemcheckbox" aria-checked=${exclusive} onClick=${toggleExclusive}
                      title="標了其中一個為「是」，同群組其他標籤自動記為「不是」（不會蓋掉你手動標的）">
                ${exclusive ? "✓ " : ""}一張只會是其中一種（互斥）
              </button>
              ${exclusive ? html`<button type="button" role="menuitem" onClick=${revertExclusive}>撤銷自動補的「不是」</button>` : null}
              <button type="button" role="menuitem" class="v2o-menu-danger" onClick=${dissolve}>解散群組</button>
            <//>
          </span>` : null}
      </div>`;
  }

  function TagList({ groups, allTags, selId, onSelect, query, setQuery, onNew, exclusiveGroups, toast, refreshTags,
                     reloadExclusive, newActive }) {
    const [collapsed, setCollapsed] = useState(() => {
      try { return JSON.parse(localStorage.getItem("lis.organize.collapsed") || "[]"); } catch (e) { return []; }
    });
    const [filter, setFilter] = useState("all");   // all | todo | ready
    const toggle = (g) => setCollapsed(prev => {
      const next = prev.includes(g) ? prev.filter(x => x !== g) : [...prev, g];
      try { localStorage.setItem("lis.organize.collapsed", JSON.stringify(next)); } catch (e) {}
      return next;
    });
    const q = query.trim().toLowerCase();
    const matchesFilter = (t) => {
      if (filter === "todo") return tagNeedsAttention(t);
      if (filter === "ready") return ["watch", "usable"].includes(tagStage(t).key);
      return true;
    };
    const visible = groups.map(g => ({
      ...g,
      tags: g.tags.filter(t => matchesFilter(t) && (!q || t.name.toLowerCase().includes(q)
        || (t.group_name || "").toLowerCase().includes(q)
        || (t.prompts || []).some(p => p.toLowerCase().includes(q)))),
    })).filter(g => g.tags.length || (!q && filter === "all" && g.name !== UNGROUPED));
    const flat = visible.flatMap(g => (q || filter !== "all" || !collapsed.includes(g.name)) ? g.tags : []);
    const todoCount = allTags.filter(tagNeedsAttention).length;
    const readyCount = allTags.filter(t => ["watch", "usable"].includes(tagStage(t).key)).length;

    const onKey = (e) => {
      if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
      if (e.target.tagName === "INPUT") return;
      e.preventDefault();
      const i = flat.findIndex(t => t.id === selId);
      const next = flat[Math.max(0, Math.min(flat.length - 1, i + (e.key === "ArrowDown" ? 1 : -1)))];
      if (next) {
        onSelect(next.id);
        requestAnimationFrame(() => {
          const el = document.querySelector(`.v2t-row[data-id="${next.id}"]`);
          if (el) el.focus();
        });
      }
    };

    return html`
      <nav class="v2t-list" aria-label="標籤" onKeyDown=${onKey}>
        <div class="v2t-list-top">
          <input type="search" placeholder=${tr("搜尋標籤或描述…")} value=${query} aria-label=${tr("搜尋標籤")}
                 onInput=${(e) => setQuery(e.target.value)} />
          <button type="button" class=${"btn-secondary small v2t-new" + (newActive ? " is-active" : "")}
            aria-label=${tr("新增標籤")} title=${tr("新增標籤")} onClick=${() => onNew("")}>＋</button>
        </div>
        <div class="v2t-list-filters" role="group" aria-label=${tr("篩選標籤狀態")}>
          ${[
            ["all", tr("全部"), allTags.length],
            ["todo", tr("待處理"), todoCount],
            ["ready", tr("已可用"), readyCount],
          ].map(([k, lbl, n]) => html`
            <button key=${k} type="button" class=${"v2t-fpill" + (filter === k ? " on" : "")}
                    aria-pressed=${filter === k} onClick=${() => setFilter(k)}>
              ${lbl} <span>${n}</span>
            </button>`)}
        </div>
        <div class="v2t-list-body">
          ${visible.map(g => {
            const isCollapsed = !q && filter === "all" && collapsed.includes(g.name);
            return html`
              <div key=${g.name || "__ungrouped"} class="v2t-group">
                <${GroupHeader} group=${g} collapsed=${isCollapsed} onToggle=${() => toggle(g.name)}
                  exclusive=${exclusiveGroups.includes(g.name)} toast=${toast} refreshTags=${refreshTags}
                  reloadExclusive=${reloadExclusive} onAddHere=${() => onNew(g.name)} />
                ${isCollapsed ? null : g.tags.map(t => {
                  const st = tagStage(t);
                  const sug = t.suggestion_count || 0;
                  return html`
                    <button key=${t.id} type="button" data-id=${t.id}
                            class=${"v2t-row" + (t.id === selId && !newActive ? " is-sel" : "")}
                            aria-current=${t.id === selId && !newActive ? "true" : null}
                            onClick=${() => onSelect(t.id)}>
                      <span class=${"v2t-dot is-" + (sug ? "accent" : st.tone)} aria-hidden="true"></span>
                      <span class="v2t-row-main">
                        <span class="v2t-row-name">${t.name}</span>
                      </span>
                      <span class=${"v2t-row-state" + (sug ? " has-suggestions" : "")} title=${st.label}>
                        ${sug ? `新 ${sug}` : t.n_matching != null && ["usable", "watch"].includes(st.key) ? countText(t) : st.label}</span>
                      ${t.prompt_warning ? html`<span class="v2t-row-warn" title="描述全是中文，目前的主模型看不太懂" aria-label="描述有問題">!</span>` : null}
                    </button>`;
                })}
              </div>`;
          })}
          ${!visible.length ? html`
            <div class="v2t-list-empty mutetext">
              ${q ? `沒有符合「${query}」的標籤` : filter === "todo" ? "目前沒有待處理的標籤" : "尚未有可用的標籤"}
            </div>` : null}
        </div>
        <span class="v2t-list-foot">${tr("共 {n} 個標籤 · {ready} 個可用", { n: allTags.length, ready: readyCount })}</span>
      </nav>`;
  }

  // ---------- Shell ----------

  window.V2OrganizeTags = function V2OrganizeTags({ tags, refreshTags, toast, onGo, onOpenLibrary }) {
    const [selId, setSelId] = useState(() => {
      try { return Number(localStorage.getItem(SEL_KEY)) || null; } catch (e) { return null; }
    });
    // detail | new | seed | suggest
    const [mode, setMode] = useState(() => {
      const m = window.__lisOrganizeTagMode;
      window.__lisOrganizeTagMode = null;
      return m === "seed" || m === "suggest" || m === "new" ? m : "detail";
    });
    const [newGroup, setNewGroup] = useState("");
    const [query, setQuery] = useState("");
    const [exclusiveGroups, setExclusiveGroups] = useState([]);
    const [promptsOpen, setPromptsOpen] = useState(false);
    const groups = useMemo(() => groupList(tags), [tags]);
    const ordered = useMemo(() => groups.flatMap(g => g.tags), [groups]);

    const reloadExclusive = useCallback(async () => {
      try { setExclusiveGroups(await api("/api/tags/exclusive-groups")); } catch (e) {}
    }, []);
    useEffect(() => { reloadExclusive(); }, [reloadExclusive]);

    const select = useCallback((id) => {
      setSelId(id);
      setMode("detail");
      setPromptsOpen(false);
      try { localStorage.setItem(SEL_KEY, String(id)); } catch (e) {}
    }, []);
    const tag = tags.find(t => t.id === selId) || ordered[0] || null;

    // While any tag is training, poll every 3s so status transitions automatically from training to usable.
    const anyTraining = tags.some(t => t.gate_status === "training");
    useEffect(() => {
      if (!anyTraining) return;
      const id = setInterval(refreshTags, 3000);
      return () => clearInterval(id);
    }, [anyTraining, refreshTags]);

    const openNew = (g) => { setNewGroup(g || ""); setMode("new"); };
    const showNew = mode === "new" || !tags.length;

    let pane;
    if (showNew) {
      pane = html`<${NewTagView} key=${"new-" + newGroup} tags=${tags} groups=${groups} toast=${toast}
        refreshTags=${refreshTags} defaultGroup=${newGroup}
        onCancel=${tags.length ? () => setMode("detail") : null}
        onCreated=${(id) => select(id)} />`;
    } else if (tag && mode === "seed") {
      pane = html`<${SeedView} key=${"seed-" + tag.id} tag=${tag} tags=${tags} toast=${toast} refreshTags=${refreshTags} onGo=${onGo}
        onBack=${() => setMode("detail")}
        onEditPrompts=${() => {
          setMode("detail");
          setPromptsOpen(true);
        }} />`;
    } else if (tag && mode === "suggest") {
      pane = html`<${SuggestView} key=${"sug-" + tag.id} tag=${tag} tags=${tags} toast=${toast} refreshTags=${refreshTags}
        onBack=${() => setMode("detail")} />`;
    } else if (tag) {
      pane = html`<${TagDetail} key=${"detail-" + tag.id} tag=${tag} tags=${tags} groups=${groups} toast=${toast}
        refreshTags=${refreshTags} onGo=${onGo} onOpenLibrary=${onOpenLibrary}
        initialPromptsOpen=${promptsOpen} exclusiveGroups=${exclusiveGroups} reloadExclusive=${reloadExclusive}
        onSeed=${() => setMode("seed")} onSuggest=${() => setMode("suggest")}
        onDeleted=${() => setSelId(id => id === tag.id ? null : id)} />`;
    }

    return html`
      <div class=${"v2t" + (tags.length ? "" : " v2t-empty")}>
        ${tags.length ? html`<${TagList} groups=${groups} allTags=${tags} selId=${tag ? tag.id : null} onSelect=${select}
          query=${query} setQuery=${setQuery} onNew=${openNew} newActive=${showNew}
          exclusiveGroups=${exclusiveGroups} toast=${toast} refreshTags=${refreshTags}
          reloadExclusive=${reloadExclusive} />` : null}
        <div class="v2t-pane">${pane}</div>
      </div>`;
  };
})();
