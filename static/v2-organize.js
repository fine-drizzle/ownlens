/* Organize view for the v2 UI.
   window.OrganizeView({ tab, onTab, tags, refreshTags, toast, onGo, onTrashChanged, trashCount })
   Uses the same left sub-navigation pattern as Settings for three tools:
     Tags       — list + detail panel in v2-organize-tags.js (window.V2OrganizeTags).
     Duplicates — conservative grouping from /api/duplicate-review with category filter, quality
                  badges, and multi-keep selection: only exact content-hash duplicates enter batch
                  cleanup; similar groups allow keeping one or more items per group.
     Trash      — backed by /api/trash with search, media-type filter, sorting, and bulk restore.
   app.js helpers (Icon / api / post / del / fmtBytes / fmtTime / imageThumbUrl / VideoThumbnail)
   are resolved at render time (loaded before app.js, same as composition.js). */
(() => {
  const { useState, useEffect, useCallback, useMemo, useRef } = React;
  const html = htm.bind(React.createElement);

  const groupKey = (group) => group.items.map(item => item.id).join(",");
  const chosenKeepers = (group, selected) => {
    const key = groupKey(group);
    const ids = new Set(group.items.map(item => item.id));
    const saved = (selected[key] || []).filter(id => ids.has(id));
    return saved.length ? saved : [group.items[0].id];
  };
  const exactBulkGroups = (group, keptIds) => {
    const requests = [];
    for (const cluster of group.exact_clusters || []) {
      if (cluster.length < 2) continue;
      const clusterKeeper = cluster.find(id => keptIds.includes(id)) || cluster[0];
      const copyIds = cluster.filter(id => id !== clusterKeeper);
      if (copyIds.length) requests.push({ keeper_id: clusterKeeper, copy_ids: copyIds });
    }
    return requests;
  };
  const bestItemId = (items) => {
    let best = items[0];
    for (const it of items) {
      const px = (it.width || 0) * (it.height || 0);
      const bpx = (best.width || 0) * (best.height || 0);
      if (px > bpx || (px === bpx && (it.size || 0) > (best.size || 0))) best = it;
    }
    return best ? best.id : null;
  };

  const operationSummary = (verb, succeeded, requested, failed, skipped = 0) => {
    const parts = [tr("{verb} {succeeded}/{requested} 個項目", { verb, succeeded, requested })];
    if (failed.length) {
      const firstError = failed[0] && failed[0].error
        ? tr("：{error}", { error: failed[0].error }) : "";
      parts.push(tr("{failed} 個失敗{error}", { failed: failed.length, error: firstError }));
    }
    if (skipped) parts.push(tr("{skipped} 個已不存在或未處理", { skipped }));
    return parts.join("；");
  };

  const parentFolder = (path) => {
    const parts = String(path || "").split(/[\\/]/).filter(Boolean);
    return parts.length >= 2 ? parts[parts.length - 2] : "";
  };

  // ================= Duplicates =================

  function OrganizeDups({ tags, toast, onTrashChanged }) {
    const [groups, setGroups] = useState([]);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState(null);
    const [dupKeep, setDupKeep] = useState({});       // { [groupKey]: number[] }
    const [filter, setFilter] = useState("all");      // all | exact | similar
    const [busy, setBusy] = useState(false);
    const [preview, setPreview] = useState(null);
    const request = useRef(0);

    const load = useCallback(async () => {
      const generation = ++request.current;
      setLoading(true);
      setError(null);
      try {
        const result = await api("/api/duplicate-review");
        if (generation === request.current) setGroups(result.groups || []);
      }
      catch (e) { if (generation === request.current) setError(e.message); }
      if (generation === request.current) setLoading(false);
    }, []);
    useEffect(() => { load(); }, [load]);
    useMediaRestored(load);

    const toggleKeep = (group, itemId) => {
      const key = groupKey(group);
      setDupKeep(prev => {
        const current = chosenKeepers(group, prev);
        // For pairs, clicking the other item swaps which copy to keep.
        if (group.items.length === 2) {
          return { ...prev, [key]: [itemId] };
        }
        // For 3+ items, allow keeping multiple copies while keeping at least one to avoid deleting the whole group.
        if (current.includes(itemId)) {
          if (current.length <= 1) return prev;
          return { ...prev, [key]: current.filter(id => id !== itemId) };
        }
        return { ...prev, [key]: [...current, itemId] };
      });
    };

    const pickHighestQualityAll = () => {
      const next = {};
      groups.forEach(g => {
        const id = bestItemId(g.items);
        if (id != null) next[groupKey(g)] = [id];
      });
      setDupKeep(next);
      toast(tr("已為每組自動選取最高畫質版本為保留項目"));
    };

    const trash = async (ids, confirmation) => {
      if (!ids.length) return;
      if (!await window.v2Confirm({ title: tr("移到回收桶"), message: `${confirmation}\n${tr("確定將 {n} 個檔案移到回收桶？（30 天內可以還原）", { n: ids.length })}`, confirmLabel: tr("移到回收桶"), danger: true })) return;
      setBusy(true);
      try {
        const result = await post("/api/trash", { image_ids: ids, include_undo: true });
        const done = (result.trashed || []).length;
        const failed = result.failed || [];
        const skipped = Math.max(0, ids.length - done - failed.length);
        toast(`${operationSummary(tr("移入回收桶"), done, ids.length, failed, skipped)}${tr(" · 30 天內可還原")}`, result.undo_items);
        if (done) onTrashChanged && onTrashChanged();
        await load();
      } catch (e) { toast(e.message); }
      finally { setBusy(false); }
    };

    const trashExactCopies = async (requests) => {
      const copyIds = [...new Set(requests.flatMap(group => group.copy_ids))];
      if (!copyIds.length) return;
      if (!await window.v2Confirm({ title: tr("回收完全相同的副本"), message: `${tr("只會回收完全相同的副本，並為每組保留至少一份檔案。")}\n${tr("確定將 {n} 個檔案移到回收桶？（30 天內可以還原）", { n: copyIds.length })}`, confirmLabel: tr("移到回收桶"), danger: true })) return;
      setBusy(true);
      try {
        const result = await post("/api/duplicate-review/trash-exact", { groups: requests, include_undo: true });
        const done = (result.trashed || []).length;
        const failed = result.failed || [];
        const requested = result.requested_count == null
          ? (result.requested || copyIds).length : result.requested_count;
        const skipped = Math.max(0, requested - done - failed.length);
        toast(`${operationSummary(tr("移入回收桶"), done, requested, failed, skipped)}${tr(" · 30 天內可還原")}`, result.undo_items);
        if (done) onTrashChanged && onTrashChanged();
        await load();
      } catch (e) { toast(e.message); }
      finally { setBusy(false); }
    };

    if (loading) return html`<div class="v2o-loading"><span class="loading-indicator"><i></i>載入重複項目中…</span></div>`;
    if (error) return html`<${LoadFailure} error=${error} onRetry=${load} />`;
    if (!groups.length) return html`
      <div class="empty"><div class="empty-inner">
        <span class="empty-icon"><${Icon} name="dups" size=${30} /></span>
        <h3>沒有找到重複的項目</h3>
        <p>${tr("所有索引中的照片目前沒有發現完全相同或高度相似的副本。")}</p>
      </div></div>`;

    const exactCount = groups.filter(g => g.classification === "exact").length;
    const similarCount = groups.length - exactCount;
    const bulkRequests = groups.flatMap(g => exactBulkGroups(g, chosenKeepers(g, dupKeep)));
    const bulkIds = [...new Set(bulkRequests.flatMap(group => group.copy_ids))];
    const itemSizes = new Map(groups.flatMap(g => g.items).map(item => [item.id, item.size || 0]));
    const bulkSavings = bulkIds.reduce((sum, id) => sum + (itemSizes.get(id) || 0), 0);
    const shownGroups = filter === "exact"
      ? groups.filter(g => g.classification === "exact")
      : filter === "similar"
        ? groups.filter(g => g.classification !== "exact")
        : groups;

    return html`
      <div class="v2o-dups">
        <div class="v2o-summary-strip">
          <div class="v2o-stat">
            <span>${tr("候選組數")}</span>
            <b>${groups.length}</b>
          </div>
          <div class="v2o-stat">
            <span>${tr("完全相同副本")}</span>
            <b class="is-accent">${bulkIds.length}</b>
          </div>
          <div class="v2o-stat">
            <span>${tr("相似候選組")}</span>
            <b>${similarCount}</b>
          </div>
          <div class="v2o-stat">
            <span>${tr("可安全釋放")}</span>
            <b class="is-ok">${fmtBytes(bulkSavings)}</b>
          </div>
        </div>

        <div class="v2o-toolbar">
          <div class="v2o-seg" role="group" aria-label=${tr("篩選重複類型")}>
            ${[
              ["all", tr("全部"), groups.length],
              ["exact", tr("完全相同"), exactCount],
              ["similar", tr("相似候選"), similarCount],
            ].map(([k, lbl, n]) => html`
              <button key=${k} type="button" class=${filter === k ? "on" : ""} aria-pressed=${filter === k}
                      onClick=${() => setFilter(k)}>${lbl} <span>${n}</span></button>`)}
          </div>
          <span class="grow"></span>
          <button type="button" class="btn-ghost small" disabled=${busy}
                  onClick=${pickHighestQualityAll}>${tr("全選最高畫質")}</button>
          <button type="button" class="btn-primary small" disabled=${busy || !bulkIds.length}
                  onClick=${() => trashExactCopies(bulkRequests)}>
            ${bulkIds.length ? tr("一鍵回收 {n} 個相同副本（{size}）", { n: bulkIds.length, size: fmtBytes(bulkSavings) }) : tr("回收完全相同的副本")}
          </button>
        </div>

        <span class="v2o-dup-note">${tr("點照片卡片切換「保留 / 移出」（3 張以上可保留多份）。批次回收只會處理雜湊完全相同的副本。")}</span>

        ${!shownGroups.length ? html`
          <div class="v2o-loading">${tr("此篩選條件下沒有重複項目")}</div>` : html`
          <div class="v2o-dupgroups">
            ${shownGroups.map(g => {
              const key = groupKey(g);
              const keptIds = chosenKeepers(g, dupKeep);
              const restItems = g.items.filter(item => !keptIds.includes(item.id));
              const restIds = restItems.map(item => item.id);
              const restSavings = restItems.reduce((s, x) => s + (x.size || 0), 0);
              const pixels = g.items.map(x => (x.width || 0) * (x.height || 0));
              const maxPx = Math.max(...pixels);
              const minPx = Math.min(...pixels);
              const sizes = g.items.map(x => x.size || 0);
              const maxSize = Math.max(...sizes);
              const minSize = Math.min(...sizes);
              return html`
                <div class="v2o-dupgroup" key=${key}>
                  <div class="v2o-dupgroup-head">
                    <strong>${(g.items[0].path || "").split(/[\\/]/).pop()}</strong>
                    <span class="mutetext">${tr("共 {n} 個檔案", { n: g.items.length })}</span>
                    <span class=${"v2o-duptype " + (g.classification === "exact" ? "is-exact" : "is-similar")}>
                      ${g.classification === "exact" ? tr("完全相同檔案") : tr("相似候選，請檢視差異")}
                    </span>
                    <span class="grow"></span>
                    <button type="button" class="btn-secondary small" disabled=${busy || !restIds.length}
                            onClick=${() => trash(restIds, tr("將保留已標記的 {keep} 個檔案，移出其餘 {rest} 個版本。", { keep: keptIds.length, rest: restIds.length }))}>
                      ${restIds.length
                        ? tr("移出 {n} 個到回收桶（{size}）", { n: restIds.length, size: fmtBytes(restSavings) })
                        : tr("全部保留中")}
                    </button>
                  </div>
                  <div class="v2o-dupfiles">
                    ${g.items.map(it => {
                      const folder = parentFolder(it.path);
                      const kept = keptIds.includes(it.id);
                      const isBestPx = maxPx > minPx && (it.width || 0) * (it.height || 0) === maxPx;
                      const isLargest = !isBestPx && maxSize > minSize && (it.size || 0) === maxSize;
                      return html`
                      <article key=${it.id} class=${"v2o-dupfile" + (kept ? " keep" : " drop")}>
                        <button type="button" class="v2o-dupselect"
                                aria-pressed=${kept} title=${it.path} disabled=${busy}
                                onClick=${() => toggleKeep(g, it.id)}>
                          <div class="v2o-dupthumb">
                            <img src=${imageThumbUrl(it.id, it)} loading="lazy" alt="" />
                          </div>
                          <span class="v2o-dupmeta">
                            <b title=${it.path}>${(it.path || "").split(/[\\/]/).pop()}</b>
                            ${folder ? html`<span class="v2o-duppath" title=${it.path}>${folder}</span>` : null}
                            <div class="v2o-dupspec">
                              <small>${it.width}×${it.height} · ${fmtBytes(it.size || 0)}</small>
                              ${isBestPx ? html`<span class="v2o-besttag">${tr("最高畫質")}</span>` : null}
                              ${isLargest ? html`<span class="v2o-besttag">${tr("最大檔")}</span>` : null}
                            </div>
                          </span>
                        </button>
                        <button type="button" class="v2o-dupzoom" aria-label=${tr("放大檢視")} title=${tr("放大檢視")}
                                onClick=${(e) => { e.stopPropagation(); setPreview({ item: it, group: g.items }); }}>${tr("放大")}</button>
                        <span class=${"v2o-keepbadge" + (kept ? " is-keep" : " is-drop")}>
                          ${kept ? tr("✓ 保留") : tr("將移出")}
                        </span>
                      </article>`;
                    })}
                  </div>
                </div>`;
            })}
          </div>`}
        ${preview ? html`
          <${DetailModal} imageId=${preview.item.id} tags=${tags || []} toast=${toast}
            items=${preview.group}
            onStep=${(delta) => {
              const list = preview.group || [];
              const at = list.findIndex(x => x.id === preview.item.id);
              if (at < 0 || !list.length) return;
              const next = list[(at + delta + list.length) % list.length];
              if (next) setPreview({ item: next, group: list });
            }}
            onClose=${() => setPreview(null)}
            onTrashed=${() => { setPreview(null); onTrashChanged && onTrashChanged(); load(); }} />` : null}
      </div>`;
  }

  // ================= Trash =================

  function OrganizeTrash({ toast, onGo, onTrashChanged }) {
    const [data, setData] = useState(null);
    const [error, setError] = useState(null);
    const [busy, setBusy] = useState(false);
    const [query, setQuery] = useState("");
    const [kind, setKind] = useState("all");          // all | image | video
    const [sortBy, setSortBy] = useState("expiring"); // expiring | recent | size
    const [selected, setSelected] = useState(() => new Set());
    const request = useRef(0);

    const load = useCallback(async () => {
      const generation = ++request.current;
      setError(null);
      setData(null);
      setSelected(new Set());
      try {
        const next = await api("/api/trash");
        if (generation !== request.current) return;
        setData(next);
        onTrashChanged && onTrashChanged(next.total);
      } catch (e) { if (generation === request.current) setError(e.message); }
    }, [onTrashChanged]);
    useEffect(() => { load(); return () => { ++request.current; }; }, [load]);
    useMediaRestored(load);

    const report = (result, verb, requested = null) => {
      const ok = (result.restored || []).length;
      const bad = result.failed || [];
      const total = requested === null ? ok + bad.length : requested;
      const skipped = Math.max(0, total - ok - bad.length);
      toast(operationSummary(verb, ok, total, bad, skipped));
      return load();
    };
    const restore = async (ids) => {
      if (!ids.length) return;
      setBusy(true);
      try { await report(await post("/api/trash/restore", { ids }), "還原", ids.length); }
      catch (e) { toast(e.message); }
      finally { setBusy(false); }
    };
    const restoreAll = async () => {
      setBusy(true);
      try { await report(await post("/api/trash/restore-all"), "還原"); }
      catch (e) { toast(e.message); }
      finally { setBusy(false); }
    };
    const empty = async () => {
      if (!data || !data.total) return;
      if (!await window.v2Confirm({ title: tr("清空回收桶"), message: tr("把 {n} 個項目移到系統資源回收筒？\n之後要救回來就得去系統的資源回收筒找。", { n: data.total }), confirmLabel: tr("移到系統回收筒"), danger: true })) return;
      setBusy(true);
      try {
        const r = await post("/api/trash/empty");
        const removed = Number(r.removed) || 0;
        const remaining = Math.max(0, data.total - removed);
        toast(tr("移到系統資源回收筒 {removed}/{total} 個項目{remaining}", {
          removed, total: data.total,
          remaining: remaining ? tr("；{n} 個仍留在 App 回收桶", { n: remaining }) : "",
        }));
        await load();
      } catch (e) { toast(e.message); }
      finally { setBusy(false); }
    };

    const toggleSelect = (id) => setSelected(prev => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id); else next.add(id);
      return next;
    });

    const items = (data && data.items) || [];
    const visibleItems = useMemo(() => {
      const q = query.trim().toLowerCase();
      let list = items.filter(it => {
        if (kind === "video" && it.kind !== "video") return false;
        if (kind === "image" && it.kind === "video") return false;
        if (q && !(it.name || "").toLowerCase().includes(q) && !(it.original_path || "").toLowerCase().includes(q)) return false;
        return true;
      });
      list = list.slice();
      if (sortBy === "expiring") list.sort((a, b) => (a.days_left ?? 99) - (b.days_left ?? 99));
      else if (sortBy === "size") list.sort((a, b) => (b.size || 0) - (a.size || 0));
      else list.sort((a, b) => String(b.deleted_at || "").localeCompare(String(a.deleted_at || "")));
      return list;
    }, [items, query, kind, sortBy]);

    if (error) return html`<${LoadFailure} error=${error} onRetry=${load} />`;
    if (!data) return html`<div class="v2o-loading"><span class="loading-indicator"><i></i>${tr("載入中…")}</span></div>`;
    const days = data.retention_days || 30;
    const videoCount = items.filter(x => x.kind === "video").length;
    const imageCount = items.length - videoCount;
    const expiringSoon = items.filter(x => (x.days_left ?? 99) <= 3).length;
    const selectedIds = [...selected];

    return html`
      <div class="v2o-trash">
        <div class="v2o-toolbar">
          <span class="mutetext">
            ${tr("{total} 個項目 · 共 {size} · {days} 天後自動移到系統資源回收筒", { total: data.total, size: fmtBytes(data.total_size || 0), days })}
            ${expiringSoon ? html` · <b class="v2o-urgent-text">${tr("{n} 項 3 天內到期", { n: expiringSoon })}</b>` : null}
          </span>
          <span class="grow"></span>
          <button type="button" class="btn-secondary small" disabled=${busy || !data.total}
                  onClick=${restoreAll}>${tr("全部還原")}</button>
          <button type="button" class="btn-ghost danger small" disabled=${busy || !data.total}
                  onClick=${empty}>${tr("清空回收桶")}</button>
        </div>

        ${data.items.length ? html`
          <div class="v2o-trash-controls">
            <input type="search" class="v2o-trash-search" value=${query}
                   placeholder=${tr("搜尋檔名或原路徑…")} aria-label=${tr("搜尋回收桶")}
                   onInput=${(e) => setQuery(e.target.value)} />
            ${videoCount > 0 ? html`
              <div class="v2o-seg" role="group" aria-label=${tr("篩選媒體類型")}>
                ${[
                  ["all", tr("全部"), items.length],
                  ["image", tr("照片"), imageCount],
                  ["video", tr("影片"), videoCount],
                ].map(([k, lbl, n]) => html`
                  <button key=${k} type="button" class=${kind === k ? "on" : ""} aria-pressed=${kind === k}
                          onClick=${() => setKind(k)}>${lbl} <span>${n}</span></button>`)}
              </div>` : null}
            <select class="v2o-trash-sort" aria-label=${tr("排序方式")} value=${sortBy}
                    onChange=${(e) => setSortBy(e.target.value)}>
              <option value="expiring">${tr("最快到期優先")}</option>
              <option value="recent">${tr("最近刪除優先")}</option>
              <option value="size">${tr("檔案最大優先")}</option>
            </select>
          </div>` : null}

        ${selectedIds.length ? html`
          <div class="v2o-trash-selbar" role="region" aria-label=${tr("回收桶選取操作")}>
            <b>${tr("已選 {n} 項", { n: selectedIds.length })}</b>
            <button type="button" class="btn-primary small" disabled=${busy}
                    onClick=${() => restore(selectedIds)}>${tr("還原選取項目")}</button>
            <button type="button" class="btn-ghost small" disabled=${busy}
                    onClick=${() => setSelected(new Set(visibleItems.map(x => x.id)))}>${tr("全選目前列表")} (${visibleItems.length})</button>
            <button type="button" class="btn-ghost small"
                    onClick=${() => setSelected(new Set())}>${tr("取消選取")}</button>
          </div>` : null}

        ${!data.items.length ? html`
          <div class="empty"><div class="empty-inner">
            <span class="empty-icon"><${Icon} name="trash" size=${30} /></span>
            <h3>${tr("回收桶是空的")}</h3>
            <p>${tr("從詳細檢視、影片播放器或重複檔頁面移除的照片與影片會先放這裡，{days} 天內都還原得回去。", { days })}</p>
            <div class="row"><button type="button" class="btn-secondary" onClick=${() => onGo && onGo("library")}>${tr("回圖庫")}</button></div>
          </div></div>`
        : !visibleItems.length ? html`
          <div class="v2o-loading">${tr("沒有符合篩選條件的回收桶項目")}</div>`
        : html`
          <div class=${"v2o-trashgrid" + (selectedIds.length ? " has-sel" : "")}>
            ${visibleItems.map(it => {
              const isSel = selected.has(it.id);
              const urgent = (it.days_left ?? 99) <= 3;
              return html`
                <div class=${"v2o-trashcard" + (isSel ? " is-sel" : "")} key=${it.id}
                     onClick=${() => toggleSelect(it.id)}>
                  ${it.kind === "video"
                    ? html`<${VideoThumbnail} className="v2o-trashimg" videoId=${it.ref_id} ts=${0} alt=${it.name} />`
                    : html`<img class="v2o-trashimg" src=${imageThumbUrl(it.ref_id)} loading="lazy" alt=""
                         onError=${(e) => { e.target.style.visibility = "hidden"; }} />`}
                  <button type="button" class=${"v2o-trashcheck" + (isSel ? " on" : "")}
                          aria-pressed=${isSel} aria-label=${tr("選取 {name}", { name: it.name })}
                          onClick=${(e) => { e.stopPropagation(); toggleSelect(it.id); }}>
                    ${isSel ? "✓" : ""}
                  </button>
                  <span class=${"v2o-trashleft" + (urgent ? " is-urgent" : "")} title=${tr("刪除於 {date}", { date: it.deleted_at })}>
                    ${it.days_left <= 0 ? tr("今天到期") : tr("剩 {days} 天", { days: it.days_left })}
                  </span>
                  ${it.kind === "video" ? html`<span class="v2o-trashkind" title=${tr("影片")}>▶ ${fmtTime(it.duration)}</span>` : null}
                  <div class="v2o-trashfoot">
                    <div class="v2o-trashmeta">
                      <span class="v2o-trashname" title=${it.original_path}>${it.name}</span>
                      ${it.size ? html`<span class="v2o-trashsize">${fmtBytes(it.size)}</span>` : null}
                    </div>
                    <button type="button" class="btn-ghost small" disabled=${busy}
                            onClick=${(e) => { e.stopPropagation(); restore([it.id]); }}>${tr("還原")}</button>
                  </div>
                </div>`;
            })}
          </div>`}
      </div>`;
  }

  // ================= Shell: secondary tabs =================

  window.OrganizeView = function OrganizeView({ tab, onTab, tags, refreshTags, toast, onGo, onOpenLibrary,
                                                onTrashChanged, trashCount }) {
    const activeTab = tab === "dups" || tab === "trash" ? tab : "tags";
    const usableCount = tags.filter(t => t.gate_status === "ready" || t.gate_status === "review_only").length;
    const pendingCount = tags.reduce((n, t) => n + (t.suggestion_count || 0), 0);
    const tabs = [
      { k: "tags", label: tr("標籤"), icon: "tags", badge: pendingCount ? tr("新 {n}", { n: pendingCount }) : (tags.length || null) },
      { k: "dups", label: tr("重複"), icon: "dups" },
      { k: "trash", label: tr("回收桶"), icon: "trash", badge: trashCount || null },
    ];
    const note = activeTab === "tags" ? tr("{total} 個標籤 · {usable} 個已經學會", { total: tags.length, usable: usableCount })
      : activeTab === "dups" ? tr("比對完全相同與畫面相似的檔案")
      : tr("刪除只是移到這裡，30 天內可還原");

    return html`
      <main class="main pane v2s-shell">
        <nav class="v2s-nav" aria-label=${tr("整理")}>
          <div class="v2s-nav-head"><span class="v2s-nav-title">${tr("整理")}</span></div>
          <div class="v2s-nav-list">
            ${tabs.map(item => html`<button key=${item.k} type="button"
              class=${"v2s-nav-item" + (activeTab === item.k ? " on" : "")}
              aria-current=${activeTab === item.k ? "page" : undefined} onClick=${() => onTab(item.k)}>
              <${Icon} name=${item.icon} size=${16} /><span class="l">${item.label}</span>
              ${item.badge ? html`<span class="v2s-nav-badge">${item.badge}</span>` : null}
            </button>`)}
          </div>
        </nav>
        <div class="v2s-main scroll-pane">
          <div id="organize-panel" class=${"v2o-body" + (activeTab === "tags" ? " is-tags" : "")}>
          <header class="v2s-head"><h1>${tabs.find(item => item.k === activeTab).label}</h1><p>${note}</p></header>
          ${activeTab === "tags" ? html`<${window.V2OrganizeTags} tags=${tags} refreshTags=${refreshTags} toast=${toast}
            onGo=${onGo} onOpenLibrary=${onOpenLibrary} />` : null}
          ${activeTab === "dups" ? html`<${OrganizeDups} tags=${tags} toast=${toast} onTrashChanged=${onTrashChanged} />` : null}
          ${activeTab === "trash" ? html`<${OrganizeTrash} toast=${toast} onGo=${onGo} onTrashChanged=${onTrashChanged} />` : null}
          </div>
        </div>
      </main>`;
  };
})();
