/* Saved Moments overview page (sidebar "Moments").
   window.V2MomentsView({ tags, toast, onSimilarFrame, onTotal, onBack, restorePlayer, onRestorePlayerHandled })
   - Thumbnails show the exact saved frame (/moment-thumb), not the nearest indexed frame, and remain
     viewable even if the source file changes or disappears because a full-resolution copy is stored
     in the app data directory (not auto-downloaded on save).
   - Focused on browsing and searching: the search box matches both name/filename and saved frame
     content (content=1). Export stays hidden until entering selection mode ("Select to export"),
     supporting click toggle and Shift range select (single export = JPEG, multiple = zip).
   - Clicking a tile opens the player at that moment (clips play only the saved range); refreshes on close.
   - Tiles can be dragged into "More filters > Image similarity" or composite search slots (same drag payload as Library cards).
   app.js helpers (api / post / Icon / VideoPlayerModal) are resolved at render time (loaded before app.js). */
(() => {
  const { useState, useEffect, useRef, useCallback } = React;
  const html = htm.bind(React.createElement);
  const PAGE = 200;
  const VIEW_KEY = "lis.momentsView.v1";
  const DENSITY_KEY = "lis.momentsDensity";
  const patchJson = (path, body) => api(path, {
    method: "PATCH", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const delJson = (path) => api(path, { method: "DELETE" });
  const readDensity = () => {
    try {
      const v = localStorage.getItem(DENSITY_KEY);
      return v === "compact" || v === "large" ? v : "normal";
    } catch (e) { return "normal"; }
  };
  function IconPencil({ size = 13 }) {
    return html`<svg width=${size} height=${size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
      stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M15.2 4.8l4 4L8.5 19.5H4.5v-4L15.2 4.8z" /></svg>`;
  }
  function IconMoreVertical({ size = 15 }) {
    return html`<svg width=${size} height=${size} viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <circle cx="12" cy="5.5" r="1.8" /><circle cx="12" cy="12" r="1.8" /><circle cx="12" cy="18.5" r="1.8" /></svg>`;
  }

  const fmt = (s) => fmtTime(s, { pad: true, floor: true });
  const fmtMoment = (it, all) => all.some(o => o.id !== it.id && o.video_id === it.video_id && Math.abs(o.ts - it.ts) < 1)
    ? `${fmt(it.ts)}.${Math.floor((it.ts % 1) * 10 + 1e-6)}` : fmt(it.ts);
  const thumbUrl = (it) => `/api/videos/${it.video_id}/moment-thumb/${it.ts_ms != null ? it.ts_ms : Math.round((it.ts || 0) * 1000)}`;
  const isClip = (it) => it && it.start_ms != null && it.end_ms != null;
  const clipSeconds = (it) => isClip(it) ? Math.max(0, Number(it.end_ms) - Number(it.start_ms)) / 1000 : null;
  const staleMessage = () => tr("原檔已更新，這個時刻無法播放");

  // Prefer Content-Disposition filename* (UTF-8), falling back to ASCII filename.
  const dispositionName = (header, fallback) => {
    const star = /filename\*=UTF-8''([^;]+)/i.exec(header || "");
    if (star) { try { return decodeURIComponent(star[1]); } catch (e) {} }
    const plain = /filename="([^"]+)"/i.exec(header || "");
    return plain ? plain[1] : fallback;
  };

  function readStorage(key, fallback) {
    try {
      const value = sessionStorage.getItem(key);
      return value ? JSON.parse(value) : fallback;
    } catch (e) { return fallback; }
  }
  function readView() {
    const value = readStorage(VIEW_KEY, {});
    let sort = value.sort;
    try { sort = sort || localStorage.getItem("lis.momentsSort"); } catch (e) {}
    return {
      q: typeof value.q === "string" ? value.q : "",
      sort: sort === "video" ? "video" : "recent",
      loadedCount: Math.max(PAGE, Number(value.loadedCount) || PAGE),
      scrollY: Math.max(0, Number(value.scrollY) || 0),
    };
  }
  function normalizeItem(raw, fallback) {
    raw = raw && (raw.bookmark || raw.item || raw);
    if (!raw) return fallback || null;
    const id = Number(raw.bookmark_id != null ? raw.bookmark_id : raw.id);
    const previous = fallback || {};
    const range = raw.range || raw.clip_range || raw.clip || {};
    const startMs = raw.start_ms != null ? raw.start_ms
      : Array.isArray(range) ? range[0] : range.start_ms != null ? range.start_ms : range.startMs;
    const endMs = raw.end_ms != null ? raw.end_ms
      : Array.isArray(range) ? range[1] : range.end_ms != null ? range.end_ms : range.endMs;
    const rawVideo = raw.video || {};
    const videoId = Number(raw.video_id != null ? raw.video_id
      : rawVideo.video_id != null ? rawVideo.video_id
        : rawVideo.id != null ? rawVideo.id : previous.video_id);
    const ts = Number(raw.ts != null ? raw.ts
      : raw.ts_ms != null ? raw.ts_ms / 1000
        : raw.anchor_ms != null ? raw.anchor_ms / 1000 : previous.ts || 0);
    const video = { ...(previous.video || {}), ...rawVideo };
    if (!video.video_id) video.video_id = videoId;
    if (!video.type) video.type = "video";
    const unavailable = raw.unavailable != null ? Boolean(raw.unavailable)
      : Boolean(raw.missing || rawVideo.missing || previous.unavailable);
    return {
      ...previous, ...raw, id, video_id: videoId, ts,
      ts_ms: raw.ts_ms != null ? raw.ts_ms : Math.round(ts * 1000),
      start_ms: startMs != null ? Number(startMs) : null,
      end_ms: endMs != null ? Number(endMs) : null,
      stale: Boolean(raw.stale || unavailable),
      unavailable,
      video,
    };
  }

  // Click plays by default; in selection mode (toolbar button or long-press), click toggles and Shift selects a range.
  function MomentTile({
    it, time, selectMode, selected, editing, editDraft, busy, menuOpen,
    onSelect, onOpen, onRepair, onSimilar, onStartEdit, onEditDraft, onCommitEdit, onCancelEdit, onRemove,
    onToggleMenu, onCloseMenu, onEnterSelect, longPressProps, consumeLongPress,
    onDragStart, onDragEnd,
  }) {
    const v = it.video || {};
    const clip = isClip(it);
    const length = clipSeconds(it);
    const stale = it.stale || it.unavailable;
    const src = thumbUrl(it);
    const frameUrl = `/api/videos/${it.video_id}/moment-frame/${it.ts_ms != null ? it.ts_ms : Math.round((it.ts || 0) * 1000)}`;
    const [broken, setBroken] = useState(false);
    useEffect(() => { setBroken(false); }, [src]);
    const inputRef = useRef(null);
    useEffect(() => {
      if (editing && inputRef.current) {
        inputRef.current.focus();
        inputRef.current.select();
      }
    }, [editing]);
    const name = it.label || v.name || time;
    const recReady = Boolean(it.use_for_recommendation);
    return html`
      <article class=${"v2-moment-wrap" + (selectMode ? " selecting" : "") + (selected ? " is-selected" : "") + (stale ? " is-stale" : "") + (editing ? " is-editing" : "") + (menuOpen ? " menu-open" : "")}
               ...${!selectMode && !editing && longPressProps ? longPressProps : {}}>
        <button type="button" class=${"v2-moment" + (stale ? " stale" : "") + (selected ? " selected" : "")}
                onClick=${(e) => {
                  if (consumeLongPress && consumeLongPress()) return;
                  if (menuOpen) { onCloseMenu && onCloseMenu(); return; }
                  selectMode ? onSelect(it.id, !selected, e) : onOpen(it);
                }}
                aria-pressed=${selectMode ? (selected ? "true" : "false") : undefined}
                aria-label=${selectMode ? tr("選取 {name}", { name }) : (it.label ? `${it.label} · ${time}` : `${v.name || ""} · ${time}`)}
                data-moment-id=${it.id}
                draggable=${!stale && !selectMode && !editing}
                onDragStart=${(e) => onDragStart && onDragStart(e, it)}
                onDragEnd=${() => onDragEnd && onDragEnd()}
                title=${stale ? tr("原檔已更新，請重新確認這個時刻") : `${v.name || ""} · ${time}`}>
          <span class="v2-moment-img">
            ${broken ? html`<span class="v2-moment-broken" aria-hidden="true"><${Icon} name="moment" size=${22} /></span>`
              : html`<img src=${src} loading="lazy" alt="" onError=${() => setBroken(true)} />`}
            <span class="v2-moment-scrim" aria-hidden="true"></span>
            <span class="v2-moment-bottom">
              <span class="v2-moment-time">${time}</span>
              ${it.label ? html`<span class="v2-moment-name" title=${it.label}>${it.label}</span>` : null}
            </span>
            ${clip || stale || recReady ? html`<span class="v2-moment-badges">
              ${clip ? html`<span class="v2-moment-kind clip">${tr("片段")}${length != null ? ` ${fmt(length)}` : ""}</span>` : null}
              ${recReady && !stale ? html`<span class="v2-moment-rec" title=${tr("已用於推薦")}><i></i>${tr("推薦")}</span>` : null}
              ${stale ? html`<span class="v2-moment-stale-badge">${tr("原檔已更新")}</span>` : null}
            </span>` : null}
            ${selectMode ? html`<span class="v2-moment-check" aria-hidden="true">${selected ? "✓" : ""}</span>` : null}
          </span>
        </button>
        ${editing ? html`
          <div class="v2-moment-edit" onPointerDown=${(e) => e.stopPropagation()} onClick=${(e) => e.stopPropagation()}>
            <input ref=${inputRef} type="text" class="v2-moment-edit-input" maxlength="200"
                   placeholder=${tr("輸入收藏幀名稱")} aria-label=${tr("收藏幀名稱")}
                   value=${editDraft} disabled=${busy}
                   onInput=${(e) => onEditDraft(e.target.value)}
                   onKeyDown=${(e) => {
                     if (e.key === "Enter") { e.preventDefault(); onCommitEdit(it); }
                     else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); onCancelEdit(); }
                   }}
                   onBlur=${() => onCommitEdit(it)} />
          </div>` : null}
        ${!selectMode && !editing ? html`
          <div class="v2-moment-menu-wrap" onPointerDown=${(e) => e.stopPropagation()} onClick=${(e) => e.stopPropagation()}>
            <button type="button" class=${"v2-moment-more-btn" + (menuOpen ? " open" : "")}
                    aria-haspopup="menu" aria-expanded=${menuOpen ? "true" : "false"}
                    aria-label=${tr("更多操作")} title=${tr("更多操作")}
                    onClick=${(e) => { e.stopPropagation(); onToggleMenu && onToggleMenu(it.id); }}>
              <${IconMoreVertical} size=${15} />
            </button>
            ${menuOpen ? html`
              <div class="v2-moment-menu" role="menu" aria-label=${tr("收藏幀操作")}>
                ${!stale && onSimilar ? html`
                  <button type="button" role="menuitem" class="v2-moment-menu-item"
                          onClick=${() => { onCloseMenu(); onSimilar(it); }}>
                    <${IconSearch} size=${14} /><span>${tr("以這一幀找相似")}</span>
                  </button>` : null}
                ${!stale ? html`
                  <button type="button" role="menuitem" class="v2-moment-menu-item" disabled=${busy}
                          onClick=${() => { onCloseMenu(); onStartEdit(it); }}>
                    <${IconPencil} size=${14} /><span>${tr("重新命名")}</span>
                  </button>
                  <a class="v2-moment-menu-item" role="menuitem" href=${frameUrl} download
                     onClick=${() => onCloseMenu()}>
                    <${Icon} name="download" size=${14} /><span>${tr("下載原尺寸圖片")}</span>
                  </a>` : null}
                <button type="button" role="menuitem" class="v2-moment-menu-item"
                        onClick=${() => { onCloseMenu(); onEnterSelect && onEnterSelect(it.id); }}>
                  <${Icon} name="check" size=${14} /><span>${tr("選取")}</span>
                </button>
                ${stale && !it.unavailable ? html`
                  <button type="button" role="menuitem" class="v2-moment-menu-item"
                          onClick=${(e) => { onCloseMenu(); onRepair(it, e); }}>
                    <${Icon} name="warn" size=${14} /><span>${tr("預覽並重新綁定")}</span>
                  </button>` : null}
                <div class="v2-moment-menu-sep" role="separator"></div>
                <button type="button" role="menuitem" class="v2-moment-menu-item danger" disabled=${busy}
                        onClick=${() => { onCloseMenu(); onRemove(it); }}>
                  <${Icon} name="trash" size=${14} /><span>${tr("移除收藏")}</span>
                </button>
              </div>` : null}
          </div>` : null}
        ${stale && !selectMode ? html`
          <button type="button" class="v2-moment-repair" disabled=${it.unavailable}
                  title=${it.unavailable ? tr("原始影片目前無法使用") : tr("預覽目前原檔並重新綁定這個時刻")}
                  onPointerDown=${(e) => e.stopPropagation()}
                  onClick=${(e) => { e.stopPropagation(); onRepair(it, e); }}>
            <${Icon} name="warn" size=${12} /><span>${tr("預覽並重新綁定")}</span>
          </button>` : null}
      </article>`;
  }

  window.V2MomentsView = function V2MomentsView({
    tags, toast, onSimilarFrame, onTotal, onBack, restorePlayer, onRestorePlayerHandled,
  }) {
    const initialViewRef = useRef(null);
    if (!initialViewRef.current) initialViewRef.current = readView();
    const initialView = initialViewRef.current;
    const [q, setQ] = useState(initialView.q);
    const [sort, setSort] = useState(initialView.sort);
    const [kindFilter, setKindFilter] = useState("all"); // all | point | clip | rec | stale
    const [density, setDensity] = useState(readDensity);
    const [data, setData] = useState({ items: [], total: 0, sort: null, warnings: [] });
    const [loading, setLoading] = useState(true);
    const [loadError, setLoadError] = useState(null);
    const [playing, setPlaying] = useState(null);
    const [sourceRepair, setSourceRepair] = useState(null);
    const [repairBusy, setRepairBusy] = useState(false);
    const [selectedIds, setSelectedIds] = useState([]);
    const [editingId, setEditingId] = useState(null);
    const [editDraft, setEditDraft] = useState("");
    const [busyIds, setBusyIds] = useState({});
    const [undoBanner, setUndoBanner] = useState(null);
    const undoTimerRef = useRef(0);
    // Keep export hidden until selection mode is entered via the toolbar button or long-press.
    const [selectMode, setSelectMode] = useState(false);
    const [openMenuId, setOpenMenuId] = useState(null);
    const lastPickedRef = useRef(null);
    const reqId = useRef(0);
    const [exporting, setExporting] = useState(false);
    const [deletingBatch, setDeletingBatch] = useState(false);
    const isFirstLoad = useRef(true);
    const initialScroll = useRef(initialView.scrollY);
    const scrollY = useRef(initialView.scrollY);
    const mainRef = useRef(null);
    const cacheRef = useRef({});
    const playingRef = useRef(playing);
    const repairDialogRef = useRef(null);
    const repairReturnFocusRef = useRef(null);
    const viewStateRef = useRef({ q, sort, loadedCount: initialView.loadedCount });
    playingRef.current = playing;
    viewStateRef.current = { q, sort, loadedCount: Math.max(PAGE, data.items.length || initialView.loadedCount) };
    const scrollHost = useCallback(() => (
      (mainRef.current && mainRef.current.closest(".app-content")) || document.getElementById("main-content")
    ), []);

    const rememberItems = useCallback((rawItems) => {
      if (!rawItems || !rawItems.length) return;
      const next = { ...cacheRef.current };
      rawItems.forEach(raw => {
        const item = normalizeItem(raw, next[Number(raw.bookmark_id != null ? raw.bookmark_id : raw.id)]);
        if (item && Number.isFinite(item.id)) next[item.id] = item;
      });
      cacheRef.current = next;
    }, []);

    const writeView = useCallback((patch) => {
      const next = { ...viewStateRef.current, ...patch, scrollY: scrollY.current };
      viewStateRef.current = next;
      try { sessionStorage.setItem(VIEW_KEY, JSON.stringify(next)); } catch (e) {}
    }, []);

    // Search matches both name/filename and saved frame content (content=1); sorted by relevance when querying.
    const listParams = (offset) => {
      const params = new URLSearchParams({ sort, limit: String(PAGE), offset: String(offset) });
      if (q.trim()) { params.set("q", q.trim()); params.set("content", "1"); }
      return params;
    };

    const loadRange = useCallback(async (requestedCount, options = {}) => {
      const id = ++reqId.current;
      const target = Math.max(PAGE, Number(requestedCount) || PAGE);
      const rows = [];
      let total = 0;
      let meta = { sort: null, warnings: [] };
      setLoading(true);
      setLoadError(null);
      try {
        for (let offset = 0; offset < target; offset += PAGE) {
          const response = await api(`/api/video-bookmarks?${listParams(offset)}`);
          if (id !== reqId.current) return;
          total = Number(response.total) || 0;
          meta = { sort: response.sort || null, warnings: response.warnings || [] };
          rows.push(...(response.items || []));
          if (rows.length >= total || !(response.items || []).length) break;
        }
        if (id !== reqId.current) return;
        setData({ total, items: rows, ...meta });
        if (!q.trim() && onTotal) onTotal(total);
        rememberItems(rows);
        writeView({ loadedCount: Math.max(PAGE, rows.length) });
        if (options.scrollTo != null) {
          const restoreY = Math.max(0, Number(options.scrollTo) || 0);
          requestAnimationFrame(() => {
            const el = scrollHost();
            if (el) el.scrollTo(0, restoreY);
            else window.scrollTo(0, restoreY);
          });
        }
      } catch (e) {
        if (id === reqId.current) setLoadError({ message: e.message, target });
      } finally {
        if (id === reqId.current) setLoading(false);
      }
    }, [q, sort, toast, onTotal, rememberItems, writeView]);

    const loadMore = useCallback(async () => {
      if (loading || data.items.length >= data.total) return;
      const id = ++reqId.current;
      const offset = data.items.length;
      setLoading(true);
      setLoadError(null);
      try {
        const response = await api(`/api/video-bookmarks?${listParams(offset)}`);
        if (id !== reqId.current) return;
        const nextItems = [...data.items, ...(response.items || [])];
        setData(prev => ({ ...prev, total: Number(response.total) || 0, items: nextItems }));
        if (!q.trim() && onTotal) onTotal(Number(response.total) || 0);
        rememberItems(response.items || []);
        writeView({ loadedCount: Math.max(PAGE, nextItems.length) });
      } catch (e) { if (id === reqId.current) setLoadError({ message: e.message, more: true }); }
      finally { if (id === reqId.current) setLoading(false); }
    }, [loading, data, q, sort, toast, onTotal, rememberItems, writeView]);

    useEffect(() => {
      const first = isFirstLoad.current;
      isFirstLoad.current = false;
      const target = first ? initialView.loadedCount : PAGE;
      if (!first) setLoading(true);
      const timer = setTimeout(() => loadRange(target, {
        scrollTo: first ? initialScroll.current : null,
      }), q ? 250 : 0);
      return () => { clearTimeout(timer); ++reqId.current; };
    }, [loadRange, q, initialView.loadedCount]);

    useEffect(() => {
      try { localStorage.setItem("lis.momentsSort", sort); } catch (e) {}
      writeView({ q, sort });
    }, [q, sort, writeView]);

    useEffect(() => {
      const el = scrollHost();
      const target = el || window;
      const onScroll = () => {
        if (playingRef.current) return;
        scrollY.current = Math.max(0, (el ? el.scrollTop : window.scrollY) || 0);
        writeView({});
      };
      target.addEventListener("scroll", onScroll, { passive: true });
      return () => target.removeEventListener("scroll", onScroll);
    }, [scrollHost, writeView]);

    useEffect(() => {
      if (openMenuId == null) return;
      const onPointerDown = (e) => {
        if (e.target && e.target.closest && e.target.closest(".v2-moment-menu-wrap")) return;
        setOpenMenuId(null);
      };
      const onKey = (e) => {
        if (e.key === "Escape") {
          e.preventDefault();
          e.stopPropagation();
          setOpenMenuId(null);
        }
      };
      document.addEventListener("pointerdown", onPointerDown, true);
      document.addEventListener("keydown", onKey, true);
      return () => {
        document.removeEventListener("pointerdown", onPointerDown, true);
        document.removeEventListener("keydown", onKey, true);
      };
    }, [openMenuId]);

    useEffect(() => {
      if (!selectMode) return;
      const onKey = (e) => {
        if (e.key !== "Escape" || playingRef.current || sourceRepair || openMenuId != null || e.defaultPrevented) return;
        if (e.target && e.target.closest && e.target.closest("input, select, textarea, form")) return;
        leaveSelectMode();
      };
      document.addEventListener("keydown", onKey);
      return () => document.removeEventListener("keydown", onKey);
    }, [selectMode, Boolean(sourceRepair), openMenuId]); // eslint-disable-line

    useDialogFocus({
      open: Boolean(sourceRepair),
      containerRef: repairDialogRef,
      onClose: () => { if (!repairBusy) closeSourceRepair(); },
      initialSelector: ".v2-source-repair-cancel",
      restoreFocus: false,
      lockScroll: true,
      raf: true,
      capture: false,
    });

    const isSelected = (id) => selectedIds.includes(Number(id));
    const toggleSelected = (id, checked, event) => {
      id = Number(id);
      const order = data.items.map(it => Number(it.id));
      const from = lastPickedRef.current == null ? -1 : order.indexOf(lastPickedRef.current);
      const to = order.indexOf(id);
      const ids = event && event.shiftKey && from >= 0 && to >= 0
        ? order.slice(Math.min(from, to), Math.max(from, to) + 1) : [id];
      lastPickedRef.current = id;
      setSelectedIds(prev => checked ? [...new Set([...prev, ...ids])] : prev.filter(value => !ids.includes(value)));
    };
    const enterSelectMode = () => { setOpenMenuId(null); setSelectMode(true); setSelectedIds([]); lastPickedRef.current = null; };
    const enterSelectWith = useCallback((id) => {
      id = Number(id);
      setOpenMenuId(null);
      setSelectMode(true);
      lastPickedRef.current = id;
      setSelectedIds(prev => prev.includes(id) ? prev : [...prev, id]);
    }, []);
    const [bindLongPress, consumeLongPress] = useLongPress(enterSelectWith);
    const leaveSelectMode = () => { setOpenMenuId(null); setSelectMode(false); setSelectedIds([]); lastPickedRef.current = null; };
    const openMoment = (raw) => {
      setOpenMenuId(null);
      const item = normalizeItem(raw, cacheRef.current[Number(raw && raw.id)]);
      if (!item) return;
      if (item.stale || item.unavailable) {
        toast && toast(staleMessage());
        return;
      }
      const clip = isClip(item);
      const video = {
        ...(item.video || {}), video_id: item.video_id, bookmark_id: item.id,
        bookmark_replay_mode: clip ? "once" : "point",
      };
      if (!video.name && raw.video && raw.video.name) video.name = raw.video.name;
      const el = scrollHost();
      scrollY.current = Math.max(0, (el ? el.scrollTop : window.scrollY) || scrollY.current);
      writeView({});
      setPlaying({
        bookmarkId: item.id,
        video,
        ts: item.ts,
        replayMode: clip ? "once" : "point",
        startPaused: !clip,
      });
    };

    useMediaRestored(() => loadRange(Math.max(PAGE, data.items.length), { scrollTo: scrollY.current }));
    const closePlayer = () => {
      setPlaying(null);
      const loadedCount = Math.max(PAGE, data.items.length);
      const restoreY = scrollY.current;
      loadRange(loadedCount, { scrollTo: restoreY });
    };

    const restoreRepairFocus = (bookmarkId) => {
      requestAnimationFrame(() => {
        const trigger = repairReturnFocusRef.current;
        if (trigger && trigger.isConnected && !trigger.disabled) { trigger.focus(); return; }
        const card = document.querySelector(`.v2-moment[data-moment-id="${bookmarkId}"]`);
        if (card) { card.focus(); return; }
      });
    };
    const closeSourceRepair = () => {
      if (repairBusy) return;
      const bookmarkId = sourceRepair && sourceRepair.item.id;
      setSourceRepair(null);
      restoreRepairFocus(bookmarkId);
    };
    const openSourceRepair = async (raw, event) => {
      setOpenMenuId(null);
      const item = normalizeItem(raw, cacheRef.current[Number(raw && raw.id)]);
      if (!item || !item.stale) return;
      if (item.unavailable) {
        toast && toast(tr("原始影片目前無法使用，不能重新綁定"));
        return;
      }
      repairReturnFocusRef.current = event && event.currentTarget
        ? event.currentTarget : document.activeElement;
      setRepairBusy(false);
      setSourceRepair({ item, preview: null, imageLoaded: false, loading: true, error: "" });
      const path = `/api/videos/${encodeURIComponent(item.video_id)}/bookmarks/${encodeURIComponent(item.id)}`;
      try {
        const preview = await api(`${path}/source-preview`);
        if (!preview || !preview.preview_url || preview.revision == null || !preview.source_signature ||
            !Number.isFinite(Number(preview.duration))) {
          throw new Error(tr("目前原檔預覽資訊不完整，請重新預覽。"));
        }
        setSourceRepair(current => current && current.item.id === item.id
          ? { ...current, preview, imageLoaded: false, loading: false, error: "" } : current);
      } catch (e) {
        setSourceRepair(current => current && current.item.id === item.id
          ? { ...current, loading: false, error: e.message || tr("無法載入新原檔預覽") } : current);
      }
    };
    const confirmSourceRepair = async () => {
      if (!sourceRepair || !sourceRepair.preview || repairBusy) return;
      const { item, preview } = sourceRepair;
      const anchorMs = Number(preview.ts_ms != null ? preview.ts_ms : item.ts_ms);
      const duration = Number(preview.duration);
      if (Number.isFinite(duration) && Number.isFinite(anchorMs) && anchorMs > duration * 1000) {
        setSourceRepair(current => current ? {
          ...current,
          error: tr("原本時刻晚於新影片長度，無法重新綁定；請保留收藏並另選時刻。"),
        } : current);
        return;
      }
      setRepairBusy(true);
      setSourceRepair(current => current ? { ...current, error: "" } : current);
      const path = `/api/videos/${encodeURIComponent(item.video_id)}/bookmarks/${encodeURIComponent(item.id)}/rebind`;
      try {
        const response = await post(path, {
          revision: preview.revision,
          source_signature: preview.source_signature,
        });
        const raw = response && (response.bookmark || response.item || response.updated || response);
        const normalized = normalizeItem(raw, item) || item;
        const tsMs = Number(raw && raw.ts_ms != null ? raw.ts_ms : anchorMs);
        const updated = {
          ...normalized,
          id: item.id,
          video_id: item.video_id,
          ts_ms: Number.isFinite(tsMs) ? tsMs : item.ts_ms,
          ts: Number.isFinite(tsMs) ? tsMs / 1000 : item.ts,
          label: normalized.label != null ? normalized.label : item.label,
          start_ms: null,
          end_ms: null,
          kind: "point",
          stale: false,
          unavailable: false,
          revision: Number(raw && raw.revision != null ? raw.revision : Number(preview.revision) + 1),
          source_signature: preview.source_signature,
          use_for_recommendation: false,
          video: { ...(item.video || {}), ...(normalized.video || {}) },
        };
        rememberItems([updated]);
        setData(previous => ({
          ...previous,
          items: previous.items.map(existing => existing.id === item.id
            ? { ...existing, ...updated, video: { ...(existing.video || {}), ...(updated.video || {}) } }
            : existing),
        }));
        setSourceRepair(null);
        setRepairBusy(false);
        toast && toast(tr("已重新綁定；時刻與名稱保留，片段範圍和推薦設定已清除"));
        restoreRepairFocus(item.id);
        loadRange(Math.max(PAGE, data.items.length), { scrollTo: scrollY.current });
      } catch (e) {
        setRepairBusy(false);
        setSourceRepair(current => current ? {
          ...current,
          error: e.message || tr("重新綁定失敗，請重新預覽後再試"),
        } : current);
      }
    };

    const handledRestore = useRef(null);
    useEffect(() => {
      if (!restorePlayer) { handledRestore.current = null; return; }
      const sourceVideo = restorePlayer.video || {};
      const bookmarkId = Number(restorePlayer.bookmark_id != null
        ? restorePlayer.bookmark_id : sourceVideo.bookmark_id);
      if (!Number.isFinite(bookmarkId) || bookmarkId <= 0) {
        onRestorePlayerHandled && onRestorePlayerHandled();
        return;
      }
      const token = `${bookmarkId}:${restorePlayer.ts != null ? restorePlayer.ts : sourceVideo.startTs || sourceVideo.rep_ts || 0}`;
      if (handledRestore.current === token) return;
      handledRestore.current = token;
      const item = cacheRef.current[bookmarkId];
      if (item && (item.stale || item.unavailable)) {
        toast && toast(staleMessage());
        onRestorePlayerHandled && onRestorePlayerHandled();
        return;
      }
      const ts = Number(restorePlayer.ts != null ? restorePlayer.ts
        : sourceVideo.startTs != null ? sourceVideo.startTs : sourceVideo.rep_ts) || 0;
      const mode = item ? (isClip(item) ? "once" : "point")
        : (sourceVideo.bookmark_replay_mode || restorePlayer.replayMode || "point");
      const video = { ...sourceVideo, video_id: sourceVideo.video_id || sourceVideo.id, bookmark_id: bookmarkId };
      setPlaying({
        bookmarkId, video, ts, replayMode: mode,
        startPaused: mode === "point" || Boolean(restorePlayer.startPaused),
      });
      onRestorePlayerHandled && onRestorePlayerHandled();
    }, [restorePlayer]); // eslint-disable-line

    const items = data.items;
    useEffect(() => () => clearTimeout(undoTimerRef.current), []);
    const changeDensity = (next) => {
      setDensity(next);
      try { localStorage.setItem(DENSITY_KEY, next); } catch (e) {}
    };
    const setItemBusy = (id, flag) => setBusyIds(prev => {
      const next = { ...prev };
      if (flag) next[id] = true; else delete next[id];
      return next;
    });
    const startEdit = (item) => {
      setOpenMenuId(null);
      setEditingId(item.id);
      setEditDraft(item.label || "");
    };
    const cancelEdit = () => { setEditingId(null); setEditDraft(""); };
    const commitEdit = async (item) => {
      if (editingId !== item.id) return;
      const label = editDraft.trim();
      setEditingId(null);
      if (label === (item.label || "")) return;
      setItemBusy(item.id, true);
      setData(prev => ({
        ...prev,
        items: prev.items.map(it => it.id === item.id ? { ...it, label } : it),
      }));
      try {
        const fresh = await patchJson(`/api/videos/${item.video_id}/bookmarks/${item.id}`, {
          label, revision: item.revision,
        });
        setData(prev => ({
          ...prev,
          items: prev.items.map(it => it.id === item.id
            ? { ...it, label: fresh.label != null ? fresh.label : label, revision: fresh.revision != null ? fresh.revision : it.revision }
            : it),
        }));
      } catch (e) {
        toast && toast(e.message || tr("重新命名失敗"));
        loadRange(Math.max(PAGE, data.items.length), { scrollTo: scrollY.current });
      } finally {
        setItemBusy(item.id, false);
      }
    };
    const similarMoment = (item) => {
      if (!onSimilarFrame || item.stale || item.unavailable) return;
      toast && toast(tr("搜尋 {time} 的相似畫面", { time: fmt(item.ts) }));
      onSimilarFrame(item.video_id, item.ts, true, item.video);
    };
    const removeMoment = async (item) => {
      if (busyIds[item.id]) return;
      setItemBusy(item.id, true);
      try {
        const removed = await delJson(`/api/videos/${item.video_id}/bookmarks/${item.id}`);
        const nextTotal = Math.max(0, (data.total || 0) - 1);
        setData(prev => ({
          ...prev,
          total: Math.max(0, (prev.total || 0) - 1),
          items: prev.items.filter(it => it.id !== item.id),
        }));
        setSelectedIds(prev => prev.filter(id => id !== Number(item.id)));
        if (!q.trim() && onTotal) onTotal(nextTotal);
        if (!item.stale && removed && removed.undo_token) {
          clearTimeout(undoTimerRef.current);
          setUndoBanner({
            videoId: item.video_id,
            token: removed.undo_token,
            time: fmtMoment(item, items),
            label: item.label || (item.video || {}).name || "",
          });
          undoTimerRef.current = setTimeout(() => setUndoBanner(null), 6000);
        } else {
          toast && toast(tr("已移除 {time} 的收藏", { time: fmtMoment(item, items) }));
        }
      } catch (e) {
        toast && toast(e.message || tr("移除失敗"));
      } finally {
        setItemBusy(item.id, false);
      }
    };
    const restoreRemoved = async () => {
      if (!undoBanner) return;
      const cur = undoBanner;
      clearTimeout(undoTimerRef.current);
      setUndoBanner(null);
      try {
        await post(`/api/videos/${cur.videoId}/bookmarks/restore`, { token: cur.token });
        toast && toast(tr("已復原 {time} 的收藏", { time: cur.time }));
        loadRange(Math.max(PAGE, data.items.length + 1), { scrollTo: scrollY.current });
      } catch (e) {
        toast && toast(e.message || tr("復原失敗"));
      }
    };
    const toggleGroup = (group) => {
      const ids = group.items.map(it => Number(it.id));
      const all = ids.every(id => selectedIds.includes(id));
      setSelectedIds(prev => all ? prev.filter(id => !ids.includes(id)) : [...new Set([...prev, ...ids])]);
    };
    const exportPicked = async () => {
      if (!selectedIds.length || exporting) return;
      setExporting(true);
      try {
        const res = await fetch("/api/video-bookmarks/export", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ids: selectedIds }),
        });
        if (res.status === 401) {
          window.dispatchEvent(new Event("unauthorized"));
          throw new Error(tr("尚未登入。"));
        }
        if (!res.ok) {
          let msg = res.statusText;
          try { msg = (await res.json()).detail || msg; } catch (e) {}
          throw new Error(res.status === 409 ? tr("這些時刻的原檔已經改掉或不見了，也沒有留下副本，無法匯出。") : msg);
        }
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = dispositionName(res.headers.get("Content-Disposition"), "moments.zip");
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 60000);
        const skipped = Number(res.headers.get("X-Moments-Skipped") || 0);
        toast && toast(skipped
          ? tr("已匯出 {n} 個時刻；{m} 個的原檔已改掉且沒有副本，略過", { n: selectedIds.length - skipped, m: skipped })
          : tr("已匯出 {n} 個時刻", { n: selectedIds.length }));
        leaveSelectMode();
      } catch (e) { toast && toast(e.message); }
      finally { setExporting(false); }
    };
    const removeSelected = async () => {
      if (!selectedIds.length || deletingBatch) return;
      const targets = data.items.filter(it => selectedIds.includes(Number(it.id)));
      if (!targets.length) return;
      const ok = window.v2Confirm
        ? await window.v2Confirm({
            title: tr("移除收藏"),
            message: tr("確定要移除選取的 {n} 個時刻收藏？", { n: targets.length }),
            confirmLabel: tr("移除收藏"),
            danger: true,
          })
        : true;
      if (!ok) return;
      setDeletingBatch(true);
      const removedIds = new Set();
      let failed = 0;
      try {
        for (const item of targets) {
          try {
            await delJson(`/api/videos/${item.video_id}/bookmarks/${item.id}`);
            removedIds.add(Number(item.id));
          } catch (e) { failed += 1; }
        }
        if (removedIds.size) {
          const nextTotal = Math.max(0, (data.total || 0) - removedIds.size);
          setData(prev => ({
            ...prev,
            total: Math.max(0, (prev.total || 0) - removedIds.size),
            items: prev.items.filter(it => !removedIds.has(Number(it.id))),
          }));
          if (!q.trim() && onTotal) onTotal(nextTotal);
        }
        if (failed) toast && toast(tr("已移除 {n} 個，{m} 個失敗", { n: removedIds.size, m: failed }));
        else toast && toast(tr("已移除 {n} 個收藏", { n: removedIds.size }));
        leaveSelectMode();
      } finally { setDeletingBatch(false); }
    };
    const videoCount = new Set(items.map(it => it.video_id)).size;
    const clipCount = items.filter(it => isClip(it)).length;
    const pointCount = items.length - clipCount;
    const recCount = items.filter(it => it.use_for_recommendation && !it.stale && !it.unavailable).length;
    const staleCount = items.filter(it => it.stale || it.unavailable).length;
    const effectiveFilter = (kindFilter === "clip" && !clipCount)
      || (kindFilter === "point" && !pointCount)
      || (kindFilter === "rec" && !recCount)
      || (kindFilter === "stale" && !staleCount)
      ? "all" : kindFilter;
    const visibleItems = items.filter(it => {
      if (effectiveFilter === "clip") return isClip(it);
      if (effectiveFilter === "point") return !isClip(it);
      if (effectiveFilter === "rec") return Boolean(it.use_for_recommendation && !it.stale && !it.unavailable);
      if (effectiveFilter === "stale") return Boolean(it.stale || it.unavailable);
      return true;
    });
    const repairPreview = sourceRepair && sourceRepair.preview;
    const repairAnchorMs = repairPreview
      ? Number(repairPreview.ts_ms != null ? repairPreview.ts_ms : sourceRepair.item.ts_ms)
      : 0;
    const repairDuration = repairPreview ? Number(repairPreview.duration) : NaN;
    const repairDurationUnavailable = Boolean(repairPreview && !Number.isFinite(repairDuration));
    const repairAnchorOutOfBounds = Boolean(repairPreview && Number.isFinite(repairDuration) &&
      Number.isFinite(repairAnchorMs) && repairAnchorMs > repairDuration * 1000);
    const canConfirmRepair = Boolean(repairPreview && repairPreview.preview_url &&
      repairPreview.revision != null && repairPreview.source_signature &&
      Number.isFinite(repairDuration) && sourceRepair.imageLoaded && !sourceRepair.error && !repairAnchorOutOfBounds &&
      !repairBusy && !sourceRepair.loading);
    const searching = Boolean(q.trim());
    const groups = sort === "video" && !searching
      ? visibleItems.reduce((acc, it) => {
          const last = acc[acc.length - 1];
          if (last && last.video_id === it.video_id) last.items.push(it);
          else acc.push({ video_id: it.video_id, name: (it.video || {}).name, items: [it] });
          return acc;
        }, [])
      : [{ video_id: null, items: visibleItems }];
    const showFilterRow = clipCount > 0 || recCount > 0 || staleCount > 0;

    return html`
      <main ref=${mainRef} class=${"main album-detail-main page-pad v2-moments-main density-" + density}>
        ${onBack ? html`<div class="album-crumb v2-moments-crumb">
          <button class="btn-icon btn-quiet" aria-label=${tr("回相簿列表")} onClick=${onBack}>
            <${Icon} name="chevronLeft" size=${15} /></button>
          <div class="crumb-copy">
            <div class="crumb-title"><small>${tr("相簿 / 時刻收藏")}</small><strong>${tr("時刻收藏")}</strong></div>
            <span class="crumb-meta" role="status">${loading ? tr("正在載入時刻…")
              : loadError ? tr("無法載入時刻") : tr("{n} 個時刻 · {m} 支影片", { n: data.total, m: videoCount })}</span>
          </div>
        </div>` : html`
          <header class="v2-moments-head">
            <div class="v2-moments-head-copy">
              <h1>${tr("時刻收藏")}</h1>
              <span class="v2-moments-meta" role="status">${loading && !items.length ? tr("正在載入時刻…")
                : loadError ? tr("無法載入時刻")
                : tr("{n} 個時刻 · {m} 支影片", { n: data.total, m: videoCount })}${clipCount > 0 && !loading ? ` · ${tr("{n} 個片段", { n: clipCount })}` : ""}</span>
            </div>
            <div class="v2-moments-head-acts">
              ${selectMode ? null : html`
                <button type="button" class="btn-quiet v2-moments-select-toggle" disabled=${!visibleItems.length}
                        onClick=${enterSelectMode} title=${tr("勾選時刻，匯出成原尺寸圖片")}>
                  <${Icon} name="download" size=${14} /><span>${tr("選取匯出")}</span></button>`}
            </div>
          </header>`}

        <div class="v2-moments-bar">
          <div class="v2-moments-search">
            <span class="v2-moments-search-ico" aria-hidden="true"><${IconSearch} size=${14} /></span>
            <input type="search" class="v2-moments-q" value=${q} placeholder=${tr("搜尋收藏的畫面或名稱")}
                   aria-label=${tr("搜尋收藏的畫面或名稱")} onInput=${(e) => setQ(e.target.value)} />
            ${q ? html`
              <button type="button" class="v2-moments-search-clear" aria-label=${tr("清除搜尋")}
                      onClick=${() => setQ("")}><${Icon} name="close" size=${12} /></button>` : null}
          </div>
          ${searching ? html`<span class="v2-moments-sortnote">${tr("依相關度")}</span>` : html`
          <div class="segmented" role="group" aria-label=${tr("排序")}>
            ${[["recent", tr("最近收藏")], ["video", tr("依影片")]].map(([key, label]) => html`
              <button key=${key} class=${sort === key ? "active" : ""} aria-pressed=${sort === key}
                      onClick=${() => setSort(key)}>${label}</button>`)}
          </div>`}
          <div class="segmented v2-moments-density" role="group" aria-label=${tr("縮圖大小")}>
            ${[["compact", tr("密")], ["normal", tr("中")], ["large", tr("疏")]].map(([key, label]) => html`
              <button key=${key} type="button" class=${density === key ? "active" : ""} aria-pressed=${density === key}
                      onClick=${() => changeDensity(key)}>${label}</button>`)}
          </div>
          ${onBack && !selectMode ? html`
            <span class="v2-moments-grow"></span>
            <button type="button" class="btn-quiet v2-moments-select-toggle" disabled=${!visibleItems.length}
                    onClick=${enterSelectMode} title=${tr("勾選時刻，匯出成原尺寸圖片")}>
              <${Icon} name="download" size=${14} /> ${tr("選取匯出")}</button>` : null}
        </div>

        ${showFilterRow ? html`
          <div class="v2-moments-filters" role="group" aria-label=${tr("篩選收藏幀")}>
            <button type="button" class=${"v2-moments-chip" + (effectiveFilter === "all" ? " active" : "")}
                    aria-pressed=${effectiveFilter === "all"} onClick=${() => setKindFilter("all")}>
              ${tr("全部")} <span>${items.length}</span>
            </button>
            ${clipCount > 0 ? html`
              <button type="button" class=${"v2-moments-chip" + (effectiveFilter === "point" ? " active" : "")}
                      aria-pressed=${effectiveFilter === "point"} onClick=${() => setKindFilter(effectiveFilter === "point" ? "all" : "point")}>
                ${tr("單幀")} <span>${pointCount}</span>
              </button>
              <button type="button" class=${"v2-moments-chip" + (effectiveFilter === "clip" ? " active" : "")}
                      aria-pressed=${effectiveFilter === "clip"} onClick=${() => setKindFilter(effectiveFilter === "clip" ? "all" : "clip")}>
                ${tr("片段")} <span>${clipCount}</span>
              </button>` : null}
            ${recCount > 0 ? html`
              <button type="button" class=${"v2-moments-chip" + (effectiveFilter === "rec" ? " active" : "")}
                      aria-pressed=${effectiveFilter === "rec"} onClick=${() => setKindFilter(effectiveFilter === "rec" ? "all" : "rec")}>
                <i class="dot-ok"></i>${tr("用於推薦")} <span>${recCount}</span>
              </button>` : null}
            ${staleCount > 0 ? html`
              <button type="button" class=${"v2-moments-chip warn" + (effectiveFilter === "stale" ? " active" : "")}
                      aria-pressed=${effectiveFilter === "stale"} onClick=${() => setKindFilter(effectiveFilter === "stale" ? "all" : "stale")}>
                <i class="dot-bad"></i>${tr("需修復")} <span>${staleCount}</span>
              </button>` : null}
          </div>` : null}

        ${undoBanner ? html`
          <div class="v2-moments-undo" role="status" aria-live="polite">
            <${Icon} name="trash" size=${14} />
            <span>${tr("已移除 {time} 的收藏", { time: undoBanner.time })}${undoBanner.label ? ` · ${undoBanner.label}` : ""}</span>
            <span class="v2-moments-grow"></span>
            <button type="button" class="btn-secondary v2-moments-undo-btn" onClick=${restoreRemoved}>
              <${Icon} name="undo" size=${13} /> ${tr("復原")}
            </button>
            <button type="button" class="btn-icon btn-quiet" aria-label=${tr("關閉")} onClick=${() => setUndoBanner(null)}>
              <${Icon} name="close" size=${13} />
            </button>
          </div>` : null}

        ${selectMode ? html`
          <div class="v2-moments-selectbar" role="toolbar" aria-label=${tr("選取時刻")}>
            <span class="v2-moments-picked" role="status">${selectedIds.length
              ? tr("已選 {n} 個", { n: selectedIds.length }) : tr("點時刻來選取，Shift 可連選")}</span>
            <button type="button" class="btn-quiet" onClick=${() => setSelectedIds(
                      visibleItems.every(it => isSelected(it.id)) ? [] : visibleItems.map(it => Number(it.id)))}>
              ${visibleItems.length && visibleItems.every(it => isSelected(it.id)) ? tr("全部取消") : tr("全選")}</button>
            <span class="v2-moments-grow"></span>
            <button type="button" class="btn-secondary v2-moments-del-btn" disabled=${!selectedIds.length || deletingBatch || exporting} onClick=${removeSelected}>
              <${Icon} name="trash" size=${14} /> ${deletingBatch ? tr("移除中…") : tr("移除")}</button>
            <button type="button" class="btn-primary" disabled=${!selectedIds.length || exporting || deletingBatch} onClick=${exportPicked}>
              <${Icon} name="download" size=${14} /> ${exporting ? tr("匯出中…") : tr("匯出 {n} 個", { n: selectedIds.length })}</button>
            <button type="button" class="btn-secondary" onClick=${leaveSelectMode}>${tr("完成")}</button>
          </div>` : null}
        ${data.warnings && data.warnings.length ? html`
          <p class="v2-moments-note" role="status">${data.warnings.join(" ")}</p>` : null}

        ${loadError && !loading ? html`
          <div class="empty" role="alert"><div class="empty-inner">
            <h3>${tr("無法載入時刻")}</h3><p>${loadError.message || tr("請稍後重試。")}</p>
            <button class="btn-primary" onClick=${() => loadError.more ? loadMore() : loadRange(loadError.target)}>${tr("重試")}</button>
          </div></div>` : null}
        ${loading && !items.length && !loadError ? html`
          <div class="v2-moments-grid" aria-busy="true" aria-label=${tr("正在載入時刻…")}>
            ${Array.from({ length: 12 }, (_, i) => html`
              <div key=${i} class="v2-moment-skel">
                <div class="v2-moment-skel-img"></div>
              </div>`)}
          </div>` : null}
        ${!visibleItems.length && !loading && !loadError ? html`
          <div class="empty v2-moments-empty"><div class="empty-inner">
            <span class="v2-moments-empty-ico" aria-hidden="true"><${Icon} name="moment" size=${26} /></span>
            <h3>${effectiveFilter !== "all" ? tr("這個篩選沒有項目") : searching ? tr("沒有符合的時刻") : tr("還沒有時刻收藏")}</h3>
            <p>${effectiveFilter !== "all" ? tr("切換回「全部」查看所有收藏幀。")
              : searching ? tr("換個說法描述畫面，或用名稱、檔名找。")
              : tr("播放影片時按 B 或點「收藏這一幀」，就能把精確畫面與片段收進這裡。")}</p>
            ${effectiveFilter !== "all" ? html`
              <button type="button" class="btn-secondary" onClick=${() => setKindFilter("all")}>${tr("顯示全部")}</button>` : null}
            ${searching && effectiveFilter === "all" ? html`
              <button type="button" class="btn-secondary" onClick=${() => setQ("")}>${tr("清除搜尋")}</button>` : null}
          </div></div>` : null}
        ${visibleItems.length > 0 ? groups.map(group => html`
          <section key=${group.video_id || "all"} class="v2-moments-sec">
            ${group.video_id != null ? html`
              <div class="v2-moments-sec-head"><h2>${group.name}</h2><span>${tr("{n} 個時刻", { n: group.items.length })}</span>
                ${selectMode ? html`<button type="button" class="btn-quiet v2-moments-group-pick" onClick=${() => toggleGroup(group)}>
                  ${group.items.every(it => isSelected(it.id)) ? tr("取消這組") : tr("整組選取")}</button>` : null}</div>` : null}
            <div class="v2-moments-grid">
              ${group.items.map(item => html`<${MomentTile} key=${item.id} it=${item} time=${fmtMoment(item, items)}
                selectMode=${selectMode} selected=${isSelected(item.id)}
                editing=${editingId === item.id} editDraft=${editingId === item.id ? editDraft : ""}
                busy=${Boolean(busyIds[item.id])}
                menuOpen=${openMenuId === item.id}
                onToggleMenu=${(id) => setOpenMenuId(prev => prev === id ? null : id)}
                onCloseMenu=${() => setOpenMenuId(null)}
                onEnterSelect=${enterSelectWith}
                longPressProps=${bindLongPress(item.id)}
                consumeLongPress=${consumeLongPress}
                onSelect=${toggleSelected}
                onOpen=${openMoment}
                onRepair=${openSourceRepair}
                onSimilar=${onSimilarFrame ? similarMoment : null}
                onStartEdit=${startEdit}
                onEditDraft=${setEditDraft}
                onCommitEdit=${commitEdit}
                onCancelEdit=${cancelEdit}
                onRemove=${removeMoment}
                onDragStart=${(e, moment) => !moment.stale && !moment.unavailable && window.lisDragStart && window.lisDragStart(e, {
                  kind: "frame", video_id: moment.video_id, ts: moment.ts,
                })}
                onDragEnd=${() => window.lisDragEnd && window.lisDragEnd()} />`)}
            </div>
          </section>`) : null}
        ${items.length < data.total ? html`
          <div class="v2-moments-more">
            <button class="btn-secondary" disabled=${loading} onClick=${loadMore}>
              ${tr("再載入 {n} 個", { n: Math.min(PAGE, data.total - items.length) })}</button>
          </div>` : null}
        ${playing ? html`
          <${VideoPlayerModal} key=${playing.bookmarkId} video=${playing.video} tags=${tags}
            startTs=${playing.ts} bookmarkId=${playing.bookmarkId} replayMode=${playing.replayMode}
            startPaused=${playing.startPaused}
            viewSource="album" onClose=${closePlayer} toast=${toast}
            onSimilarFrame=${onSimilarFrame} />` : null}
        ${sourceRepair ? html`
          <div class="v2-source-repair-backdrop" onMouseDown=${(e) => {
            if (e.target === e.currentTarget && !repairBusy) closeSourceRepair();
          }}>
            <section class="v2-source-repair-dialog" role="dialog" aria-modal="true" tabIndex="-1"
                     aria-labelledby="v2-source-repair-title" aria-describedby="v2-source-repair-description"
                     aria-busy=${sourceRepair.loading || repairBusy} ref=${repairDialogRef}>
              <div class="v2-source-repair-head">
                <div>
                  <p class="v2-source-repair-eyebrow">${tr("來源已變更")}</p>
                  <h2 id="v2-source-repair-title">${tr("預覽並重新綁定")}</h2>
                </div>
              </div>
              <div class="v2-source-repair-body">
                <div class="v2-source-repair-image">
                  ${sourceRepair.loading ? html`<p class="v2-source-repair-status" role="status">${tr("正在擷取目前原檔畫面…")}</p>`
                    : repairPreview && repairPreview.preview_url
                      ? html`<img key=${repairPreview.preview_url} src=${repairPreview.preview_url}
                          alt=${tr("目前原檔在 {time} 的畫面預覽", { time: fmt(repairAnchorMs / 1000) })}
                          onLoad=${() => setSourceRepair(current => current ? { ...current, imageLoaded: true } : current)}
                          onError=${() => setSourceRepair(current => current ? {
                            ...current, imageLoaded: false, error: tr("無法顯示目前原檔預覽"),
                          } : current)} />`
                      : html`<p class="v2-source-repair-status">${tr("目前沒有可顯示的原檔預覽")}</p>`}
                  ${repairPreview && repairPreview.preview_url && !sourceRepair.imageLoaded && !sourceRepair.error
                    ? html`<p class="v2-source-repair-status v2-source-repair-image-loading" role="status">${tr("正在載入預覽圖…")}</p>`
                    : null}
                </div>
                <dl class="v2-source-repair-facts">
                  <div><dt>${tr("收藏時刻")}</dt><dd>${fmt(sourceRepair.item.ts)}</dd></div>
                  <div><dt>${tr("時刻名稱")}</dt><dd>${sourceRepair.item.label || tr("未命名")}</dd></div>
                  <div><dt>${tr("新影片長度")}</dt><dd>${repairPreview && Number.isFinite(repairDuration) ? fmt(repairDuration) : tr("尚未取得")}</dd></div>
                </dl>
                <p id="v2-source-repair-description" class="v2-source-repair-warning">
                  ${tr("確認後會以目前原檔重新綁定，保留原時刻和名稱；片段範圍、推薦設定與相關特徵會清除。重新綁定不會自動定位或播放。")}
                </p>
                ${repairAnchorOutOfBounds ? html`
                  <p class="v2-source-repair-error" role="alert">
                    ${tr("原本時刻晚於新影片長度，無法重新綁定；請保留收藏並另選時刻。")}
                  </p>` : null}
                ${repairDurationUnavailable ? html`
                  <p class="v2-source-repair-error" role="alert">
                    ${tr("無法確認新影片長度，因此不能安全重新綁定。")}
                  </p>` : null}
                ${sourceRepair.error && !repairAnchorOutOfBounds ? html`
                  <div class="v2-source-repair-error" role="alert" aria-live="assertive">
                    <strong>${tr("重新綁定未完成")}</strong><span>${sourceRepair.error}</span>
                  </div>` : null}
              </div>
              <div class="v2-source-repair-actions">
                ${sourceRepair.error || repairAnchorOutOfBounds || repairDurationUnavailable ? html`
                  <button type="button" class="btn-secondary v2-source-repair-retry" disabled=${repairBusy}
                          onClick=${(e) => openSourceRepair(sourceRepair.item, e)}>${tr("重新預覽")}</button>` : null}
                <button type="button" class="btn-secondary v2-source-repair-cancel" disabled=${repairBusy}
                        onClick=${closeSourceRepair}>${tr("取消")}</button>
                <button type="button" class="btn-primary" disabled=${!canConfirmRepair}
                        onClick=${confirmSourceRepair}>${repairBusy ? tr("正在重新綁定…") : tr("確認重新綁定")}</button>
              </div>
            </section>
          </div>` : null}
      </main>`;
  };
})();
