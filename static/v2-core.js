/* Shared frontend primitives, API helpers, and common React UI/hooks (window.V2Core).
   Loaded after vendor/* and i18n.js, before composition.js, v2-*.js, and app.js. */
(() => {
  const R = typeof React !== "undefined" ? React : {};
  const { useState, useEffect, useRef, useCallback } = R;
  const html = typeof htm !== "undefined" && R.createElement ? htm.bind(R.createElement) : null;

  // ---------- media keys, trash & formatting ----------
  const itemKey = (it) => (it && it.type === "video" ? `video:${it.video_id}` : `image:${it && it.id}`);

  const isActiveJob = (j) => Boolean(j && (j.state === "queued" || j.state === "running"));

  function trashedMediaKeys(result) {
    return new Set([
      ...((result && result.trashed) || []).map(id => `image:${id}`),
      ...((result && result.trashed_videos) || []).map(id => `video:${id}`),
    ]);
  }

  function trashSummary(count, failed = []) {
    const message = tr("已移到回收桶 {n} 個項目", { n: count });
    return failed.length
      ? message + " · " + tr("{failed} 個失敗{error}", {
        failed: failed.length,
        error: failed[0] && failed[0].error ? "：" + failed[0].error : "",
      })
      : message;
  }

  function fmtTime(s, { pad = false, floor = false } = {}) {
    if (s == null || isNaN(s)) return pad ? "00:00" : "0:00";
    const n = Math.max(0, Number(s) || 0);
    const total = floor ? Math.floor(n) : Math.round(n);
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const sec = total % 60;
    const mm = (h || pad) ? String(m).padStart(2, "0") : String(m);
    const ss = String(sec).padStart(2, "0");
    return h ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
  }

  const fmtBytes = (n) => {
    if (n == null) return "—";
    if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(1)} GB`;
    if (n >= 1024 ** 2) return `${(n / 1024 ** 2).toFixed(n >= 10 * 1024 ** 2 ? 0 : 1)} MB`;
    if (n >= 1024) return `${Math.round(n / 1024)} KB`;
    return `${n} B`;
  };

  // ---------- API helpers ----------
  async function api(path, opts) {
    const res = await fetch(path, opts);
    if (res.status === 401) {
      let data = null;
      try { data = await res.json(); } catch (e) {}
      const d = data && data.detail;
      const cleanPath = typeof path === "string" ? path.split("?")[0] : "";
      if (cleanPath === "/api/auth/login") {
        const err = new Error((typeof d === "string" && d) || "unauthenticated");
        err.code = "unauthorized";
        err.status = 401;
        if (d !== undefined) err.detail = d;
        throw err;
      }
      if (typeof window !== "undefined" && typeof window.dispatchEvent === "function" && typeof Event === "function") {
        window.dispatchEvent(new Event("unauthorized"));
      }
      const err = new Error("unauthenticated");
      err.code = "unauthorized";
      err.status = 401;
      throw err;
    }
    if (!res.ok) {
      let data = null;
      try { data = await res.json(); } catch (e) {}
      const d = data && data.detail;
      if (d && typeof d === "object" && d.code) {
        const err = new Error(d.message || d.code);
        err.code = d.code;
        err.axis = d.axis || null;
        err.status = res.status;
        err.detail = d;
        throw err;
      }
      const msg = (typeof d === "string" && d) || res.statusText || tr("伺服器回應 {status}。", { status: res.status });
      const err = new Error(msg);
      err.code = res.status === 422 ? "shape" : "http";
      err.axis = null;
      err.status = res.status;
      if (d !== undefined) err.detail = d;
      throw err;
    }
    const data = await res.json();
    if (opts && opts.method === "POST" && (path === "/api/trash" || path === "/api/duplicate-review/trash-exact")) {
      const removed = trashedMediaKeys(data);
      if (removed.size && typeof window !== "undefined" && typeof window.dispatchEvent === "function" && typeof CustomEvent === "function") {
        window.dispatchEvent(new CustomEvent("media-trashed", { detail: removed }));
      }
    }
    return data;
  }

  const post = (path, body) => api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body != null ? JSON.stringify(body) : undefined,
  });
  const del = (path) => api(path, { method: "DELETE" });
  const patch = (path, body) => api(path, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  const put = (path, body) => api(path, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });

  // Record views as the signal for Serendipity; brief opens are usually misclicks or
  // re-renders, so discard durations under 500ms. Fire-and-forget so failures never interrupt browsing.
  function recordView(media, mediaId, { ts = null, dwellMs = 0, source = "" } = {}) {
    if (!mediaId || dwellMs < 500) return;
    post("/api/views", { media, media_id: mediaId, ts, dwell_ms: Math.round(dwellMs), source }).catch(() => {});
  }

  // ---------- media URLs ----------
  const imageAssetVersion = (item) => item && (item.mtime != null || item.size != null)
    ? `?v=${encodeURIComponent(`${Math.round((item.mtime || 0) * 1000)}-${item.size || 0}`)}`
    : "?v=asset-cache-v2";
  const imageThumbUrl = (imageId, item) => `/api/thumb/${imageId}${imageAssetVersion(item)}`;
  const imageFileUrl = (imageId, item) => `/api/file/${imageId}${imageAssetVersion(item)}`;
  const videoThumbUrl = (videoId, ts) =>
    `/api/video-thumb/${videoId}/${Math.round((ts || 0) * 1000)}?v=video-thumb-repair-v1`;
  const personThumbUrl = (p) => p.cover_image_id
    ? imageThumbUrl(p.cover_image_id, p)
    : videoThumbUrl(p.cover_video_id, p.cover_ts);

  // ---------- icons & shared components ----------
  const ICON_PATHS = {
    home: "M4 11l8-6 8 6v8a1 1 0 01-1 1h-4v-6H9v6H5a1 1 0 01-1-1z",
    library: "M4 6h16v12H4zM4 14l4-3 3 2 3-3 6 5",
    albums: "M4 8h7l1.5 2H20v9H4zM7 8V6h5v2",
    lucky: "M12 4l2.2 5.2L20 10l-4 3.7L17 20l-5-2.8L7 20l1-6.3L4 10l5.8-.8z",
    people: "M9 11a3 3 0 100-6 3 3 0 000 6zM2 20c1.4-3.2 4-4.8 7-4.8s5.6 1.6 7 4.8M16 6.2a3 3 0 010 5.6M18 15.4c2 .8 3.4 2.3 4 4.6",
    label: "M4 6h9l7 6-7 6H4zM8 12h.01",
    review: "M5 12l4 4 10-10M5 19h9",
    tags: "M4 5h6l10 10-5 5L5 10zM8 9h.01",
    dups: "M8 4h9v9H8zM4 8h9v9H4",
    trash: "M5 7h14M9 7V5h6v2M7 7l1 13h8l1-13",
    folder: "M3 7a2 2 0 012-2h4l2 2h8a2 2 0 012 2v8a2 2 0 01-2 2H5a2 2 0 01-2-2z",
    filter: "M4 7h16M7 12h10M10 17h4",
    similar: "M4 12a8 8 0 1016 0 8 8 0 00-16 0M9 12h6M12 9v6",
    pose: "M12 5.5a1.5 1.5 0 100 3 1.5 1.5 0 000-3M12 9v5M12 11l-3.5 2M12 11l3.5 2M12 14l-2 5M12 14l2 5",
    person: "M12 11a3 3 0 100-6 3 3 0 000 6zM5 20c1.4-3.2 4-4.8 7-4.8s5.6 1.6 7 4.8",
    scene: "M4 18h16M4 18V6h16v12M7 14l3.5-4 2.5 2.6L16 9l3 5",
    clothing: "M9.5 4l2.5 1.8L14.5 4 19 6.6 17 10l-1.4-.8V20H8.4V9.2L7 10 5 6.6z",
    interaction: "M8.5 7.5a2 2 0 100-4 2 2 0 000 4M15.5 7.5a2 2 0 100-4 2 2 0 000 4M3.5 19c.6-3 2.3-4.7 5-4.7M20.5 19c-.6-3-2.3-4.7-5-4.7M9.5 19c.4-2 1.3-3 2.5-3s2.1 1 2.5 3",
    chevronRight: "M9 6l6 6-6 6",
    chevronLeft: "M15 5l-7 7 7 7",
    chevronDown: "M6 9l6 6 6-6",
    close: "M6 6l12 12M18 6L6 18",
    warn: "M12 4l9 16H3zM12 10v4m0 3v.5",
    info: "M12 4a8 8 0 100 16 8 8 0 000-16M12 8h.01M12 11v5",
    up: "M12 19V6M6 12l6-6 6 6",
    down: "M12 5v13M6 12l6 6 6-6",
    star: "M12 20s-7-4.6-7-9.4A3.9 3.9 0 0112 8a3.9 3.9 0 017 2.6c0 4.8-7 9.4-7 9.4z",
    dice: "M12 4l2.2 5.2L20 10l-4 3.7L17 20l-5-2.8L7 20l1-6.3L4 10l5.8-.8z",
    play: "M8 5l12 7-12 7z",
    more: "M5 12h.01M12 12h.01M19 12h.01",
    refresh: "M4 4v5h5M20 20v-5h-5M4.6 15a8 8 0 0014.8 2M19.4 9A8 8 0 004.6 7",
    grid: "M4 4h7v7H4zM13 4h7v7h-7zM4 13h7v7H4zM13 13h7v7h-7z",
    compose: "M4 7h9M17 7h3M15 4.5v5M4 12h3M11 12h9M9 9.5v5M4 17h12M20 17h0M16 14.5v5",
    exposure: "M12 4a8 8 0 100 16 8 8 0 000-16M12 4v16M12 8a4 4 0 010 8",
    explore: "M12 3a9 9 0 100 18 9 9 0 000-18zM15 9l-2 4-4 2 2-4z",
    timeline: "M3 5h18v14H3zM3 15l5-4 4 3 3-3 6 5",
    folderOpen: "M4 8h7l1.5 2H20v9H4z",
    moment: "M7 4.5h10v15l-5-3.6-5 3.6z",
    pin: "M9 4h6l-1 6 3 3H7l3-3zM12 13v7",
    labelLines: "M4 7h16M7 12h10M10 17h4",
    shield: "M12 3l8 4v6c0 4-3.4 7-8 8-4.6-1-8-4-8-8V7z",
    check: "M5 12l4 4 10-10",
    organize: "M4 6h16M4 12h16M4 18h9",
    gear: "M12 9a3 3 0 100 6 3 3 0 000-6zM12 3v2m0 14v2M5 7l1.6 1M17.4 16l1.6 1M5 17l1.6-1M17.4 8L19 7",
    plus: "M12 5v14M5 12h14",
    tagLines: "M4 6h16M4 12h10M4 18h7",
    download: "M12 4v10m-4-3 4 4 4-4M5 20h14",
    upload: "M12 16V4m-4 4 4-4 4 4M4 16v2a2 2 0 002 2h12a2 2 0 002-2v-2",
    panel: "M3 5h18v14H3zM15 5v14",
    refine: "M4 7h16M4 12h10M4 17h6",
    folderPlus: "M3 7a2 2 0 012-2h4l2 2h8a2 2 0 012 2v8a2 2 0 01-2 2H5a2 2 0 01-2-2zM12 10.5v5M9.5 13h5",
    undo: "M9 14L4 9l5-5M4 9h10.5a5.5 5.5 0 010 11H11",
    image: "M4 5h16v14H4zM4 16l5-5 4 4 2-2 5 5M15.5 9h.01",
    swap: "M16 4l4 4-4 4M20 8H4M8 20l-4-4 4-4M4 16h16",
    circle: "M12 4a8 8 0 100 16 8 8 0 000-16",
    square: "M5 4h14a1 1 0 011 1v14a1 1 0 01-1 1H5a1 1 0 01-1-1V5a1 1 0 011-1z",
    hand: "M9 12V5.5a1.5 1.5 0 013 0V11m0-2a1.5 1.5 0 013 0v2m0-1a1.5 1.5 0 013 0v4.5a5.5 5.5 0 01-5.5 5.5h-.8a5 5 0 01-4.1-2.1L5 15.4a1.5 1.5 0 012.4-1.8L9 15.5",
    zoomIn: "M11 5a6 6 0 100 12 6 6 0 000-12M20 20l-4.2-4.2M11 8.5v5M8.5 11h5",
    zoomOut: "M11 5a6 6 0 100 12 6 6 0 000-12M20 20l-4.2-4.2M8.5 11h5",
    maximize: "M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5",
    minimize: "M9 4v5H4M20 9h-5V4M15 20v-5h5M4 15h5v5",
    copy: "M9 9h10v10H9zM5 15H4a1 1 0 01-1-1V4a1 1 0 011-1h10a1 1 0 011 1v1",
    filmstrip: "M3 6h18v12H3zM7 6v12M17 6v12M3 10h4M3 14h4M17 10h4M17 14h4",
    keyboard: "M3 7h18v10H3zM7 10h.01M10 10h.01M13 10h.01M16 10h.01M8 14h8",
    help: "M12 4a8 8 0 100 16 8 8 0 000-16M9.6 9.5a2.4 2.4 0 014.6.8c0 1.6-2.2 2-2.2 3.2M12 16.8h.01",
  };

  function Icon({ name, size = 15, style, className = "" }) {
    const d = ICON_PATHS[name];
    if (!d) return null;
    return html`<svg width=${size} height=${size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
      stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" class=${className}
      style=${style} aria-hidden="true"><path d=${d} /></svg>`;
  }

  function LoadFailure({ error, onRetry }) {
    return html`<div class="notice err" role="alert">
      <span>${error}</span> <button type="button" class="btn-secondary small" onClick=${onRetry}>${tr("重試")}</button>
    </div>`;
  }

  function SelectCheck({ checked, onToggle, label }) {
    return html`
      <button type="button" class=${`select-check ${checked ? "checked" : ""}`}
              role="checkbox" aria-checked=${checked}
              aria-label=${label || (checked ? "取消選取" : "選取")}
              title=${checked ? "取消選取" : "選取"}
              onClick=${(event) => { event.stopPropagation(); onToggle(event); }}>
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12.4 10 17.4 19 7.2" /></svg>
      </button>`;
  }

  function VideoThumbnail({ videoId, ts, alt = "", className = "", exact = false }) {
    const src = exact
      ? `/api/videos/${videoId}/moment-thumb/${Math.round((ts || 0) * 1000)}`
      : videoThumbUrl(videoId, ts);
    const [failed, setFailed] = useState(false);
    useEffect(() => setFailed(false), [src]);
    if (failed) return html`
      <div class=${`media-placeholder ${className}`.trim()} role="img"
           aria-label=${`${alt || "影片"}縮圖無法顯示`}>
        <span>▶</span><small>縮圖無法顯示</small>
      </div>`;
    return html`<img class=${className} src=${src} loading="lazy" alt=${alt}
                      onError=${() => setFailed(true)} />`;
  }

  function ViewerFilmstrip({ items, activeIndex, onSelect, label }) {
    const trackRef = useRef(null);
    const initRef = useRef(false);
    const list = Array.isArray(items) ? items : [];
    const FILM_HALF = 20;
    const start = activeIndex >= 0 ? Math.max(0, activeIndex - FILM_HALF) : 0;
    const end = activeIndex >= 0 ? Math.min(list.length, activeIndex + FILM_HALF + 1) : 0;
    const slice = list.slice(start, end);

    useEffect(() => {
      const track = trackRef.current;
      if (!track || activeIndex < 0) {
        initRef.current = false;
        return;
      }
      const active = track.querySelector(".vw-film-item.on");
      if (!active) return;
      const targetLeft = active.offsetLeft - (track.clientWidth - active.offsetWidth) / 2;
      if (typeof track.scrollTo === "function") {
        track.scrollTo({
          left: Math.max(0, targetLeft),
          behavior: initRef.current ? "smooth" : "auto",
        });
      }
      initRef.current = true;
    }, [activeIndex, list.length]);

    if (!slice.length) return null;
    return html`
      <div class="vw-filmstrip" aria-label=${label || tr("媒體縮圖列")} onClick=${(e) => e.stopPropagation()}>
        <div ref=${trackRef} class="vw-filmstrip-track">
          ${slice.map((it, offset) => {
            const targetIdx = start + offset;
            const active = targetIdx === activeIndex;
            const isVideo = it.type === "video";
            const key = isVideo ? `v:${it.video_id}` : `i:${it.id}`;
            const title = (it.path ? String(it.path).split(/[\\/]/).pop() : it.name) || `#${isVideo ? it.video_id : it.id}`;
            const videoTs = it.cover_ts ?? it.preview_ts ?? it.rep_ts ?? 0;
            return html`
              <button key=${key} type="button"
                      class=${"vw-film-item" + (active ? " on" : "") + (isVideo ? " is-video" : "")}
                      aria-current=${active ? "true" : undefined}
                      title=${`${targetIdx + 1} / ${list.length} · ${title}`}
                      onClick=${(e) => { e.stopPropagation(); if (!active && onSelect) onSelect(targetIdx, it); }}>
                ${isVideo
                  ? html`<${VideoThumbnail} videoId=${it.video_id} ts=${videoTs} exact=${it.cover_ts != null} alt=${title} />`
                  : html`<img src=${imageThumbUrl(it.id, it)} loading="lazy" alt=${title} draggable="false" />`}
                ${isVideo ? html`<span class="vw-film-vid" aria-hidden="true">▶</span>` : null}
              </button>`;
          })}
        </div>
      </div>`;
  }

  // ---------- shared hooks ----------
  function useMediaRestored(onRestore) {
    const latest = useRef(onRestore);
    latest.current = onRestore;
    useEffect(() => {
      const restore = (event) => latest.current(event.detail);
      window.addEventListener("media-restored", restore);
      return () => window.removeEventListener("media-restored", restore);
    }, []);
  }

  function useLongPress(onLongPress, ms = 420) {
    const cbRef = useRef(onLongPress);
    cbRef.current = onLongPress;
    const timer = useRef(null);
    const resetFiredRef = useRef(null);
    const startRef = useRef(null);
    const fired = useRef(false);
    const cancel = useCallback(() => {
      if (timer.current) { clearTimeout(timer.current); timer.current = null; }
      startRef.current = null;
    }, []);
    const clearReset = useCallback(() => {
      if (resetFiredRef.current) { clearTimeout(resetFiredRef.current); resetFiredRef.current = null; }
    }, []);
    useEffect(() => () => { cancel(); clearReset(); }, [cancel, clearReset]);
    const scheduleReset = useCallback(() => {
      if (!fired.current) return;
      clearReset();
      resetFiredRef.current = setTimeout(() => { fired.current = false; resetFiredRef.current = null; }, 600);
    }, [clearReset]);
    const release = useCallback(() => {
      cancel();
      scheduleReset();
    }, [cancel, scheduleReset]);
    const bind = (...args) => ({
      onPointerDown: (event) => {
        if (event.isPrimary === false) return;
        if (event.pointerType === "mouse" && event.button !== 0) return;
        if (event.target && event.target.closest && event.target.closest(
          "button.v2-tile-check, button.select-check, button.v2-moment-more-btn, .v2-moment-menu, button.card-remove, button.tile-act, button.v2-moment-repair, input, textarea, select, a[download]",
        )) return;
        clearReset();
        fired.current = false;
        cancel();
        startRef.current = { x: event.clientX, y: event.clientY };
        const delay = event.pointerType === "mouse" ? Math.max(ms, 500) : ms;
        timer.current = setTimeout(() => {
          timer.current = null;
          startRef.current = null;
          fired.current = true;
          try { if (typeof navigator !== "undefined" && navigator.vibrate) navigator.vibrate(12); } catch (e) {}
          cbRef.current(...args);
        }, delay);
      },
      onPointerMove: (event) => {
        if (!timer.current || !startRef.current) return;
        if (Math.hypot(event.clientX - startRef.current.x, event.clientY - startRef.current.y) > 10) cancel();
      },
      onPointerUp: release,
      onPointerCancel: release,
      onDragStart: release,
      onContextMenu: (event) => {
        if (timer.current || fired.current || (event.pointerType && event.pointerType !== "mouse")) {
          event.preventDefault();
        }
      },
    });
    const consume = () => {
      clearReset();
      const was = fired.current;
      fired.current = false;
      return was;
    };
    return [bind, consume];
  }

  function useDialogFocus({
    open = true,
    containerRef,
    onClose = null,
    initialFocusRef = null,
    initialSelector = null,
    restoreFocus = true,
    trapFocusIn = false,
    lockScroll = false,
    raf = false,
    capture = true,
    onKeyDown = null,
  } = {}) {
    const onCloseRef = useRef(onClose);
    onCloseRef.current = onClose;
    const onKeyDownRef = useRef(onKeyDown);
    onKeyDownRef.current = onKeyDown;

    useEffect(() => {
      if (!open) return undefined;
      const el = containerRef && containerRef.current;
      if (!el) return undefined;
      const prev = typeof document !== "undefined" ? document.activeElement : null;
      const prevOverflow = lockScroll && typeof document !== "undefined" ? document.body.style.overflow : null;
      if (lockScroll && typeof document !== "undefined") document.body.style.overflow = "hidden";

      const focusable = () => [...el.querySelectorAll(
        'button:not(:disabled), [href], input:not(:disabled), select:not(:disabled), textarea:not(:disabled), summary, [tabindex]:not([tabindex="-1"])',
      )].filter(node => !node.hasAttribute("hidden") && !node.closest("[inert]")
        && (typeof node.getClientRects !== "function" || node.getClientRects().length));

      const focusInitial = () => {
        const target = (initialFocusRef && initialFocusRef.current)
          || (initialSelector && el.querySelector(initialSelector))
          || focusable()[0]
          || el;
        if (target && typeof target.focus === "function") target.focus({ preventScroll: true });
      };

      let rafId = 0;
      if (raf && typeof requestAnimationFrame === "function") rafId = requestAnimationFrame(focusInitial);
      else focusInitial();

      const handleKey = (e) => {
        if (onKeyDownRef.current && onKeyDownRef.current(e) === true) return;
        if (e.key === "Escape" && onCloseRef.current && !e.defaultPrevented) {
          e.preventDefault();
          e.stopPropagation();
          onCloseRef.current();
          return;
        }
        if (e.key === "Tab") {
          const nodes = focusable();
          if (!nodes.length) {
            e.preventDefault();
            if (typeof el.focus === "function") el.focus({ preventScroll: true });
            return;
          }
          const first = nodes[0];
          const last = nodes[nodes.length - 1];
          const active = document.activeElement;
          if (!el.contains(active) || (e.shiftKey && active === first) || (!e.shiftKey && active === last)) {
            e.preventDefault();
            if (capture) e.stopPropagation();
            (e.shiftKey ? last : first).focus({ preventScroll: true });
          }
        }
      };

      const handleFocusIn = (e) => {
        if (trapFocusIn && !el.contains(e.target)) focusInitial();
      };

      const keyTarget = typeof window !== "undefined" ? window : document;
      keyTarget.addEventListener("keydown", handleKey, capture);
      if (trapFocusIn && typeof document !== "undefined") document.addEventListener("focusin", handleFocusIn);

      return () => {
        if (rafId && typeof cancelAnimationFrame === "function") cancelAnimationFrame(rafId);
        keyTarget.removeEventListener("keydown", handleKey, capture);
        if (trapFocusIn && typeof document !== "undefined") document.removeEventListener("focusin", handleFocusIn);
        if (lockScroll && typeof document !== "undefined") document.body.style.overflow = prevOverflow;
        if (restoreFocus && prev && prev.isConnected && typeof prev.focus === "function") {
          prev.focus({ preventScroll: true });
        }
      };
    }, [open, containerRef, initialFocusRef, initialSelector, restoreFocus, trapFocusIn, lockScroll, raf, capture]);
  }

  const exports = {
    api, post, put, del, patch,
    imageAssetVersion, imageThumbUrl, imageFileUrl, videoThumbUrl, personThumbUrl,
    fmtTime, fmtBytes, itemKey, isActiveJob, recordView, trashedMediaKeys, trashSummary,
    Icon, LoadFailure, SelectCheck, VideoThumbnail, ViewerFilmstrip,
    useMediaRestored, useLongPress, useDialogFocus,
  };

  if (typeof window !== "undefined") {
    window.V2Core = exports;
    Object.assign(window, exports);
  }
  if (typeof globalThis !== "undefined") {
    globalThis.V2Core = exports;
    Object.assign(globalThis, exports);
  }
})();
