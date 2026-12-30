/* Layout components for the v2 Library view.
     v2GroupItems      groups results into timeline dates (or a single relevance group)
     v2JustifyRows     justified rows: fixed row height, widths scaled by original aspect ratio
     V2Timeline        sticky date header (with group-select circle) + justified rows
     V2DateScrubber    right-side full date scrubber
     V2FilterRail      left 42px filter rail
     V2Chip            single active filter chip
   Tiles (thumbnail, badges, checkbox) are rendered by the Library view; this file handles layout.
   app.js helpers are resolved at render time (this script loads before app.js). */
(() => {
  const { useState, useEffect, useRef, useCallback, useMemo } = React;
  const html = htm.bind(React.createElement);

  // ---------- Grouping ----------
  const WEEKDAY = [tr("星期日"), tr("星期一"), tr("星期二"), tr("星期三"), tr("星期四"), tr("星期五"), tr("星期六")];
  // taken_at is a naive EXIF ISO string; indexed_at is timezone-aware.
  // Fall back to file mtime when missing (matches backend sort fallback,
  // so grouping and sorting use the same timestamp).
  const itemDate = (it, mode = "date") => {
    if (mode === "added" && it && it.indexed_at) {
      const d = new Date(it.indexed_at);
      if (!Number.isNaN(d.getTime())) return d;
    } else if (mode !== "added" && it && it.taken_at) {
      const m = /^(\d{4})[-:](\d{2})[-:](\d{2})/.exec(String(it.taken_at));
      if (m) return new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
    }
    if (it && it.mtime) return new Date(Number(it.mtime) * 1000);
    return null;
  };
  const dayKey = (d) => d ? `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}` : "unknown";
  window.v2ItemDate = itemDate;

  // mode: "date" (group by capture date) | "added" (group by indexed date) | "relevance" (single group)
  window.v2GroupItems = (items, mode, total) => {
    const entries = items.map((it, idx) => ({ it, idx }));
    if (mode !== "date" && mode !== "added") {
      return entries.length ? [{
        key: mode, month: null,
        title: tr("依相關度排序"),
        sub: tr("{n} 個結果", { n: (total || entries.length).toLocaleString() }),
        entries,
      }] : [];
    }
    const groups = [];
    let cur = null;
    entries.forEach(e => {
      const d = itemDate(e.it, mode);
      const k = dayKey(d);
      if (!cur || cur.key !== k) {
        cur = { key: k, date: d, entries: [] };
        groups.push(cur);
      }
      cur.entries.push(e);
    });
    // When a day spans pagination boundaries, merge with the previous cur.key group above;
    // jumping back to earlier dates only occurs in relevance mode.
    const seenKeys = new Map();
    return groups.map(g => {
      const d = g.date;
      const n = g.entries.length;
      const videos = g.entries.filter(e => e.it.type === "video").length;
      const count = (seenKeys.get(g.key) || 0) + 1;
      seenKeys.set(g.key, count);
      return {
        key: count === 1 ? g.key : `${g.key}#${count}`,
        month: d ? `${d.getFullYear()}-${d.getMonth() + 1}` : "unknown",
        year: d ? d.getFullYear() : null,
        monthNum: d ? d.getMonth() + 1 : null,
        title: d ? tr("{year} 年 {month} 月 {day} 日", { year: d.getFullYear(), month: d.getMonth() + 1, day: d.getDate() }) : tr("日期不明"),
        sub: [d ? WEEKDAY[d.getDay()] : null, tr("{n} 個項目", { n }), videos ? tr("含 {n} 段影片", { n: videos }) : null].filter(Boolean).join(" · "),
        entries: g.entries,
      };
    });
  };

  // ---------- Justified rows ----------
  // Fixed target row height (compact 116 / comfortable 158) with widths proportional to aspect ratio. Greedily fill
  // until adding the next item exceeds width, then pick whichever keeps the scale closest to 1 — scale only affects
  // width and thumbnails use object-fit: cover, so a few percent difference only trims edges slightly.
  const arOf = (it) => {
    const w = Number(it && it.width), h = Number(it && it.height);
    const ar = w > 0 && h > 0 ? w / h : 1.333;
    return Math.min(2.4, Math.max(0.5, ar));
  };
  window.v2JustifyRows = (entries, width, H, gap = 4) => {
    const W = Math.max(200, width || 1000);
    const rows = [];
    let row = [], sum = 0;
    const flush = (last) => {
      if (!row.length) return;
      const avail = W - gap * (row.length - 1);
      const scale = last ? Math.min(1, avail / (sum * H)) : avail / (sum * H);
      rows.push({ h: H, last, tiles: row.map(r => ({ ...r, w: Math.max(40, r.ar * H * scale) })) });
      row = []; sum = 0;
    };
    entries.forEach(e => {
      const ar = arOf(e.it);
      const nextSum = sum + ar;
      const need = nextSum * H + gap * row.length;
      if (row.length && need > W) {
        const without = (W - gap * (row.length - 1)) / (sum * H);       // > 1: stretch wider
        const withIt = (W - gap * row.length) / (nextSum * H);           // < 1: shrink narrower
        if (Math.abs(1 - withIt) < Math.abs(without - 1)) {
          row.push({ ...e, ar }); sum = nextSum; flush(false); return;
        }
        flush(false);
      }
      row.push({ ...e, ar }); sum += ar;
    });
    flush(true);
    return rows;
  };

  // ---------- Timeline ----------
  window.V2Timeline = function V2Timeline({ groups, density, width, renderTile, isSelected, onToggleGroup, hideSingleHeader = false }) {
    const H = density === "dense" ? 116 : 158;
    return html`${groups.map(g => {
      const keys = g.entries;
      const selectedN = keys.filter(e => isSelected(e.it)).length;
      const allOn = selectedN > 0 && selectedN === keys.length;
      const showHead = !(hideSingleHeader && groups.length === 1 && !selectedN);
      const rows = window.v2JustifyRows(g.entries, width - 4, H, 4);
      return html`
        <section class="v2-tl-group" key=${g.key} id=${`tlg-${g.key}`} data-month=${g.month || ""}>
          ${showHead ? html`
          <div class="v2-tl-head">
            <button type="button" class=${"v2-tl-groupcheck" + (allOn ? " on" : selectedN ? " some" : "")}
                    aria-label=${allOn ? tr("取消選取 {title} 整組", { title: g.title }) : tr("選取 {title} 整組", { title: g.title })}
                    aria-pressed=${allOn ? "true" : selectedN ? "mixed" : "false"} onClick=${() => onToggleGroup(g, !allOn)}>${allOn ? "✓" : selectedN ? "–" : ""}</button>
            <span class="v2-tl-title">${g.title}</span>
            <span class="v2-tl-sub">${g.sub}</span>
          </div>` : null}
          ${rows.map((r, ri) => html`
            <div class="v2-tl-row" key=${ri} style=${{ height: r.h + "px" }}>
              ${r.tiles.map(t => renderTile(t.it, t.idx, t.w, r.h, r.last))}
            </div>`)}
        </section>`;
    })}`;
  };

  // ---------- Date scrubber ----------
  // The complete month index comes with the first result page; cards remain paged.
  window.V2DateScrubber = function V2DateScrubber({ groups, months = [], scrollEl, loadedStart = 0, onJump }) {
    const [active, setActive] = useState(null);
    const [hover, setHover] = useState(null);
    const [dragging, setDragging] = useState(false);
    const lastDragMonth = useRef(null);
    const dragTargetRef = useRef(null);
    const marks = useMemo(() => {
      const source = months.length ? months : groups.filter(g => g.month && g.year);
      const seen = new Set();
      return source.filter(m => !seen.has(m.month) && seen.add(m.month));
    }, [groups, months]);
    useEffect(() => {
      if (!scrollEl) return;
      let raf = 0;
      const onScroll = () => {
        cancelAnimationFrame(raf);
        raf = requestAnimationFrame(() => {
          const top = scrollEl.getBoundingClientRect().top + 40;
          let cur = null;
          for (const sec of scrollEl.querySelectorAll(".v2-tl-group")) {
            if (sec.getBoundingClientRect().top <= top) cur = sec.dataset.month; else break;
          }
          setActive(cur || (groups[0] && groups[0].month) || null);
        });
      };
      onScroll();
      scrollEl.addEventListener("scroll", onScroll, { passive: true });
      return () => { scrollEl.removeEventListener("scroll", onScroll); cancelAnimationFrame(raf); };
    }, [scrollEl, groups]);
    if (!marks.length) return null;
    const go = (m, { allowJump = true } = {}) => {
      const fullyLoaded = m.offset == null || m.offset >= loadedStart;
      const el = fullyLoaded && scrollEl
        && [...scrollEl.querySelectorAll(".v2-tl-group")].find(s => s.dataset.month === m.month);
      if (el && scrollEl) {
        const zoom = scrollEl.offsetHeight ? scrollEl.getBoundingClientRect().height / scrollEl.offsetHeight : 1;
        const top = (el.getBoundingClientRect().top - scrollEl.getBoundingClientRect().top) / zoom + scrollEl.scrollTop;
        scrollEl.scrollTo({ top: Math.max(0, top - 4), behavior: "smooth" });
      } else if (allowJump && onJump && m.offset != null) {
        onJump(m);
      }
    };
    const label = m => tr("{year} 年 {month} 月", { year: m.year, month: m.monthNum });
    // Suppress colliding year labels, retaining the first and last years.
    const yearStarts = marks.map((m, i) => i === 0 || m.year !== marks[i - 1].year ? i : -1).filter(i => i >= 0);
    const lastYear = yearStarts[yearStarts.length - 1];
    const visibleYears = new Set([0, lastYear]);
    let previous = 0;
    yearStarts.slice(1, -1).forEach(i => {
      if ((i - previous) / Math.max(1, marks.length - 1) >= .08
          && (lastYear - i) / Math.max(1, marks.length - 1) >= .08) {
        visibleYears.add(i); previous = i;
      }
    });
    const atPointer = (e, allowWide = false) => {
      const rect = e.currentTarget.querySelector(".v2-scrub-track").getBoundingClientRect();
      if (!allowWide && (e.clientX < rect.right - 22 || e.clientY < rect.top - 6 || e.clientY > rect.bottom + 6)) return null;
      const ratio = Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(1, rect.height)));
      return marks[Math.round(ratio * (marks.length - 1))];
    };
    const onPointerDown = (e) => {
      if (e.button !== 0 && e.pointerType === "mouse") return;
      const m = atPointer(e, true);
      if (!m) return;
      e.currentTarget.setPointerCapture?.(e.pointerId);
      setDragging(true);
      setHover(m.month);
      lastDragMonth.current = m.month;
      dragTargetRef.current = m;
      go(m, { allowJump: false });
    };
    const onPointerMove = (e) => {
      const m = atPointer(e, dragging);
      setHover(m ? m.month : null);
      if (dragging && m) {
        dragTargetRef.current = m;
        if (m.month !== lastDragMonth.current) {
          lastDragMonth.current = m.month;
          go(m, { allowJump: false });
        }
      }
    };
    const endDrag = (e) => {
      if (!dragging) return;
      if (e.currentTarget.hasPointerCapture?.(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
      const target = dragTargetRef.current;
      dragTargetRef.current = null;
      setDragging(false);
      lastDragMonth.current = null;
      if (e.type === "pointerup" && target) go(target, { allowJump: true });
    };
    return html`
      <nav class=${"v2-scrub" + (dragging ? " dragging" : "")} aria-label=${tr("日期捲軸")}
           onPointerDown=${onPointerDown} onPointerMove=${onPointerMove}
           onPointerUp=${endDrag} onPointerCancel=${endDrag}
           onMouseLeave=${() => { if (!dragging) setHover(null); }}>
        <div class="v2-scrub-track">
          ${marks.map((m, i) => {
            const pos = marks.length === 1 ? 0 : i / (marks.length - 1) * 100;
            const major = visibleYears.has(i);
            return html`
              <button key=${m.month} type="button" aria-label=${label(m)}
                      class=${"v2-scrub-mark" + (active === m.month ? " on" : "") + (hover === m.month ? " is-hover" : "")}
                      style=${{ top: pos + "%" }}
                      onClick=${e => { if (!e.detail) { e.stopPropagation(); go(m); } }}
                      onFocus=${() => setHover(m.month)} onBlur=${() => setHover(null)}>
                ${major ? html`<span class="v2-scrub-year">${m.year}</span>` : null}
                <span class="v2-scrub-tick"></span>
              </button>
              ${hover === m.month ? html`<span class="v2-scrub-tooltip" style=${{ top: pos + "%" }}>${label(m)}</span>` : null}`;
          })}
        </div>
      </nav>`;
  };

  // ---------- Filter chips & popover (horizontal pills + unified filter dialog) ----------
  const FACET_ICONS = {
    all: "M4 6h16M7 12h10M10 18h4",
    tags: "M20.59 13.41l-7.17 7.17a2 2 0 01-2.83 0L2 12V2h10l8.59 8.59a2 2 0 010 2.82zM7 7h.01",
    people: "M17 21v-2a4 4 0 00-4-4H5a4 4 0 00-4 4v2M9 11a4 4 0 100-8 4 4 0 000 8zM23 21v-2a4 4 0 00-3-3.87M16 3.13a4 4 0 010 7.75",
    date: "M8 2v4M16 2v4M3 10h18M5 4h14a2 2 0 012 2v14a2 2 0 01-2 2H5a2 2 0 01-2-2V6a2 2 0 012-2z",
    location: "M3 7a2 2 0 012-2h4l2 2h8a2 2 0 012 2v8a2 2 0 01-2 2H5a2 2 0 01-2-2z",
    nud: "M12 3l8 4v6c0 4-3.5 7-8 8-4.5-1-8-4-8-8V7z",
    similar: "M4 5h16v14H4z M4 15l4-4 3 3 3-3 6 5 M9 9.5a1 1 0 100-.01",
    presets: "M12 2l3.09 6.26L22 9.27l-5 4.87 1.18 6.88L12 17.77l-6.18 3.25L7 14.14 2 9.27l6.91-1.01L12 2z",
  };
  const facetIcon = (k, size = 14) => html`
    <svg width=${size} height=${size} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75"
         stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d=${FACET_ICONS[k] || FACET_ICONS.all} /></svg>`;

  window.V2_FILTER_TITLES = {
    tags: tr("標籤"),
    people: tr("人物與人數"),
    date: tr("拍攝時間"),
    location: tr("相簿與資料夾"),
    nud: tr("裸露程度"),
    similar: tr("圖片相似"),
    presets: tr("常用條件"),
  };
  // Keep legacy key compatibility
  window.V2_RAIL_TITLES = window.V2_FILTER_TITLES;

  window.V2FilterBar = function V2FilterBar({
    facets = [], open, onOpen, totalFilters = 0, onOpenModal, modalOpen = false, leading = null, children,
  }) {
    return html`
      <div class="v2-fbar" role="toolbar" aria-label=${tr("篩選與檢視")}>
        <div class="v2-fbar-facets">
          <button type="button"
                  class=${"v2-fpill v2-fpill-all" + (modalOpen ? " open" : "") + (totalFilters > 0 ? " has" : "")}
                  aria-expanded=${modalOpen}
                  aria-haspopup="dialog"
                  title=${tr("開啟所有篩選條件")}
                  onClick=${onOpenModal}>
            ${facetIcon("all", 14)}
            <span>${tr("篩選")}</span>
            ${totalFilters > 0 ? html`<span class="v2-fpill-badge">${totalFilters}</span>` : null}
          </button>
          <span class="v2-fbar-sep" aria-hidden="true"></span>
          ${leading}
          ${facets.map(f => html`
            <button key=${f.k} type="button"
                    class=${"v2-fpill" + (open === f.k ? " open" : "") + (f.active ? " has" : "")}
                    data-filter-panel=${f.k}
                    title=${f.title || f.label}
                    aria-pressed=${open === f.k}
                    aria-expanded=${open === f.k}
                    onClick=${(e) => onOpen(open === f.k ? null : f.k, e.currentTarget)}>
              ${facetIcon(f.k, 13)}
              <span class="v2-fpill-label">${f.summary || f.label}</span>
              ${f.count > 0 && !f.summary ? html`<span class="v2-fpill-badge">${f.count}</span>` : null}
              <svg class="v2-fpill-caret" width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                   stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 9l6 6 6-6" /></svg>
            </button>`)}
        </div>
        <div class="v2-fbar-views">
          ${children}
        </div>
      </div>`;
  };

  window.V2FilterModal = function V2FilterModal({
    open, onClose, title, subtitle, total, activeCount = 0, onReset, footerLeft, children,
  }) {
    const boxRef = useRef(null);
    useDialogFocus({
      open,
      containerRef: boxRef,
      onClose,
      initialFocusRef: boxRef,
      raf: true,
    });
    if (!open) return null;
    return html`
      <div class="v2-fmodal-backdrop" role="dialog" aria-modal="true" aria-labelledby="v2-fmodal-title"
           onClick=${(e) => { if (e.target === e.currentTarget) onClose(); }}>
        <div ref=${boxRef} class="v2-fmodal" tabindex="-1">
          <header class="v2-fmodal-head">
            <div class="v2-fmodal-title-wrap">
              ${facetIcon("all", 16)}
              <h2 id="v2-fmodal-title">${title || tr("搜尋與篩選條件")}</h2>
              ${activeCount > 0 ? html`<span class="v2-fmodal-count">${tr("已套用 {n} 項", { n: activeCount })}</span>` : null}
              ${subtitle ? html`<span class="v2-fmodal-sub">${subtitle}</span>` : null}
            </div>
            <button type="button" class="v2-icon-x" aria-label=${tr("關閉（Esc）")} title=${tr("關閉（Esc）")} onClick=${onClose}>×</button>
          </header>
          <div class="v2-fmodal-body">
            ${children}
          </div>
          <footer class="v2-fmodal-foot">
            <div class="v2-fmodal-foot-left">${footerLeft}</div>
            <div class="v2-fmodal-foot-right">
              <button type="button" class="btn-ghost" disabled=${activeCount === 0} onClick=${onReset}>${tr("重設全部")}</button>
              <button type="button" class="btn-primary v2-fmodal-done" onClick=${onClose}>
                ${tr("查看 {n} 個結果", { n: (total || 0).toLocaleString() })}
              </button>
            </div>
          </footer>
        </div>
      </div>`;
  };

  window.V2Chip = function V2Chip({ label, category, onClear, onClick, title, tone }) {
    return html`
      <span class=${"v2-chip" + (tone ? " " + tone : "") + (onClick ? " clickable" : "")} title=${title || label}>
        ${onClick ? html`
          <button type="button" class="v2-chip-body" onClick=${onClick}>
            ${category ? html`<span class="v2-chip-cat">${category}</span>` : null}
            <span class="v2-chip-label">${label}</span>
          </button>`
        : html`
          <span class="v2-chip-body">
            ${category ? html`<span class="v2-chip-cat">${category}</span>` : null}
            <span class="v2-chip-label">${label}</span>
          </span>`}
        <button type="button" class="v2-chip-x" aria-label=${tr("移除條件：{label}", { label })} onClick=${onClear}>×</button>
      </span>`;
  };
})();
