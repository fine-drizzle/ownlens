/* Shared shell components for the v2 UI.
   Wired exclusively via window.* globals (same pattern as composition.js):
     V2SearchBar      top-bar search input (scope dropdown + search by image + Ctrl+K)
     V2ThemeToggle    light/dark theme toggle
     V2JobPill        top-bar right-side running-job progress percentage
     V2SubTabs        shared secondary tab bar for Settings and Organize (sticky, 2px accent underline)
     v2ReadScopes / v2WriteScopes   persistence for match scopes (filename / semantic / OCR text)
   app.js helpers (Icon / api / etc.) are resolved at render time (loaded before app.js). */
(() => {
  const { useState, useEffect, useRef, useCallback, useId } = React;
  const html = htm.bind(React.createElement);

  // ---------- Match scopes ----------
  // Default to filename + semantic; OCR text stays unavailable until the OCR index is built.
  const SCOPES_KEY = "lis.searchScopes";
  const SCOPE_DEFAULT = { name: true, semantic: true, ocr: false };
  window.v2ReadScopes = () => {
    try {
      const saved = JSON.parse(localStorage.getItem(SCOPES_KEY) || "null");
      if (saved && typeof saved === "object") return { ...SCOPE_DEFAULT, ...saved };
    } catch (e) {}
    return { ...SCOPE_DEFAULT };
  };
  window.v2WriteScopes = (scopes) => {
    try { localStorage.setItem(SCOPES_KEY, JSON.stringify(scopes)); } catch (e) {}
  };
  const SCOPE_DEF = [
    { k: "name", label: tr("檔案名稱"), short: tr("檔名"), icon: "M7 4h7l5 5v11H7z M14 4v5h5" },
    { k: "semantic", label: tr("語意描述"), short: tr("語意"), icon: "M12 4a8 8 0 100 16 8 8 0 000-16z M8 12h8M12 8v8" },
    { k: "ocr", label: tr("圖中文字"), short: tr("圖中文字"), icon: "M4 6h16M4 12h10M4 18h7" },
  ];
  window.V2_SCOPE_DEF = SCOPE_DEF;
  // Effective scopes: treat OCR as disabled when its index is not ready, regardless of saved state.
  window.v2ActiveScopes = (scopes, ocrReady) => ({
    name: !!scopes.name, semantic: !!scopes.semantic, ocr: !!scopes.ocr && !!ocrReady,
  });

  // OCR index status: shared per session so opening the search bar doesn't re-fetch every time.
  let ocrCache = null;
  const ocrListeners = new Set();
  const loadOcr = () => api("/api/ocr/status").then(s => {
    ocrCache = s;
    ocrListeners.forEach(fn => fn(s));
    return s;
  }).catch(() => null);
  window.v2UseOcrStatus = function useOcrStatus() {
    const [st, setSt] = useState(ocrCache);
    useEffect(() => {
      ocrListeners.add(setSt);
      if (!ocrCache) loadOcr();
      return () => ocrListeners.delete(setSt);
    }, []);
    return st;
  };
  const ocrIsReady = (st) => !!(st && st.images && (st.images.done > 0 || (st.frames && st.frames.done > 0)));
  window.v2OcrIsReady = ocrIsReady;

  const svgPath = (d, size = 13, sw = 1.7) => html`
    <svg width=${size} height=${size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
         stroke-width=${sw} stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"
         style=${{ flex: "none" }}><path d=${d} /></svg>`;
  const IMG_PATH = "M3 5h18v14H3z M3 15l5-4 4 3 3-3 6 5";

  // ---------- Search bar ----------
  // Controlled component: text, scopes, and query image live in the caller (Library has full search state;
  // other pages hold lightweight state in App and navigate to Library on submit).
  // albumScope: {name, onClear} — restricts submit to that album; clearing reverts to the whole library.
  // onOpenFilters / filterCount / filtersOpen — filter trigger button embedded on the right of the search bar.
  window.V2SearchBar = function V2SearchBar({
    q, onQ, onSubmit, scopes, onScopes, image, onClearImage, onImageFile,
    inputRef, onGoJobs, albumScope, onOpenFilters, filterCount = 0, filtersOpen = false,
  }) {
    const [menu, setMenu] = useState(false);
    const [dragOver, setDragOver] = useState(false);
    const fileRef = useRef(null);
    const localInputRef = useRef(null);
    const searchRef = inputRef || localInputRef;
    const scopeRef = useRef(null);
    const menuRef = useRef(null);
    const menuEdge = useRef("first");
    const menuId = useId();
    const ocr = window.v2UseOcrStatus();
    const ocrReady = ocrIsReady(ocr);
    const active = window.v2ActiveScopes(scopes, ocrReady);
    const activeCount = Object.values(active).filter(Boolean).length;
    const label = SCOPE_DEF.filter(s => active[s.k]).map(s => s.short).join(tr("＋")) || tr("未選範圍");
    const scopeSummary = tr("比對範圍：{label}", { label });

    useEffect(() => {
      if (!menu) return;
      const rows = () => Array.from(menuRef.current.querySelectorAll('[role^="menuitem"]'));
      const initial = rows();
      initial[menuEdge.current === "last" ? initial.length - 1 : 0]?.focus();
      const onKey = (e) => {
        if (e.key === "Escape") {
          e.preventDefault(); e.stopPropagation(); setMenu(false); scopeRef.current?.focus();
        } else if (menuRef.current.contains(e.target)) {
          if (e.key === "Tab") {
            e.preventDefault(); setMenu(false);
            (e.shiftKey ? searchRef : scopeRef).current?.focus();
          } else if (["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) {
            e.preventDefault(); e.stopPropagation();
            const items = rows(), index = items.indexOf(document.activeElement);
            const next = e.key === "Home" ? 0 : e.key === "End" ? items.length - 1
              : (index + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
            items[next]?.focus();
          }
        }
      };
      // Dismiss without swallowing the user's next click or moving focus away
      // from the control they chose. Tab can leave the menu in either direction.
      const onOutside = (e) => {
        if (!menuRef.current?.contains(e.target) && !scopeRef.current?.contains(e.target)) setMenu(false);
      };
      window.addEventListener("keydown", onKey, true);
      document.addEventListener("pointerdown", onOutside, true);
      document.addEventListener("focusin", onOutside);
      return () => {
        window.removeEventListener("keydown", onKey, true);
        document.removeEventListener("pointerdown", onOutside, true);
        document.removeEventListener("focusin", onOutside);
      };
    }, [menu]);

    const toggleScope = (k) => {
      if (k === "ocr" && !ocrReady) return;
      const next = { ...scopes, [k]: !scopes[k] };
      // Keep at least one scope enabled — turning all off would match nothing.
      const nextActive = window.v2ActiveScopes(next, ocrReady);
      if (!nextActive.name && !nextActive.semantic && !nextActive.ocr) return;
      onScopes(next);
    };
    const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files");
    const ocrCount = ocr && ocr.images ? ocr.images.eligible + ((ocr.frames && ocr.frames.eligible) || 0) : null;
    const SLIDERS_PATH = "M4 6h16M7 12h10M10 18h4";

    return html`
      <div class="v2-search-wrap">
        <form role="search" aria-label=${tr("搜尋媒體")} class=${"v2-search" + (dragOver ? " drag" : image ? " has-image" : "")}
              onSubmit=${(e) => {
                e.preventDefault();
                if (window.matchMedia("(max-width: 980px)").matches) searchRef.current?.blur();
                onSubmit();
              }}
              onDragOver=${(e) => { if (hasFiles(e)) { e.preventDefault(); setDragOver(true); } }}
              onDragLeave=${() => setDragOver(false)}
              onDrop=${(e) => {
                if (!hasFiles(e)) return;
                e.preventDefault(); e.stopPropagation(); setDragOver(false);
                onImageFile && onImageFile(e.dataTransfer.files[0]);
              }}>
          <button type="submit" class="v2-search-submit" aria-label=${tr("搜尋")} title=${tr("搜尋")}>
            ${svgPath("M21 21l-4.35-4.35M18 11a7 7 0 1 1-14 0 7 7 0 0 1 14 0", 15, 1.9)}
          </button>
          ${albumScope ? html`
            <span class="v2-query-chip" title=${tr("只搜尋相簿「{name}」", { name: albumScope.name })}>
              <span class="v2-query-chip-name">${tr("相簿：{name}", { name: albumScope.name })}</span>
              <button type="button" aria-label=${tr("改成搜尋整個圖庫")} title=${tr("改成搜尋整個圖庫")}
                      onClick=${albumScope.onClear}>×</button>
            </span>` : null}
          ${image ? html`
            <span class="v2-query-chip" title=${image.name}>
              ${svgPath(IMG_PATH, 11, 1.8)}
              ${image.url ? html`<img src=${image.url} alt="" />` : null}
              <span class="v2-query-chip-name">${image.name}</span>
              <button type="button" aria-label=${tr("移除查詢圖")} onClick=${onClearImage}>×</button>
            </span>` : null}
          <input id="q" ref=${searchRef} type="search" value=${q} autocomplete="off" enterkeyhint="search"
                 aria-label=${tr("搜尋媒體")}
                 placeholder=${image ? tr("再加上文字一起比對（可留空）")
                   : albumScope ? tr("在這本相簿裡搜尋…")
                   : window.matchMedia("(max-width: 980px)").matches ? tr("搜尋照片、影片或描述…") : tr("搜尋照片、描述、檔名… 或拖入圖片")}
                 onInput=${(e) => onQ(e.target.value)} />
          ${q ? html`
            <button type="button" class="v2-search-clear" aria-label=${tr("清除搜尋文字")} title=${tr("清除搜尋文字")}
                    onClick=${() => { onQ(""); searchRef.current?.focus(); }}>
              ${svgPath("M18 6L6 18M6 6l12 12", 12, 2)}
            </button>` : null}
          <div class="v2-search-tools">
            <button ref=${scopeRef} type="button" class=${"v2-scope-btn" + (menu ? " open" : "")}
                    aria-expanded=${menu} aria-haspopup="menu" aria-controls=${menu ? menuId : null} aria-label=${tr("選擇比對範圍")}
                    title=${scopeSummary} onClick=${() => { menuEdge.current = "first"; setMenu(v => !v); }}
                    onKeyDown=${(e) => {
                      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
                        e.preventDefault(); menuEdge.current = e.key === "ArrowUp" ? "last" : "first"; setMenu(true);
                      }
                    }}>
              <span>${label}</span>${svgPath("M6 9l6 6 6-6", 10, 2.2)}
            </button>
            <span class="v2-search-sep"></span>
            <button type="button" class=${"v2-cam" + (image ? " on" : "")} aria-label=${tr("以圖搜圖")}
                    title=${tr("以圖搜圖：點選檔案，或把圖拖進搜尋框")}
                    onClick=${() => fileRef.current && fileRef.current.click()}>
              ${svgPath(IMG_PATH, 14, 1.7)}
            </button>
            ${onOpenFilters ? html`
              <button type="button" class=${"v2-filter-trigger" + (filtersOpen ? " open" : "") + (filterCount > 0 ? " has" : "")}
                      aria-label=${tr("開啟進階篩選條件")} aria-expanded=${filtersOpen}
                      title=${filterCount > 0 ? tr("篩選條件（已套用 {n} 項）", { n: filterCount }) : tr("篩選條件")}
                      onClick=${onOpenFilters}>
                ${svgPath(SLIDERS_PATH, 14, 1.9)}
                ${filterCount > 0 ? html`<span class="v2-filter-badge">${filterCount}</span>` : null}
              </button>` : null}
            ${!q && !image ? html`
              <span class="v2-kbd">${/Mac|iPhone|iPad|iPod/i.test(navigator.platform || navigator.userAgent || "") ? "⌘ K" : "Ctrl K"}</span>` : null}
          </div>
          <input ref=${fileRef} type="file" accept="image/*" hidden
                 onChange=${(e) => { const f = e.target.files && e.target.files[0]; e.target.value = ""; if (f && onImageFile) onImageFile(f); }} />
        </form>
        ${menu ? html`
          <${React.Fragment}>
            <div ref=${menuRef} id=${menuId} class="v2-scope-menu" role="menu" aria-label=${tr("比對範圍")}>
              <span class="v2-kicker">${tr("這段字要比對")}</span>
              ${SCOPE_DEF.map(s => {
                const ready = s.k !== "ocr" || ocrReady;
                const on = !!active[s.k];
                const unavailable = !ready || (on && activeCount === 1);
                const badge = s.k === "name" ? tr("已建立索引")
                  : s.k === "semantic" ? tr("CLIP 向量")
                  : ready ? tr("{n} 個有字", { n: ((ocr.images.with_text || 0) + ((ocr.frames && ocr.frames.with_text) || 0)).toLocaleString() }) : tr("尚未建立");
                return html`
                  <button key=${s.k} type="button" role="menuitemcheckbox" aria-checked=${on}
                          tabIndex=${-1} aria-disabled=${unavailable}
                          class=${"v2-scope-row" + (on ? " on" : "") + (ready ? "" : " off")}
                          title=${!ready ? tr("需要先建立 OCR 索引") : unavailable ? tr("至少保留一個比對範圍") : s.label}
                          onClick=${() => toggleScope(s.k)}>
                    <span class="v2-scope-mark">${on ? "✓" : ""}</span>
                    ${svgPath(s.icon, 13)}
                    <span class="grow">${s.label}</span>
                    <span class=${"v2-scope-badge" + (ready ? "" : " warn")}>${badge}</span>
                  </button>`;
              })}
              ${!ocrReady ? html`
                <div class="v2-scope-ocr">
                  <span>${ocrCount ? tr("建立 OCR 索引後可以搜到截圖與看板上的字，共 {n} 張照片與影片幀。", { n: ocrCount.toLocaleString() }) : tr("建立 OCR 索引後可以搜到截圖與看板上的字。")}</span>
                  <button type="button" role="menuitem" tabIndex=${-1} class="btn-secondary small"
                          onClick=${() => { setMenu(false); onGoJobs && onGoJobs(); }}>${tr("建立索引")}</button>
                </div>` : null}
            </div>
          <//>` : null}
      </div>`;
  };

  // ---------- Light/dark theme ----------
  const THEME_KEY = "lis.theme";
  window.v2ReadTheme = () => {
    try { return localStorage.getItem(THEME_KEY) === "light" ? "light" : "dark"; } catch (e) { return "dark"; }
  };
  window.v2ApplyTheme = (theme) => {
    document.documentElement.setAttribute("data-theme", theme);
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", theme === "light" ? "#f4f4f8" : "#161826");
  };
  window.v2ApplyTheme(window.v2ReadTheme());
  window.V2ThemeToggle = function V2ThemeToggle() {
    const [theme, setTheme] = useState(window.v2ReadTheme);
    useEffect(() => { const on = (e) => setTheme(e.detail || window.v2ReadTheme()); window.addEventListener("lis:theme", on); return () => window.removeEventListener("lis:theme", on); }, []);
    const flip = () => {
      const next = theme === "dark" ? "light" : "dark";
      setTheme(next);
      window.v2ApplyTheme(next);
      try { localStorage.setItem(THEME_KEY, next); } catch (e) {}
      window.dispatchEvent(new CustomEvent("lis:theme", { detail: next }));
    };
    return html`
      <button type="button" class="v2-theme-btn" onClick=${flip}
              aria-pressed=${theme === "light"}
              aria-label=${tr("切換深色/淺色主題")} title=${tr("切換深色/淺色主題")}>
        ${svgPath(theme === "dark" ? "M20 14A8 8 0 0110 4a8 8 0 1010 10z"
          : "M12 8a4 4 0 100 8 4 4 0 000-8zM12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.5 1.5M17.5 17.5L19 19M5 19l1.5-1.5M17.5 6.5L19 5", 16)}
      </button>`;
  };

  // ---------- Job progress pill ----------
  // Shown only while jobs are active; percentage is the mean across active jobs (missing progress = 0).
  const jobPct = (j) => {
    const p = j.progress || {};
    if (p.pct != null) return Math.max(0, Math.min(100, p.pct));
    if (p.download && p.download.pct != null) return Math.max(0, Math.min(100, p.download.pct));
    if (p.total) return Math.round(100 * (p.done || 0) / p.total);
    if (p.segments_total) return Math.round(100 * (p.segments_done || 0) / p.segments_total);
    return 0;
  };
  window.V2JobPill = function V2JobPill({ onClick }) {
    const [active, setActive] = useState([]);
    useEffect(() => {
      let timer = null, alive = true;
      const tick = async () => {
        try {
          const rows = await api("/api/jobs?limit=30");
          if (!alive) return;
          setActive(rows.filter(isActiveJob));
        } catch (e) {}
        if (alive) timer = setTimeout(tick, document.hidden ? 15000 : 4000);
      };
      tick();
      return () => { alive = false; clearTimeout(timer); };
    }, []);
    if (!active.length) return null;
    const pct = Math.round(active.reduce((s, j) => s + jobPct(j), 0) / active.length);
    const title = tr("{n} 個任務進行中 · 點一下看 設定 › 任務", { n: active.length });
    return html`
      <button type="button" class="v2-job-pill" title=${title} aria-label=${title} onClick=${onClick}>
        <span class="v2-job-dot"></span>${pct}%
      </button>`;
  };

  // ---------- Selection action bar ----------
  // Site-wide bar replacing the top bar when items are selected (mounts into #v2-selbar-slot).
  // Pages own their selection state and pass actions here; Esc clears selection unless escBlocked
  // is set (e.g. while a detail modal or player is open).
  const SEL_ICONS = {
    album: "M4 8h7l1.5 2H20v9H4zM7 8V6h5v2",
    tag: "M4 7h16M7 12h10M10 17h4",
    fav: "M12 5l2.2 4.6 5 .7-3.6 3.5.9 5-4.5-2.4-4.5 2.4.9-5L4.8 10.3l5-.7z",
    similar: "M11 5a6 6 0 100 12 6 6 0 000-12z M15.5 15.5L20 20",
    download: "M12 4v10m-4-3 4 4 4-4M5 20h14",
    trash: "M5 7h14M9 7V5h6v2M7 7l1 13h8l1-13",
    remove: "M6 12h12",
  };
  window.V2SelectionBar = function V2SelectionBar({ count, onClear, actions = [], children, onSelectAll, escBlocked }) {
    const [slot, setSlot] = useState(null);
    useEffect(() => { setSlot(document.getElementById("v2-selbar-slot")); }, []);
    useEffect(() => {
      if (!count) return;
      const onKey = (e) => {
        if (e.key !== "Escape" || e.defaultPrevented || escBlocked) return;
        const t = e.target;
        if (t && /input|textarea|select/i.test(t.tagName)) return;
        onClear();
      };
      window.addEventListener("keydown", onKey);
      window.addEventListener("lis:clear-selection", onClear);
      return () => { window.removeEventListener("keydown", onKey); window.removeEventListener("lis:clear-selection", onClear); };
    }, [count, escBlocked, onClear]);
    if (!count || !slot) return null;
    return ReactDOM.createPortal(html`
      <div class="v2-selbar" role="toolbar" aria-label=${tr("選取動作")}>
        <button type="button" class="btn-ghost" onClick=${onClear} aria-label=${tr("取消選取（Esc）")} title=${tr("取消選取（Esc）")}>
          ${svgPath("M6 6l12 12M18 6L6 18", 14, 1.8)}${tr("已選 {n}", { n: count })}
        </button>
        <span class="v2-selbar-sep"></span>
        ${actions.filter(Boolean).map(a => html`
          <button key=${a.label} type="button" class="btn-ghost" disabled=${a.disabled}
                  title=${a.title || a.label} onClick=${a.onClick}>
            ${svgPath(SEL_ICONS[a.icon] || a.icon || SEL_ICONS.tag, 14, 1.7)}${a.label}
          </button>`)}
        ${children}
        <span class="grow"></span>
        ${onSelectAll ? html`<button type="button" class="btn-secondary" onClick=${onSelectAll}>${tr("全選本頁")}</button>` : null}
      </div>`, slot);
  };

  // ---------- Secondary tab bar ----------
  window.V2SubTabs = function V2SubTabs({ tabs, value, onChange, note, label, panelId }) {
    const keyboardTarget = useRef(null);
    useEffect(() => {
      // A newly mounted form may autofocus during commit. A keyboard tab
      // change keeps focus on the tab until the user enters its panel.
      keyboardTarget.current?.focus();
      keyboardTarget.current = null;
    }, [value]);
    const onKey = (e) => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
      const buttons = Array.from(e.currentTarget.querySelectorAll('[role="tab"]'));
      const index = buttons.indexOf(e.target);
      if (index < 0) return;
      e.preventDefault();
      const next = e.key === "Home" ? 0 : e.key === "End" ? buttons.length - 1
        : (index + (e.key === "ArrowRight" ? 1 : -1) + buttons.length) % buttons.length;
      keyboardTarget.current = tabs[next].k === value ? null : buttons[next];
      buttons[next].focus();
      onChange(tabs[next].k);
    };
    return html`
      <div class="v2-subtabs">
        <div class="v2-subtab-list" role="tablist" aria-label=${label || tr("分頁")} onKeyDown=${onKey}>
        ${tabs.map(t => html`
          <button key=${t.k} type="button" role="tab" aria-selected=${value === t.k}
                  id=${panelId ? `${panelId}-tab-${t.k}` : null} aria-controls=${panelId || null}
                  tabIndex=${value === t.k ? 0 : -1}
                  class=${"v2-subtab" + (value === t.k ? " on" : "")}
                  onClick=${() => { keyboardTarget.current = null; onChange(t.k); }}>
            ${t.label}${t.badge ? html`<span class="v2-subtab-badge">${t.badge}</span>` : null}
          </button>`)}
        </div>
        <span class="grow"></span>
        ${note ? html`<span class="v2-subtabs-note">${note}</span>` : null}
      </div>`;
  };
  // ---------- Custom confirm / prompt dialogs (replacing native confirm / prompt) ----------
  const dlgQueue = [];
  let dlgNotify = null;
  const openDialog = (spec) => new Promise((resolve) => {
    dlgQueue.push({ ...spec, resolve });
    if (dlgNotify) dlgNotify();
  });
  window.v2Confirm = (arg) => {
    const opts = typeof arg === "string" ? { message: arg } : (arg || {});
    return openDialog({
      kind: "confirm",
      title: opts.title || tr("請確認"),
      message: opts.message || "",
      confirmLabel: opts.confirmLabel || tr("確定"),
      cancelLabel: opts.cancelLabel || tr("取消"),
      danger: !!opts.danger,
    });
  };
  window.v2Prompt = (arg, defaultValue = "") => {
    const opts = typeof arg === "string" ? { message: arg, defaultValue } : (arg || {});
    return openDialog({
      kind: "prompt",
      title: opts.title || tr("請輸入"),
      message: opts.message || "",
      defaultValue: opts.defaultValue != null ? String(opts.defaultValue) : "",
      placeholder: opts.placeholder || "",
      confirmLabel: opts.confirmLabel || tr("確定"),
      cancelLabel: opts.cancelLabel || tr("取消"),
    });
  };
  window.V2DialogHost = function V2DialogHost() {
    const [cur, setCur] = useState(null);
    const [val, setVal] = useState("");
    const dialogRef = useRef(null);
    const boxRef = useRef(null);
    const inputRef = useRef(null);
    const cancelRef = useRef(null);
    const confirmRef = useRef(null);
    const prevFocus = useRef(null);

    useEffect(() => {
      const pump = () => {
        setCur(prev => {
          if (prev || !dlgQueue.length) return prev;
          const next = dlgQueue.shift();
          prevFocus.current = document.activeElement;
          setVal(next.kind === "prompt" ? (next.defaultValue || "") : "");
          return next;
        });
      };
      dlgNotify = pump;
      pump();
      return () => { if (dlgNotify === pump) dlgNotify = null; };
    }, []);

    const close = useCallback((result) => {
      const dlg = dialogRef.current;
      if (dlg && dlg.open) { try { dlg.close(); } catch (e) {} }
      setCur(prev => {
        if (!prev) return null;
        prev.resolve(result);
        const back = prevFocus.current;
        prevFocus.current = null;
        requestAnimationFrame(() => {
          if (dlgQueue.length && dlgNotify) dlgNotify();
          else if (back && back.isConnected && typeof back.focus === "function") back.focus();
        });
        return null;
      });
    }, []);

    useEffect(() => {
      if (!cur) return;
      const dlg = dialogRef.current;
      if (dlg && !dlg.open && typeof dlg.showModal === "function") {
        try { dlg.showModal(); } catch (e) {}
      }
      requestAnimationFrame(() => {
        if (cur.kind === "prompt" && inputRef.current) {
          inputRef.current.focus();
          inputRef.current.select();
        } else if (cur.danger && cancelRef.current) {
          cancelRef.current.focus();
        } else if (confirmRef.current) {
          confirmRef.current.focus();
        }
      });
      const onKey = (e) => {
        if (e.key === "Escape") {
          e.preventDefault(); e.stopPropagation();
          close(cur.kind === "prompt" ? null : false);
          return;
        }
        if (e.key === "Tab" && boxRef.current) {
          const nodes = Array.from(boxRef.current.querySelectorAll(
            'input:not(:disabled), textarea:not(:disabled), button:not(:disabled), [tabindex]:not([tabindex="-1"])',
          ));
          if (!nodes.length) return;
          const first = nodes[0], last = nodes[nodes.length - 1];
          if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
          else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
        }
      };
      window.addEventListener("keydown", onKey, true);
      return () => window.removeEventListener("keydown", onKey, true);
    }, [cur, close]);

    if (!cur) return null;
    const cancelVal = cur.kind === "prompt" ? null : false;
    return html`
      <dialog ref=${dialogRef} class="v2-dlg-backdrop" aria-modal="true" aria-labelledby="v2-dlg-title"
              onCancel=${(e) => { e.preventDefault(); close(cancelVal); }}
              onClick=${(e) => { if (e.target === e.currentTarget) close(cancelVal); }}>
        <form ref=${boxRef} class="v2-dlg" onSubmit=${(e) => {
          e.preventDefault();
          close(cur.kind === "prompt" ? val : true);
        }}>
          <div class="v2-dlg-head">
            <h2 id="v2-dlg-title">${cur.title}</h2>
          </div>
          <div class="v2-dlg-body">
            ${cur.message ? html`<p class="v2-dlg-msg">${cur.message}</p>` : null}
            ${cur.kind === "prompt" ? html`
              <input ref=${inputRef} type="text" class="v2-dlg-input" value=${val}
                     placeholder=${cur.placeholder} onInput=${(e) => setVal(e.target.value)} />` : null}
          </div>
          <div class="v2-dlg-foot">
            <button ref=${cancelRef} type="button" class="btn-ghost" onClick=${() => close(cancelVal)}>${cur.cancelLabel}</button>
            <button ref=${confirmRef} type="submit" class=${cur.danger ? "btn-danger" : "btn-primary"}>${cur.confirmLabel}</button>
          </div>
        </form>
      </dialog>`;
  };
})();
