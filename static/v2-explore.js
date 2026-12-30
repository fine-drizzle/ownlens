/* Explore page for the v2 UI.
   Highlights:
   - Serendipity: 5x3 Bento grid (first card 2x2 hero), all/photo/video filter, reroll animation & bucket hint
   - People / Topics & tags / Recent activity: shared ScrollStrip with arrows, edge fade, and skeleton loading
   - Performance: tag covers fetched via single batched /api/explore/tag-covers + module cache; recent uses lightweight /api/explore/recent
   - Interaction: DetailModal supports left/right prev/next; multi-select supports add to album, favorite, Shift range select, find similar, and trash */
(() => {
  const { useState, useEffect, useMemo, useRef, useCallback } = React;
  const html = htm.bind(React.createElement);

  const TOP_TAGS = 16;
  const MAX_PEOPLE = 20;
  // Cache representative tag covers for the session so returning to Explore skips refetching.
  const tagCoverCache = {};

  const BUCKET_META = {
    core: { label: () => tr("核心"), cls: "core" },
    expand: { label: () => tr("拓展"), cls: "expand" },
    random: { label: () => tr("驚喜"), cls: "random" },
  };
  function pruneRecent(data, removed) {
    if (!data) return data;
    return {
      ...data,
      recent_added: (data.recent_added || []).filter(it => !removed.has(itemKey(it))),
      recent_viewed: (data.recent_viewed || []).filter(it => !removed.has(itemKey(it))),
    };
  }

  function useExploreData(path, prune) {
    const [data, setData] = useState(null);
    const [error, setError] = useState(null);
    const [attempt, setAttempt] = useState(0);
    useMediaRestored(() => setAttempt(n => n + 1));
    useEffect(() => {
      let active = true;
      let pending = true;
      const removed = new Set();
      const onRemoved = ({ detail }) => {
        if (pending) for (const key of detail) removed.add(key);
        setData(prev => prune(prev, detail));
      };
      if (prune) window.addEventListener("media-trashed", onRemoved);
      setError(null);
      api(path).then(value => { if (active) setData(removed.size ? prune(value, removed) : value); })
        .catch(e => { if (active) setError(e.message); })
        .finally(() => { pending = false; removed.clear(); });
      return () => {
        active = false;
        if (prune) window.removeEventListener("media-trashed", onRemoved);
      };
    }, [path, attempt, prune]);
    return { data, error, retry: () => setAttempt(n => n + 1) };
  }

  // Horizontal scroll container with left/right arrows and edge fades for mouse navigation on Windows.
  function ScrollStrip({ className = "", children, deps }) {
    const scrollerRef = useRef(null);
    const [edges, setEdges] = useState({ left: false, right: false });

    const measure = useCallback(() => {
      const el = scrollerRef.current;
      if (!el) return;
      const left = el.scrollLeft > 4;
      const right = el.scrollLeft + el.clientWidth < el.scrollWidth - 4;
      setEdges(prev => (prev.left === left && prev.right === right ? prev : { left, right }));
    }, []);

    useEffect(() => {
      measure();
      const el = scrollerRef.current;
      if (!el) return;
      if (typeof ResizeObserver === "undefined") {
        window.addEventListener("resize", measure);
        return () => window.removeEventListener("resize", measure);
      }
      const ro = new ResizeObserver(measure);
      ro.observe(el);
      return () => ro.disconnect();
    }, [measure, deps]);

    const scrollByDir = (dir) => {
      const el = scrollerRef.current;
      if (!el) return;
      const step = Math.max(240, Math.round(el.clientWidth * 0.78));
      el.scrollBy({ left: dir * step, behavior: "smooth" });
    };

    return html`
      <div class=${`v2e-strip-wrap${edges.left ? " can-left" : ""}${edges.right ? " can-right" : ""}`}>
        ${edges.left ? html`
          <button type="button" class="v2e-strip-arrow left" aria-label=${tr("向左捲動")}
                  onClick=${() => scrollByDir(-1)}>
            <${Icon} name="chevronLeft" size=${15} />
          </button>` : null}
        <div ref=${scrollerRef} class=${`v2e-strip ${className}`} onScroll=${measure}>
          ${children}
        </div>
        ${edges.right ? html`
          <button type="button" class="v2e-strip-arrow right" aria-label=${tr("向右捲動")}
                  onClick=${() => scrollByDir(1)}>
            <${Icon} name="chevronRight" size=${15} />
          </button>` : null}
      </div>`;
  }

  window.ExploreView = function ExploreView({ tags, toast, onGo, onOpenLibrary,
                                              lucky, luckyMedia = "all", onLuckyMediaChange,
                                              luckyLoading, luckyError, onRerollLucky,
                                              onTrashChanged, onAlbumsChanged,
                                              restorePlayer, onRestorePlayerHandled,
                                              onSimilarFrame, onSimilarSearch,
                                              onPoseDebug, onClothingDebug }) {
    // ---------- Serendipity ----------
    const luckyItems = (lucky && lucky.items) || [];
    const reroll = () => onRerollLucky(luckyItems.map(itemKey).join(","), luckyMedia);

    // ---------- People strip ----------
    const { data: persons, error: peopleError, retry: retryPeople } = useExploreData("/api/persons");
    const personHasName = p => typeof p.name === "string" && p.name.trim().length > 0;
    const personMediaCount = p => (Number(p.image_count) || 0) + (Number(p.video_count) || 0);
    const personList = useMemo(() => (persons || []).slice().sort((a, b) => {
      const namedOrder = Number(personHasName(b)) - Number(personHasName(a));
      return namedOrder || personMediaCount(b) - personMediaCount(a);
    }), [persons]);
    const unnamedCount = personList.filter(p => !personHasName(p)).length;
    const overflowPeople = Math.max(0, personList.length - MAX_PEOPLE);

    // ---------- Topics & tags strip: single batched cover query + session cache ----------
    const topTags = useMemo(() => (tags || [])
      .filter(t => t.n_matching || t.n_pos || t.n_pos_frames)
      .slice()
      .sort((a, b) => ((b.n_matching || 0) + (b.n_pos_frames || 0)) - ((a.n_matching || 0) + (a.n_pos_frames || 0)))
      .slice(0, TOP_TAGS), [tags]);
    const topTagsKey = topTags.map(t => t.id).join(",");
    const [tagThumbs, setTagThumbs] = useState(() => ({ ...tagCoverCache }));
    useEffect(() => {
      const missing = topTags.filter(t => !Object.prototype.hasOwnProperty.call(tagCoverCache, t.id));
      if (!missing.length) {
        setTagThumbs(prev => ({ ...prev, ...tagCoverCache }));
        return;
      }
      let cancelled = false;
      const controller = new AbortController();
      const idsParam = missing.map(t => t.id).join(",");
      api(`/api/explore/tag-covers?ids=${idsParam}`, { signal: controller.signal }).then(map => {
        if (cancelled || !map) return;
        for (const t of missing) {
          const val = Object.prototype.hasOwnProperty.call(map, String(t.id)) ? map[String(t.id)] : null;
          tagCoverCache[t.id] = val;
        }
        setTagThumbs({ ...tagCoverCache });
      }).catch(() => {
        if (cancelled) return;
        for (const t of missing) {
          if (!Object.prototype.hasOwnProperty.call(tagCoverCache, t.id)) tagCoverCache[t.id] = null;
        }
        setTagThumbs({ ...tagCoverCache });
      });
      return () => { cancelled = true; controller.abort(); };
    }, [topTagsKey]); // eslint-disable-line

    // ---------- Recent activity (lightweight endpoint: recently added + recently viewed) ----------
    const { data: recentData, error: recentError, retry: retryRecent } = useExploreData("/api/explore/recent?limit=18", pruneRecent);
    const [recentTab, setRecentTab] = useState("added");   // added | viewed
    const recentAdded = (recentData && recentData.recent_added) || [];
    const recentViewed = (recentData && recentData.recent_viewed) || [];
    const activeRecentItems = recentTab === "viewed" ? recentViewed : recentAdded;

    // ---------- Detail view / player (prev/next across mixed photos and videos in the same section) ----------
    const [selected, setSelected] = useState(null);         // imageId | null
    const [detailSource, setDetailSource] = useState(null); // "lucky" | "recent" | "map" | null
    const [playing, setPlaying] = useState(null);           // video item | null
    useRestorePlayer(restorePlayer, onRestorePlayerHandled, setPlaying);

    const onItemTrashed = () => { onTrashChanged?.(); };
    const openItem = (it, source) => {
      setDetailSource(source || null);
      if (it.type === "video") {
        setSelected(null);
        setPlaying({ ...it, startTs: it.rep_ts || 0 });
      } else {
        setPlaying(null);
        setSelected(it.id);
      }
    };

    const detailItems = useMemo(() => {
      if (detailSource === "lucky") return luckyItems;
      if (detailSource === "recent") return activeRecentItems;
      return [];
    }, [detailSource, luckyItems, activeRecentItems]);
    const canStepPhoto = selected != null && detailItems.length > 1
      && detailItems.some(it => it.type !== "video" && Number(it.id) === Number(selected));
    const canStepVideo = playing != null && detailItems.length > 1
      && detailItems.some(it => it.type === "video" && Number(it.video_id) === Number(playing.video_id ?? playing.id));
    const stepExploreMedia = useCallback((currentType, currentId, delta) => {
      const idx = detailItems.findIndex(it => currentType === "video"
        ? it.type === "video" && Number(it.video_id) === Number(currentId)
        : it.type !== "video" && Number(it.id) === Number(currentId));
      if (idx < 0) return;
      const next = detailItems[(idx + delta + detailItems.length) % detailItems.length];
      if (!next) return;
      if (next.type === "video") { setSelected(null); setPlaying({ ...next, startTs: next.rep_ts || 0 }); }
      else { setPlaying(null); setSelected(next.id); }
    }, [detailItems]);

    // ---------- Selection (shared by Serendipity and Recent: Shift range, add to album, favorite) ----------
    const [selection, setSelection] = useState(new Set());
    const lastSelectedKeyRef = useRef(null);
    const [selAlbumMenu, setSelAlbumMenu] = useState(false);
    const [selTargetAlbums, setSelTargetAlbums] = useState([]);

    const orderedTiles = useMemo(() => {
      const seen = new Set();
      const list = [];
      for (const it of [...luckyItems, ...activeRecentItems]) {
        const k = itemKey(it);
        if (!seen.has(k)) { seen.add(k); list.push(it); }
      }
      return list;
    }, [luckyItems, activeRecentItems]);

    const tilesByKey = useMemo(() => new Map(orderedTiles.map(it => [itemKey(it), it])), [orderedTiles]);

    useEffect(() => {
      setSelection(prev => {
        const visible = [...prev].filter(k => tilesByKey.has(k));
        return visible.length === prev.size ? prev : new Set(visible);
      });
    }, [tilesByKey]);

    useEffect(() => {
      if (!selAlbumMenu) return;
      const onPointerDown = (e) => {
        if (!e.target.closest(".v2-selmenu") && !e.target.closest(".v2-selbar")) setSelAlbumMenu(false);
      };
      const onKey = (e) => {
        if (e.key === "Escape") { e.preventDefault(); setSelAlbumMenu(false); }
      };
      document.addEventListener("pointerdown", onPointerDown, true);
      window.addEventListener("keydown", onKey, true);
      return () => {
        document.removeEventListener("pointerdown", onPointerDown, true);
        window.removeEventListener("keydown", onKey, true);
      };
    }, [selAlbumMenu]);

    const toggleSelect = (it, event) => {
      const k = itemKey(it);
      setSelection(prev => {
        const next = new Set(prev);
        if (event && event.shiftKey && lastSelectedKeyRef.current) {
          const keys = orderedTiles.map(itemKey);
          const from = keys.indexOf(lastSelectedKeyRef.current);
          const to = keys.indexOf(k);
          if (from >= 0 && to >= 0) {
            const [lo, hi] = from <= to ? [from, to] : [to, from];
            const add = !prev.has(k);
            for (let i = lo; i <= hi; i++) {
              if (add) next.add(keys[i]); else next.delete(keys[i]);
            }
            lastSelectedKeyRef.current = k;
            return next;
          }
        }
        next.has(k) ? next.delete(k) : next.add(k);
        lastSelectedKeyRef.current = k;
        return next;
      });
    };
    const [bindLongPress, consumeLongPress] = useLongPress((it) => toggleSelect(it));

    const clearSelection = () => {
      setSelection(new Set());
      setSelAlbumMenu(false);
      lastSelectedKeyRef.current = null;
    };
    const selectAllLoaded = () => {
      if (selection.size === tilesByKey.size) setSelection(new Set());
      else setSelection(new Set(tilesByKey.keys()));
    };
    const selectedTiles = [...selection].map(k => tilesByKey.get(k)).filter(Boolean);
    const selectedPayload = () => ({
      imageIds: selectedTiles.filter(it => it.type !== "video").map(it => it.id),
      videoIds: selectedTiles.filter(it => it.type === "video").map(it => it.video_id),
    });

    const tileClick = (it, source, event) => {
      if (consumeLongPress()) return;
      if (event && (event.ctrlKey || event.metaKey || event.shiftKey)) {
        toggleSelect(it, event);
        return;
      }
      if (selectedTiles.length) toggleSelect(it, event);
      else openItem(it, source);
    };

    const openSelAlbumMenu = async () => {
      if (selAlbumMenu) { setSelAlbumMenu(false); return; }
      setSelAlbumMenu(true);
      const { imageIds, videoIds } = selectedPayload();
      try {
        const res = await post("/api/collections/membership", { image_ids: imageIds, video_ids: videoIds });
        setSelTargetAlbums((res && Array.isArray(res.collections)) ? res.collections : []);
      } catch (e) {
        const all = await api("/api/collections").catch(() => []);
        setSelTargetAlbums((all || []).filter(a => !a.smart));
      }
    };

    const addSelectedToAlbum = async (targetId, targetName) => {
      const { imageIds, videoIds } = selectedPayload();
      if (!imageIds.length && !videoIds.length) return;
      setSelAlbumMenu(false);
      try {
        const r = await post(`/api/collections/${targetId}/add`, { image_ids: imageIds, video_ids: videoIds });
        const added = r.added_count ?? r.added ?? (imageIds.length + videoIds.length);
        toast(tr("已加入 {n} 個項目到「{name}」", { n: added, name: targetName }));
        onAlbumsChanged && onAlbumsChanged();
      } catch (e) { toast(e.message); }
    };

    const createAlbumFromSelection = async () => {
      setSelAlbumMenu(false);
      const name = await window.v2Prompt({ title: tr("新相簿"), message: tr("請輸入新相簿名稱："), confirmLabel: tr("建立並加入") });
      if (!name || !name.trim()) return;
      const { imageIds, videoIds } = selectedPayload();
      try {
        const created = await post("/api/collections", { name: name.trim() });
        await post(`/api/collections/${created.id}/add`, { image_ids: imageIds, video_ids: videoIds });
        toast(tr("已建立「{name}」並加入 {n} 個項目", { name: name.trim(), n: imageIds.length + videoIds.length }));
        onAlbumsChanged && onAlbumsChanged();
      } catch (e) { toast(e.message); }
    };

    const favoriteSelected = async () => {
      const { imageIds, videoIds } = selectedPayload();
      if (!imageIds.length && !videoIds.length) return;
      try {
        const all = await api("/api/collections").catch(() => []);
        let col = (all || []).find(c => c.name === "收藏" && !c.smart);
        if (!col) col = await post("/api/collections", { name: "收藏" });
        await addSelectedToAlbum(col.id, "收藏");
      } catch (e) { toast(e.message); }
    };

    const trashSelected = async () => {
      const { imageIds, videoIds } = selectedPayload();
      if (!imageIds.length && !videoIds.length) return;
      try {
        const r = await post("/api/trash", { image_ids: imageIds, video_ids: videoIds, include_undo: true });
        const gone = trashedMediaKeys(r);
        setSelection(prev => new Set([...prev].filter(k => !gone.has(k))));
        if (gone.size) onTrashChanged?.();
        toast(trashSummary(gone.size, r.failed), r.undo_items);
      } catch (e) { toast(e.message); }
    };

    const similarFromSelection = () => {
      if (selectedTiles.length !== 1 || selectedTiles[0].type === "video") {
        toast(tr("請選一張照片來找相似內容。"));
        return;
      }
      const it = selectedTiles[0];
      setSelection(new Set());
      onSimilarSearch && onSimilarSearch(it.id, "image");
    };

    const selActions = [
      { label: tr("加到相簿"), icon: "album", onClick: openSelAlbumMenu },
      { label: tr("標為最愛"), icon: "fav", onClick: favoriteSelected },
      { label: tr("找相似"), icon: "similar",
        disabled: selectedTiles.length !== 1 || selectedTiles[0].type === "video",
        onClick: similarFromSelection },
      { label: tr("移到回收桶"), icon: "trash", onClick: trashSelected },
    ];

    // ---------- Shared thumbnail tile for Serendipity and Recent ----------
    const mediaTile = (it, { source, isHero = false, showBucket = false } = {}) => {
      const key = itemKey(it);
      const checked = selection.has(key);
      const bucket = showBucket && it.bucket && BUCKET_META[it.bucket];
      return html`
      <div class=${`card v2e-tile${it.type === "video" ? " card-video" : ""}${checked ? " selected" : ""}${isHero ? " hero" : ""}`}
           key=${key}
           ...${bindLongPress(it)}
           onClick=${(e) => {
             const btn = e.currentTarget.querySelector(".card-open");
             if (btn) btn.focus({ preventScroll: true });
             tileClick(it, source, e);
           }}>
        <button type="button" class="card-open" aria-label=${`${it.type === "video" ? tr("播放") : tr("開啟")} ${it.name || ""}`}>
          ${it.type === "video"
            ? (it.rep_ts != null
              ? html`<${VideoPeek} video=${it} ts=${it.rep_ts} alt=${it.name || ""} />`
              : html`<div class="media-placeholder"><${Icon} name="play" size=${22} /></div>`)
            : html`<img src=${imageThumbUrl(it.id, it)} loading="lazy" alt=${it.name || ""} />`}
        </button>
        ${it.type === "video" ? html`
          <span class="video-duration-pill" title=${tr("影片長度")}>
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5v14l11-7z"/></svg>
            <span>${it.duration != null ? fmtTime(it.duration) : tr("影片")}</span>
          </span>` : null}
        ${bucket ? html`
          <span class=${`v2e-bucket ${bucket.cls}`} title=${it.reason || bucket.label()}>${bucket.label()}</span>` : null}
        <${SelectCheck} checked=${checked} label=${tr("選取 {name}", { name: it.name || "" })}
                        onToggle=${(e) => toggleSelect(it, e)} />
        ${it.name ? html`
          <div class="meta">
            <span class="name" title=${it.reason ? `${it.name} · ${it.reason}` : it.name}>${it.name}</span>
          </div>` : null}
      </div>`;
    };

    const luckyHasHero = luckyItems.length >= 6;
    const isSelecting = selection.size > 0;

    return html`
      <div class="v2e-root">
      <main class="main page-pad v2e-main">
        <div class=${`page-wrap wide v2e-wrap${isSelecting ? " is-selecting" : ""}`}>

          <!-- 1. 好手氣：5×3 Bento 主視覺格 + 媒體快篩 -->
          <section class="v2e-section panel v2e-lucky-panel" aria-label=${tr("好手氣")}>
            <div class="v2e-head">
              <div class="v2e-head-title">
                <h2>${tr("好手氣")}</h2>
                ${lucky && lucky.cold_start ? html`<span class="v2e-pill-note">${tr("隨機探索")}</span>` : null}
              </div>
              <div class="v2e-head-tools">
                ${onLuckyMediaChange ? html`
                  <div class="segmented" role="group" aria-label=${tr("好手氣媒體類型")}>
                    ${[["all", tr("全部")], ["photo", tr("照片")], ["video", tr("影片")]].map(([k, lbl]) => html`
                      <button key=${k} type="button" class=${luckyMedia === k ? "active" : ""}
                              aria-pressed=${luckyMedia === k} disabled=${luckyLoading}
                              onClick=${() => onLuckyMediaChange(k)}>${lbl}</button>`)}
                  </div>` : null}
                <button type="button" class=${`btn-secondary small v2e-reroll${luckyLoading ? " spinning" : ""}`}
                        disabled=${luckyLoading} onClick=${reroll}>
                  <${Icon} name="refresh" size=${13} />
                  <span>${luckyLoading ? tr("抽選中…") : tr("再抽一次")}</span>
                </button>
                <button type="button" class="btn-ghost small" onClick=${() => onGo("lucky")}>
                  ${tr("更多")}
                </button>
              </div>
            </div>
            ${luckyError ? html`
              <${LoadFailure} error=${luckyError} onRetry=${reroll} />` : null}
            ${!lucky && luckyError ? null
              : !lucky && luckyLoading ? html`
                <div class="v2e-lucky-grid has-hero" aria-busy="true" aria-label=${tr("正在抽選內容…")}>
                  ${Array.from({ length: 12 }, (_, i) => html`
                    <div key=${i} class=${`skeleton-card${i === 0 ? " hero" : ""}`}>
                      <div class="skeleton-media"></div>
                    </div>`)}
                </div>`
              : !luckyItems.length ? html`
                <div class="v2e-empty-box">
                  <span>${luckyMedia === "video" ? tr("沒有可抽選的影片") : luckyMedia === "photo" ? tr("沒有可抽選的照片") : tr("尚無照片或影片")}</span>
                  ${luckyMedia !== "all" && onLuckyMediaChange ? html`
                    <button type="button" class="btn-secondary small" onClick=${() => onLuckyMediaChange("all")}>${tr("顯示全部")}</button>` : null}
                </div>`
              : html`
                <div class=${`v2e-lucky-grid${luckyHasHero ? " has-hero" : ""}${luckyLoading ? " is-rerolling" : ""}`}>
                  ${luckyItems.map((it, idx) => mediaTile(it, { source: "lucky", isHero: luckyHasHero && idx === 0, showBucket: true }))}
                </div>`}
          </section>

          <!-- 2. 人物橫排 -->
          <section class="v2e-section" aria-label=${tr("人物")}>
            <div class="v2e-head">
              <div class="v2e-head-title">
                <h2>${tr("人物")}</h2>
                ${personList.length ? html`
                  <span class="mutetext">${unnamedCount ? tr("{n} 人 · {m} 人待命名", { n: personList.length, m: unnamedCount }) : tr("{n} 人", { n: personList.length })}</span>` : null}
              </div>
              <span class="grow"></span>
              <button type="button" class="btn-ghost small" onClick=${() => onGo("people")}>${tr("全部")}</button>
            </div>
            ${peopleError ? html`<${LoadFailure} error=${peopleError} onRetry=${retryPeople} />`
              : persons === null ? html`
                <div class="v2e-strip" aria-busy="true">
                  ${Array.from({ length: 8 }, (_, i) => html`
                    <div key=${i} class="v2e-person skel">
                      <span class="v2e-avatar skeleton-media"></span>
                      <span class="skeleton-line"></span>
                    </div>`)}
                </div>`
              : !personList.length ? html`
                <div class="v2e-empty">${tr("尚未偵測到人物。可在設定開啟人物辨識。")}</div>`
              : html`
                <${ScrollStrip} deps=${personList.length}>
                  ${personList.slice(0, MAX_PEOPLE).map(p => html`
                    <button type="button" class="v2e-person" key=${p.id}
                            onClick=${() => onOpenLibrary({ personIds: [p.id] })}>
                      <span class="v2e-avatar-frame">
                        <img class="v2e-avatar" src=${personThumbUrl(p)} loading="lazy" alt="" />
                      </span>
                      <span class=${`v2e-person-name ${personHasName(p) ? "" : "unnamed"}`}>${personHasName(p) ? p.name.trim() : tr("未命名 #{id}", { id: p.id })}</span>
                      <span class="v2e-person-count">${personMediaCount(p).toLocaleString()}</span>
                    </button>`)}
                  ${overflowPeople > 0 ? html`
                    <button type="button" class="v2e-person v2e-person-more" onClick=${() => onGo("people")}>
                      <span class="v2e-avatar-more">+${overflowPeople}</span>
                      <span class="v2e-person-name">${tr("查看全部")}</span>
                      <span class="v2e-person-count">${tr("{n} 人", { n: personList.length })}</span>
                    </button>` : null}
                <//>`}
          </section>

          <!-- 3. 主題與標籤橫排 -->
          <section class="v2e-section" aria-label=${tr("主題與標籤")}>
            <div class="v2e-head">
              <div class="v2e-head-title">
                <h2>${tr("主題與標籤")}</h2>
                ${topTags.length ? html`<span class="mutetext">${tr("{n} 個熱門標籤", { n: topTags.length })}</span>` : null}
              </div>
              <span class="grow"></span>
              <button type="button" class="btn-ghost small" onClick=${() => onGo("organize", "tags")}>${tr("全部")}</button>
            </div>
            ${!topTags.length ? html`<div class="v2e-empty">${tr("還沒有標籤資料。")}</div>` : html`
              <${ScrollStrip} deps=${`${topTagsKey}:${Object.keys(tagThumbs).length}`}>
                ${topTags.map(t => {
                  const hasKey = Object.prototype.hasOwnProperty.call(tagThumbs, t.id);
                  const item = hasKey ? tagThumbs[t.id] : undefined;
                  const countVal = t.n_matching || ((t.n_pos || 0) + (t.n_pos_frames || 0));
                  return html`
                    <button type="button" class=${`v2e-theme-card${item === null ? " no-thumb" : ""}${item === undefined ? " loading" : ""}`} key=${t.id}
                            title=${t.group_name ? `${t.group_name} · ${t.name}` : t.name}
                            onClick=${() => onOpenLibrary({ filters: { [t.id]: "and" } })}>
                      ${item === undefined ? html`<div class="skeleton-media v2e-theme-skel"></div>`
                        : item === null ? html`<span class="v2e-theme-fallback" aria-hidden="true"><${Icon} name="tags" size=${22} /></span>`
                        : item.type === "video"
                          ? html`<${VideoThumbnail} videoId=${item.video_id} ts=${item.rep_ts} alt=${t.name} />`
                          : html`<img src=${imageThumbUrl(item.id, item)} loading="lazy" alt=${t.name} />`}
                      <span class="v2e-theme-label">
                        ${t.group_name ? html`<span class="group">${t.group_name}</span>` : null}
                        <span class="name">${t.name}</span>
                        <span class="n">${tr("{n} 個", { n: countVal.toLocaleString() })}</span>
                      </span>
                    </button>`;
                })}
              <//>`}
          </section>

          <!-- 4. 最近動態（移到視覺地圖上方，高頻存取更直覺） -->
          <section class="v2e-section" aria-label=${tr("最近動態")}>
            <div class="v2e-head">
              <div class="v2e-head-title">
                <h2>${tr("最近動態")}</h2>
                <div class="segmented" role="group" aria-label=${tr("最近動態切換")}>
                  <button type="button" class=${recentTab === "added" ? "active" : ""}
                          aria-pressed=${recentTab === "added"}
                          onClick=${() => setRecentTab("added")}>${tr("最近加入")}</button>
                  <button type="button" class=${recentTab === "viewed" ? "active" : ""}
                          aria-pressed=${recentTab === "viewed"}
                          onClick=${() => setRecentTab("viewed")}>${tr("最近瀏覽")}</button>
                </div>
              </div>
              <span class="grow"></span>
              <button type="button" class="btn-ghost small" onClick=${() => onOpenLibrary({})}>${tr("全部")}</button>
            </div>
            ${recentError ? html`<${LoadFailure} error=${recentError} onRetry=${retryRecent} />`
              : recentData === null ? html`
                <div class="v2e-strip tight" aria-busy="true">
                  ${Array.from({ length: 8 }, (_, i) => html`
                    <div key=${i} class="v2e-recent-tile"><div class="skeleton-card"><div class="skeleton-media"></div></div></div>`)}
                </div>`
              : !activeRecentItems.length ? html`
                <div class="v2e-empty">${recentTab === "viewed" ? tr("還沒有瀏覽紀錄。點開照片看看就會出現在這裡。") : tr("還沒有加入任何照片或影片。")}</div>`
              : html`
                <${ScrollStrip} className="tight" deps=${`${recentTab}:${activeRecentItems.length}`}>
                  ${activeRecentItems.map(it => html`
                    <div class="v2e-recent-tile" key=${itemKey(it)}>
                      ${mediaTile(it, { source: "recent" })}
                    </div>`)}
                <//>`}
          </section>

          <!-- 5. 視覺鄰域地圖 -->
          <${window.AxisMap} toast=${toast} escBlocked=${selected != null || playing != null}
            onOpen=${(id) => { setPlaying(null); setDetailSource("map"); setSelected(id); }} />

        </div>
      </main>

      ${selected != null ? html`
        <${DetailModal} imageId=${selected} tags=${tags} toast=${toast} viewSource="explore"
          items=${detailItems}
          onStep=${canStepPhoto ? (delta) => stepExploreMedia("image", selected, delta) : null}
          onPlayVideo=${(it) => { setSelected(null); setPlaying({ ...it, startTs: it.rep_ts || 0 }); }}
          onClose=${() => setSelected(null)}
          onSimilar=${(id, space) => onSimilarSearch && onSimilarSearch(id, space)}
          onPoseDebug=${onPoseDebug} onClothingDebug=${onClothingDebug}
          onTrashed=${onItemTrashed} />` : null}
      ${playing != null ? html`
        <${VideoPlayerModal} video=${playing} tags=${tags} startTs=${playing.startTs || 0} viewSource="explore"
          items=${detailItems}
          onStep=${canStepVideo ? (delta) => stepExploreMedia("video", playing.video_id ?? playing.id, delta) : null}
          onOpenMedia=${(it) => {
            if (it.type === "video") { setSelected(null); setPlaying({ ...it, startTs: it.rep_ts || 0 }); }
            else { setPlaying(null); setSelected(it.id); }
          }}
          onTrashed=${onItemTrashed}
          onClose=${() => setPlaying(null)} toast=${toast} onSimilarFrame=${onSimilarFrame} />` : null}
      <${window.V2SelectionBar} count=${selectedTiles.length} onClear=${clearSelection} actions=${selActions}
        onSelectAll=${selectAllLoaded} escBlocked=${selected != null || playing != null || selAlbumMenu} />
      ${selectedTiles.length && selAlbumMenu ? html`
        <div class="v2-selmenu v2e-selmenu" role="menu" aria-label=${tr("加到相簿")}>
          <span class="v2-kicker">${tr("加到相簿")} · ${selectedTiles.length}</span>
          <div class="v2-selmenu-list">
            ${selTargetAlbums.length ? selTargetAlbums.map(c => html`
              <button key=${c.id} type="button" role="menuitem" disabled=${Boolean(c.all_selected)}
                      onClick=${() => addSelectedToAlbum(c.id, c.name)}>
                <span class="grow">${c.name}</span>
                <small>${c.all_selected ? tr("已全部加入") : c.matched_count ? tr("已加入 {m}/{t}", { m: c.matched_count, t: c.total_selected }) : ""}</small>
              </button>`) : html`<span class="v2-fnote dim" style=${{ padding: "6px 8px" }}>${tr("還沒有自訂相簿")}</span>`}
          </div>
          <button type="button" class="btn-secondary small" onClick=${createAlbumFromSelection}>＋ ${tr("建立新相簿")}</button>
        </div>` : null}
      </div>
    `;
  };
})();
