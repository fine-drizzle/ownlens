/* Visual neighborhood map: dual axes + clothing depth layers (backend: app/axis_map.py).
   window.AxisMap({ initialCenter, modal, onClose, onOpen, toast, escBlocked })
   - initialCenter: image id; if omitted, queries /api/axis-map/start (most recently viewed mappable item).
   - modal: opens fullscreen; closing invokes onClose (used by the Library "Map" button).
   - onOpen(id): opens detail view.
   Fetches all layers of a map in one request; layer switching happens client-side. When changing
   center, waits until the new map and current-layer thumbnails are ready before swapping planes
   so pan/depth animations always display real photos instead of blanks. */
(() => {
  const { useState, useEffect, useLayoutEffect, useRef, useId } = React;
  const html = htm.bind(React.createElement);

  const DEFAULT_COUNT = 100;
  const COUNT_OPTIONS = [48, 100, 180];
  const DEFAULT_DEDUPE = 0.98;
  const DIVERSE_DEDUPE = 0.90;
  const EASE = "cubic-bezier(.22,.61,.36,1)";
  const RM = () => !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const thumb = (id) => imageThumbUrl(id);
  // Map tab labels and axis endpoints; translated at render time (keep literal tr("…") calls so i18n_sync extracts them).
  const MAP_KEYS = ["light", "facing", "coverage"];
  const mapText = (key) => {
    if (key === "facing") {
      return { tab: tr("朝向與景別"), x: [tr("背面"), tr("正面")], y: [tr("遠景"), tr("特寫")], layer: null };
    }
    if (key === "coverage") {
      return { tab: tr("景別與穿著"), x: [tr("遠景"), tr("特寫")], y: [tr("穿得少"), tr("穿得多")], layer: null };
    }
    return {
      tab: tr("光線與色彩"), x: [tr("冷"), tr("暖")], y: [tr("暗"), tr("亮")],
      layer: [tr("穿得少"), tr("穿得多")],
    };
  };

  // ---------- Map & thumbnail cache (shared across instances in Library and Explore) ----------
  const maps = new Map();
  if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
    window.addEventListener("media-trashed", () => { maps.clear(); });
  }
  const fetchMap = (id, map, count = DEFAULT_COUNT, dedupe = DEFAULT_DEDUPE) => {
    const lang = (typeof window !== "undefined" && window.getLang && window.getLang())
      || (typeof document !== "undefined" && document.documentElement && document.documentElement.lang) || "";
    const key = `${lang}|${id}|${map}|${count}|${dedupe}`;
    if (!maps.has(key)) {
      const q = dedupe !== DEFAULT_DEDUPE ? `&dedupe=${dedupe}` : "";
      maps.set(key, api(`/api/axis-map/${id}?map=${map}&count=${count}${q}`)
        .catch(e => { maps.delete(key); throw e; }));
      while (maps.size > 60) maps.delete(maps.keys().next().value);
    }
    return maps.get(key);
  };
  const loaded = new Set();
  const loadOne = (id) => new Promise(res => {
    if (loaded.has(id)) { res(); return; }
    const im = new Image();
    im.decoding = "async";
    im.onload = im.onerror = () => { loaded.add(id); res(); };
    im.src = thumb(id);
  });
  // Current layer needed immediately: fire all at once, wait up to ms (slow ones finish loading in place).
  const preload = (ids, ms) => Promise.race([Promise.all(ids.map(loadOne)), new Promise(r => setTimeout(r, ms))]);
  // Other layers: queue with concurrency 4 to avoid starving the browser's 6-connection per-host limit;
  // reprioritize on map or layer change so current and adjacent layers load first.
  let queue = [], running = 0;
  const pump = () => {
    while (running < 4 && queue.length) {
      const id = queue.shift();
      if (loaded.has(id)) continue;
      running++;
      loadOne(id).then(() => { running--; pump(); });
    }
  };
  const queueLayers = (data, focus) => {
    if (!data.layers) return;
    const at = focus ?? data.home, order = [at];
    for (let d = 1; d < data.layers.length; d++) {
      if (at - d >= 0) order.push(at - d);
      if (at + d < data.layers.length) order.push(at + d);
    }
    const seen = new Set();
    queue = [];
    order.forEach(i => data.layers[i].tiles.forEach(([id]) => {
      if (!seen.has(id) && !loaded.has(id)) { seen.add(id); queue.push(id); }
    }));
    pump();
  };

  // ---------- Map surface: dual-plane pan/fade for center/map changes, single-plane shift for layer switches ----------
  let PUID = 0;
  function Stage(p) {
    const planes = useRef([]), els = useRef(new Map()), cEl = useRef(null);
    const pos = useRef(null), prevC = useRef(null);
    const [, force] = useState(0);
    const { size, cell, view: V } = p;
    const px = (t) => ({ left: (t.dx - 0.5 - V.left) * cell, top: (V.top - t.dy - 0.5) * cell });
    const ct = p.tiles[0], cp = px(ct);
    const look = new Map();
    p.tiles.forEach(t => look.set(`${t.dx},${t.dy}`, t.id));
    const nonCenter = p.tiles.slice(1).map(t => ({ id: t.id, kind: t.kind, ...px(t) }));
    const geo = {
      cell,
      org: `${cp.left + cell / 2}px ${cp.top + cell / 2}px`,
      tiles: nonCenter,
    };
    const pl = planes.current, top = pl[pl.length - 1];
    if (!top || top.layoutKey !== p.layoutKey) {
      pl.forEach(x => { if (!x.out) { x.out = true; x.runOut = true; x.tr = p.trans; } });
      pl.push({
        uid: ++PUID,
        key: p.planeKey,
        layoutKey: p.layoutKey,
        runIn: !!top,
        tr: p.trans,
        morph: false,
        fast: false,
        entering: null,
        ...geo,
      });
      while (pl.filter(x => x.out).length > 2) pl.splice(pl.findIndex(x => x.out), 1);
    } else if (top.key !== p.planeKey) {
      const oldIds = new Set(top.tiles.map(t => t.id));
      top.key = p.planeKey;
      top.morph = true;
      top.fast = !!p.trans?.fast;
      top.entering = new Set(nonCenter.filter(t => !oldIds.has(t.id)).map(t => t.id));
      Object.assign(top, geo);
    } else {
      Object.assign(top, geo);
    }

    const hit = (x, y) => {
      if (x < 0 || y < 0 || x > size || y > size) return null;
      const id = look.get(`${Math.round(x / cell + V.left)},${Math.round(V.top - y / cell)}`);
      return id == null ? null : id;
    };
    const where = (e) => {
      const r = e.currentTarget.getBoundingClientRect(), k = size / (r.width || size);
      const q = { x: (e.clientX - r.left) * k, y: (e.clientY - r.top) * k };
      if (e.pointerType === "mouse") pos.current = q;
      return hit(q.x, q.y);
    };

    useLayoutEffect(() => {
      const rm = RM();
      for (const x of planes.current) {
        const el = els.current.get(x.uid);
        if (!el || !(x.runIn || x.runOut)) continue;
        const tr = x.tr || { kind: "fade" }, fast = rm || !!tr.fast;
        const pan = tr.kind === "pan" && !rm, lay = tr.kind === "layer" && !fast;
        const D = fast ? 140 : pan ? 480 : 360;
        if (x.runOut) {
          x.runOut = false; x.runIn = false;
          const cs = getComputedStyle(el), op = +cs.opacity, tf = cs.transform === "none" ? "none" : cs.transform;
          el.getAnimations().forEach(a => a.cancel());
          const to = pan ? `translate(${-tr.ox}px,${-tr.oy}px)` : lay ? `scale(${1 + 0.035 * tr.dir})` : tf;
          const kf = fast ? [{ opacity: op, transform: tf }, { opacity: 0, transform: to }]
            : [{ opacity: op, transform: tf }, { opacity: 0, offset: 0.4 }, { opacity: 0, transform: to }];
          const a = el.animate(kf, { duration: D, easing: fast ? "linear" : EASE, fill: "forwards" });
          a.onfinish = () => { planes.current = planes.current.filter(y => y !== x); force(n => n + 1); };
        } else {
          x.runIn = false;
          const from = pan ? `translate(${tr.ox}px,${tr.oy}px)` : lay ? `scale(${1 - 0.035 * tr.dir})` : "none";
          const kf = fast ? [{ opacity: 0 }, { opacity: 1 }]
            : [{ opacity: 0, transform: from }, { opacity: 0, offset: 0.35 }, { opacity: 1, transform: "none" }];
          el.animate(kf, { duration: D, easing: EASE, fill: "backwards" });
        }
      }
      const pv = prevC.current;
      if (pv && pv.key !== p.planeKey && pv.id !== ct.id && cEl.current) {
        const tr = p.trans || {};
        cEl.current.getAnimations().forEach(a => a.cancel());
        if (tr.kind === "pan" && !rm) {
          cEl.current.animate([{ transform: `translate(${tr.ox}px,${tr.oy}px)` }, { transform: "translate(0,0)" }],
                              { duration: 480, easing: EASE });
        } else {
          cEl.current.animate(rm ? [{ opacity: 0 }, { opacity: 1 }] : [{ opacity: 0 }, { opacity: 0, offset: 0.35 }, { opacity: 1 }],
                              { duration: rm ? 140 : 360, easing: EASE });
        }
      }
      prevC.current = { key: p.planeKey, id: ct.id };
    });
    // After swapping planes, refresh the inspector for whatever tile is now under the cursor.
    useEffect(() => {
      if (pos.current) { const id = hit(pos.current.x, pos.current.y); if (id !== p.hoverId) p.onHover(id); }
    }, [p.planeKey]); // eslint-disable-line react-hooks/exhaustive-deps

    const ccx = cp.left + cell / 2, ccy = cp.top + cell / 2;
    const focalOf = (id) => {
      const m = p.info && p.info[String(id)];
      return m && m.fx != null ? `${m.fx}% ${m.fy}%` : "50% 50%";
    };
    const ring = (id, kind) => {
      const t = p.tiles.find(t => t.id === id);
      if (!t) return null;
      const q = px(t);
      return html`<div key=${kind} class=${`axm-ring ${kind}`} style=${{ left: q.left, top: q.top, width: cell, height: cell }} />`;
    };
    const selTile = p.selId != null && p.selId !== ct.id && !p.locked ? p.tiles.find(t => t.id === p.selId) : null;
    let selPop = null;
    if (selTile) {
      const sp = px(selTile);
      const popLeft = clamp(sp.left + cell / 2, 74, Math.max(74, size - 74));
      const popAbove = sp.top + cell + 42 > size;
      const popTop = popAbove ? Math.max(4, sp.top - 34) : Math.min(size - 34, sp.top + cell + 6);
      selPop = html`
        <div class="axm-sel-pop" style=${{ left: popLeft, top: popTop }}
             onPointerMove=${e => e.stopPropagation()}
             onClick=${e => e.stopPropagation()}
             onDoubleClick=${e => e.stopPropagation()}>
          <button type="button" class="axm-pop-btn primary" onClick=${() => p.onRecentre(selTile.id)}>${tr("從這張走")}</button>
          <button type="button" class="axm-pop-btn" onClick=${() => p.onOpen(selTile.id)}>${tr("大圖")}</button>
        </div>`;
    }
    return html`
      <div class="axm-stage" tabIndex="0" role="application" aria-disabled=${p.locked || undefined}
           aria-describedby=${p.descriptionId} style=${{ width: size, height: size, cursor: p.busy ? "wait" : !p.locked && p.hoverId != null ? "pointer" : "default" }}
           aria-label=${tr("視覺鄰域地圖。方向鍵移動，Enter 開大圖，C 從這張走，P 釘選，PageUp / PageDown 換穿著層")}
           onPointerMove=${e => { if (p.locked || e.pointerType !== "mouse") return; const id = where(e); if (id !== p.hoverId) p.onHover(id); }}
           onPointerLeave=${() => { pos.current = null; if (p.hoverId != null) p.onHover(null); }}
           onMouseDown=${e => { if (e.button === 1 && !p.locked && where(e) != null) e.preventDefault(); }}
           onAuxClick=${e => {
             if (e.button !== 1 || p.locked) return;
             const id = where(e);
             if (id != null && id !== ct.id) { e.preventDefault(); p.onRecentre(id); }
           }}
           onClick=${e => {
             if (p.locked) return;
             e.currentTarget.focus({ preventScroll: true });
             const id = where(e);
             if (e.shiftKey && id != null && id !== ct.id) { p.onRecentre(id); return; }
             p.onSelect(id);
           }}
           onDoubleClick=${e => { const id = where(e); if (!p.locked && id != null) p.onOpen(id); }}
           onKeyDown=${e => {
             if (e.key.startsWith("Arrow") || e.key === "PageUp" || e.key === "PageDown") pos.current = null;
             p.onKey(e);
           }}>
        <svg class="axm-axes" width=${size} height=${size} aria-hidden="true">
          <line x1=${ccx} y1="0" x2=${ccx} y2=${size} /><line x1="0" y1=${ccy} x2=${size} y2=${ccy} />
        </svg>
        ${planes.current.map(x => html`
          <div key=${"p" + x.uid} class=${`axm-plane ${x.morph ? "morph" : ""} ${x.fast ? "fast" : ""}`} style=${{ transformOrigin: x.org }}
               ref=${el => { if (el) els.current.set(x.uid, el); else els.current.delete(x.uid); }}>
            ${x.tiles.map(t => {
              const isHov = !x.out && !p.locked && p.hoverId === t.id;
              const isEnter = !x.out && x.morph && x.entering?.has(t.id);
              return html`
                <div key=${t.id} class=${`axm-tile ${t.kind}${isHov ? " is-hov" : ""}${isEnter ? " entering" : ""}`}
                     style=${{ width: x.cell, height: x.cell, "--tx": `${t.left}px`, "--ty": `${t.top}px` }}>
                  <img src=${thumb(t.id)} alt="" draggable="false" decoding="async"
                       style=${{ objectPosition: focalOf(t.id) }}
                       class=${loaded.has(t.id) ? "ok" : ""} onLoad=${e => { loaded.add(t.id); e.currentTarget.classList.add("ok"); }} />
                </div>`;
            })}
          </div>`)}
        <div ref=${cEl} class="axm-tile center" style=${{ width: cell, height: cell, "--tx": `${cp.left}px`, "--ty": `${cp.top}px` }}>
          <img src=${thumb(ct.id)} alt="" draggable="false" class="ok" style=${{ objectPosition: focalOf(ct.id) }} />
        </div>
        ${p.selId != null ? ring(p.selId, "sel") : null}
        ${p.hoverId != null && p.hoverId !== p.selId ? ring(p.hoverId, "hov") : null}
        ${selPop}
        ${p.busy ? html`<span class="axm-busy" aria-hidden="true"></span>` : null}
      </div>`;
  }

  // ---------- Viewport size (UI scale uses body zoom, convert back to CSS px) ----------
  const uiScale = () => parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--ui-scale")) || 1;
  function useViewport() {
    const [vp, setVp] = useState(() => ({ w: innerWidth / uiScale(), h: innerHeight / uiScale() }));
    useEffect(() => {
      const on = () => setVp({ w: innerWidth / uiScale(), h: innerHeight / uiScale() });
      addEventListener("resize", on);
      return () => removeEventListener("resize", on);
    }, []);
    return vp;
  }

  window.AxisMap = function AxisMap({ initialCenter, modal, onClose, onOpen, toast, escBlocked }) {
    const [hist, setHist] = useState(initialCenter != null ? [initialCenter] : []);
    const [pos, setPos] = useState(0);
    const [mapKey, setMapKey] = useState("light");
    const [count, setCount] = useState(DEFAULT_COUNT);
    const [diverse, setDiverse] = useState(false);
    const [layer, setLayer] = useState(null);       // null = center's layer
    const [hov, setHov] = useState(null);
    const [sel, setSel] = useState(null);
    const [pins, setPins] = useState([]);
    const [fs, setFs] = useState(!!modal);
    const [shown, setShown] = useState(null);       // { key, data }
    const [trans, setTrans] = useState({ kind: "fade" });
    const [busy, setBusy] = useState(false);
    const [failure, setFailure] = useState(null);
    const [rolling, setRolling] = useState(false);
    const [empty, setEmpty] = useState(null);       // start API reported no mappable photos
    const [width, setWidth] = useState(1040);
    const transRef = useRef({ kind: "fade" });
    const lastLayerAt = useRef(0);
    const shellRef = useRef(null);
    const rulerRef = useRef(null), rulerWheelRef = useRef(null);
    const expandRef = useRef(null), closeRef = useRef(null), trailRef = useRef(null);
    const fullscreenOpener = useRef(null);
    const detailOpener = useRef(null);
    const startRequest = useRef(0);
    const uid = useId();
    const heldHeight = useRef(0);
    const vp = useViewport();
    const center = hist[pos];
    const dedupe = diverse ? DIVERSE_DEDUPE : DEFAULT_DEDUPE;
    const say = toast || (() => {});

    const [retry, setRetry] = useState(0);
    // Start and random-pick share a generation counter so stale responses after navigation/unmount are ignored.
    useEffect(() => {
      if (initialCenter != null || center != null) return;
      const gen = ++startRequest.current;
      setBusy(true); setFailure(null); setEmpty(null);
      api("/api/axis-map/start").then(r => {
        if (gen !== startRequest.current) return;
        setBusy(false);
        if (r.center) setHist([r.center.id]); else setEmpty(r.message || "");
      }).catch(e => { if (gen === startRequest.current) { setBusy(false); setFailure(e.message); } });
      return () => { startRequest.current++; };
    }, [retry, center]); // eslint-disable-line react-hooks/exhaustive-deps
    useEffect(() => () => { startRequest.current++; }, []);

    // Map: wait for the new plane's thumbnails before swapping so animations show loaded images.
    useEffect(() => {
      if (center == null) return;
      let dead = false;
      setBusy(true); setFailure(null);
      fetchMap(center, mapKey, count, dedupe).then(async data => {
        if (dead) return;
        const L = data.layers && data.layers[data.home];
        if (L) await preload(L.tiles.map(t => t[0]), 450);
        if (dead) return;
        setShown({ key: `${center}|${mapKey}|${count}|${dedupe}`, data });
        setTrans(transRef.current);
        transRef.current = { kind: "fade" };
        setBusy(false); setFailure(null);
        queueLayers(data);
      }).catch(e => { if (!dead) { setBusy(false); setFailure(e.message); } });
      return () => { dead = true; };
    }, [center, mapKey, count, dedupe, retry]);

    // Measure container width in embedded mode to size the map.
    useEffect(() => {
      const el = shellRef.current;
      if (!el || !window.ResizeObserver) return;
      const ro = new ResizeObserver(([e]) => setWidth(e.contentRect.width));
      ro.observe(el);
      return () => ro.disconnect();
    }, [fs]);

    // Coordinate focus between fullscreen overlay and detail modal; restore trigger focus on close.
    useEffect(() => {
      if (!fs) return;
      const opener = fullscreenOpener.current || document.activeElement;
      const overflow = document.body.style.overflow;
      document.body.style.overflow = "hidden";
      closeRef.current?.focus({ preventScroll: true });
      return () => {
        document.body.style.overflow = overflow;
        requestAnimationFrame(() => {
          const target = opener?.isConnected && opener !== document.body ? opener : expandRef.current;
          target?.focus({ preventScroll: true });
        });
      };
    }, [fs]);
    useEffect(() => {
      if (!fs || escBlocked) return;
      const onTab = e => {
        if (e.key !== "Tab" || e.defaultPrevented) return;
        const el = shellRef.current;
        const nodes = [...el.querySelectorAll('button:not(:disabled), input:not(:disabled), summary, [tabindex="0"]')]
          .filter(n => n.tabIndex >= 0 && n.getClientRects().length);
        const first = nodes[0], last = nodes[nodes.length - 1];
        if (!first) return;
        if (!el.contains(document.activeElement) || (e.shiftKey ? document.activeElement === first : document.activeElement === last)) {
          e.preventDefault(); (e.shiftKey ? last : first).focus();
        }
      };
      const onFocus = e => {
        const el = shellRef.current;
        if (el && !el.contains(e.target)) closeRef.current?.focus({ preventScroll: true });
      };
      document.addEventListener("keydown", onTab);
      document.addEventListener("focusin", onFocus);
      return () => { document.removeEventListener("keydown", onTab); document.removeEventListener("focusin", onFocus); };
    }, [fs, escBlocked]);
    useEffect(() => {
      if (escBlocked || !detailOpener.current) return;
      const target = detailOpener.current;
      detailOpener.current = null;
      if (target.isConnected) target.focus({ preventScroll: true });
    }, [escBlocked]);
    useEffect(() => {
      const list = trailRef.current, dot = list?.querySelector('[aria-current="step"]');
      if (!dot) return;
      const box = list.getBoundingClientRect(), item = dot.getBoundingClientRect();
      // Scroll only the breadcrumb strip; scrollIntoView would jump the whole Explore page to the map.
      if (item.left < box.left + 4) list.scrollLeft += (item.left - box.left - 4) / uiScale();
      else if (item.right > box.right - 4) list.scrollLeft += (item.right - box.right + 4) / uiScale();
    }, [pos, hist.length, fs]);

    // Esc: let an open detail modal handle it first, otherwise close fullscreen.
    useEffect(() => {
      if (!fs) return;
      const on = (e) => {
        if (e.key !== "Escape" || e.defaultPrevented || escBlocked) return;
        e.preventDefault();
        if (modal) onClose && onClose(); else setFs(false);
      };
      addEventListener("keydown", on);
      return () => removeEventListener("keydown", on);
    }, [fs, modal, escBlocked, onClose]);

    // ---------- Navigation & active data ----------
    const M = shown && shown.data;
    const ok = M && !M.unavailable;
    const current = shown?.key === `${center}|${mapKey}|${count}|${dedupe}`;
    const locked = busy || !current;
    const showRuler = ok ? !!M.layered : mapKey === "light";

    // ---------- Layout dimensions ----------
    const RULER = 132, GAP = 20, AXPAD = 48;
    const rulerW = showRuler ? RULER : 0;
    const insp = fs && width >= 1280 ? 320 : width >= 1100 ? 280 : 220;
    const avail = width - rulerW - (showRuler ? 2 : 1) * GAP - AXPAD - insp;
    const stacked = avail < 300;
    const size = Math.max(120, stacked ? Math.min(640, width - AXPAD)
      : Math.min(fs ? 1100 : 640, avail, fs ? Math.max(240, vp.h - 190) : 640));

    const go = (patch) => {
      if (center != null) { startRequest.current++; setRolling(false); }
      transRef.current = { kind: "fade" };
      setHov(null); setSel(null); setLayer(null);
      if (patch.hist) setHist(patch.hist);
      if (patch.pos != null) setPos(patch.pos);
      if (patch.map) setMapKey(patch.map);
    };
    const reroll = () => {
      const gen = ++startRequest.current;
      setRolling(true);
      api(`/api/axis-map/start?lucky=1${center != null ? `&exclude=${center}` : ""}`)
        .then(r => {
          if (gen !== startRequest.current) return;
          setRolling(false);
          if (r.center) { setEmpty(null); go({ hist: [r.center.id], pos: 0 }); }
          else if (center == null) setEmpty(r.message || "");
          else say(r.message || tr("沒有其他可用的照片"));
        })
        .catch(e => { if (gen === startRequest.current) { if (center == null) setFailure(e.message); else say(e.message); } })
        .finally(() => { if (gen === startRequest.current) setRolling(false); });
    };
    const open = (id) => {
      if (id == null || !onOpen) return;
      const active = document.activeElement;
      if (shellRef.current?.contains(active)) detailOpener.current = active;
      onOpen(id);
    };
    const togglePin = (id) => {
      if (id == null) return;
      setPins(prev => prev.includes(id) ? prev.filter(x => x !== id) : [...prev, id]);
    };

    const nL = M && M.layered ? M.layers.length : 1;
    const li = ok && M.layered ? clamp(layer ?? M.home, 0, nL - 1) : 0;
    const L = ok ? M.layers[li] : null;
    const cell = ok ? size / M.view.span : 0;
    const tiles = ok ? L.tiles.map(([id, dx, dy], j) => ({
      id, dx, dy, kind: j === 0 ? "center" : (id === L.anchor && L.anchor !== M.center ? "anchor" : "") })) : [];
    const byId = new Map(tiles.map(t => [t.id, t]));
    const hovId = hov != null && byId.has(hov) ? hov : null;
    const target = sel ?? hovId ?? (M ? M.center : center);

    const recentre = (id) => {
      if (locked || id == null || id === center) return;
      startRequest.current++; setRolling(false);
      const t = byId.get(id);
      transRef.current = t ? { kind: "pan", ox: t.dx * cell, oy: -t.dy * cell } : { kind: "fade" };
      setHist(h => h.slice(0, pos + 1).concat(id));
      setPos(p => p + 1);
      setLayer(null); setHov(null); setSel(null);
    };
    const pickLayer = (f) => {
      if (!ok || !M.layered || locked) return;
      const now = Date.now(), fast = now - lastLayerAt.current < 220;
      lastLayerAt.current = now;
      const cur = layer ?? M.home, i = clamp(typeof f === "function" ? f(cur) : f, 0, nL - 1);
      if (i === cur) return;
      setTrans({ kind: "layer", dir: Math.sign(i - cur), fast });
      setLayer(i);
      queueLayers(M, i);
    };
    // Prefetch the map for the selected/hovered photo so "Walk from here" swaps immediately.
    useEffect(() => {
      const id = sel ?? hovId;
      if (id == null || id === center) return;
      const t = setTimeout(() => { fetchMap(id, mapKey, count, dedupe).catch(() => {}); }, sel != null ? 0 : 280);
      return () => clearTimeout(t);
    }, [sel, hovId, mapKey, count, dedupe, center]);

    const DIRS = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
    const mapKeyDown = (e) => {
      if (!ok || locked) return;
      const k = e.key;
      if (k === "PageUp" || k === "PageDown") { e.preventDefault(); setHov(null); pickLayer(c => c + (k === "PageUp" ? 1 : -1)); return; }
      const dv = DIRS[k];
      if (dv) {
        e.preventDefault();
        const f = byId.get(sel) || tiles[0];
        let best = null, bs = 1e9;
        for (const t of tiles) {
          if (t === f) continue;
          const ax = t.dx - f.dx, ay = t.dy - f.dy, al = ax * dv[0] + ay * dv[1];
          if (al <= 0) continue;
          const s = al + 2 * Math.abs(ax * dv[1] - ay * dv[0]);
          if (s < bs) { bs = s; best = t; }
        }
        setSel((best || f).id); setHov(null);
        return;
      }
      if (k === "Enter") { e.preventDefault(); open(target); return; }
      if ((k === "c" || k === "C") && !e.metaKey && !e.ctrlKey && !e.altKey) { e.preventDefault(); recentre(target); return; }
      if ((k === "p" || k === "P") && !e.metaKey && !e.ctrlKey && !e.altKey) { e.preventDefault(); togglePin(target); return; }
      if (k === "Escape" && sel != null) { e.preventDefault(); setSel(null); }
    };

    // ---------- Clothing depth rail: native slider for drag/cancel, thumbnails and wheel select layers directly ----------
    const m = mapText(M ? M.map : mapKey);      // labels track rendered data, not pending tab click
    rulerWheelRef.current = (e) => {
      if (!ok || !M || !M.layered || locked) return;
      e.preventDefault();
      pickLayer(c => c + (e.deltaY < 0 ? 1 : -1));
    };
    const rulerLayered = Boolean(ok && M && M.layered);
    useEffect(() => {
      const el = rulerRef.current;
      if (!el) return;
      const h = (e) => rulerWheelRef.current && rulerWheelRef.current(e);
      el.addEventListener("wheel", h, { passive: false });
      return () => el.removeEventListener("wheel", h);
    }, [showRuler, rulerLayered]);
    const ruler = () => {
      if (!showRuler) return null;
      if (!ok || !M.layered) {
        return html`<div class="axm-ruler-empty" style=${{ height: size }}>
          ${M && !M.unavailable ? html`<span>${tr("這張地圖")}<br />${tr("沒有穿著軸")}</span>` : null}</div>`;
      }
      const mx = Math.max(...M.histo, 1), th = clamp(Math.floor((size - 48) / nL) - 12, 16, 34);
      return html`
        <div class="axm-ruler" ref=${rulerRef} style=${{ height: stacked ? undefined : size }}>
          <div class="axm-ruler-poles"><span>${stacked ? m.layer[0] : m.layer[1]}</span><span>${stacked ? m.layer[1] : m.layer[0]}</span></div>
          <input type="range" class="axm-layer-range" min="1" max=${nL} step="1" value=${li + 1}
             aria-label=${tr("穿著程度")} aria-orientation=${stacked ? "horizontal" : "vertical"} disabled=${locked}
             aria-valuemin="1" aria-valuemax=${nL} aria-valuenow=${li + 1}
             aria-valuetext=${tr("第 {n} 層，共 {m} 層", { n: li + 1, m: nL }) + (li === M.home ? tr("，中心在這層") : "")}
             onChange=${e => pickLayer(Number(e.currentTarget.value) - 1)} />
          <div class="axm-rows">
            ${(stacked ? [...Array(nL).keys()] : [...Array(nL).keys()].reverse()).map(i => {
              const cur = i === li;
              return html`
                <button type="button" key=${i} class=${`axm-row ${cur ? "cur" : ""}`} aria-pressed=${cur} disabled=${locked}
                     aria-label=${tr("第 {n} 層，共 {m} 層", { n: i + 1, m: nL }) + (i === M.home ? tr("，中心在這層") : "")}
                     onClick=${() => pickLayer(i)}
                     title=${tr("第 {n} 層 · 最像的 {top} 張裡有 {k} 張在這層", { n: i + 1, top: 200, k: M.histo[i] })}>
                  <img class="axm-row-thumb" src=${thumb(M.layers[i].anchor)} alt="" draggable="false"
                       style=${{ width: th, height: th }} />
                  <span class="axm-row-bar"><span style=${{ width: `${Math.max(6, M.histo[i] / mx * 100)}%` }}></span></span>
                  <span class="axm-row-tag">${i === M.home ? tr("中心") : i + 1}</span>
                </button>`;
            })}
          </div>
        </div>`;
    };

    // ---------- Inspector sidebar ----------
    const mode = hovId != null ? "hover" : sel != null ? "sel" : "center";
    const modeLabel = { hover: tr("滑過"), sel: tr("已選取"), center: tr("中心") }[mode];
    const targetInfo = ok && target != null ? M.info?.[String(target)] : null;
    const isPinned = target != null && pins.includes(target);
    let note = null, noteLayer = null;
    if (ok && target != null && !byId.has(target)) {
      const ls = M.layers.map((LL, i) => LL.tiles.some(t => t[0] === target) ? i : -1).filter(i => i >= 0);
      if (ls.length) {
        noteLayer = ls.reduce((a, b) => Math.abs(b - li) < Math.abs(a - li) ? b : a);
        note = tr("這一層沒有這張，它在第 {n} 層。", { n: ls.map(i => i + 1).join("、") });
      } else note = tr("這張不在這張地圖的任何一層。");
    }
    const compareRow = (labelLo, labelHi, cVal, tVal) => html`
      <div class="axm-cmp-row">
        <span class="axm-cmp-pole">${labelLo}</span>
        <span class="axm-cmp-track">
          <i class="axm-cmp-c" style=${{ left: `${clamp(cVal, 0, 1) * 100}%` }} />
          <i class="axm-cmp-t" style=${{ left: `${clamp(tVal, 0, 1) * 100}%` }} />
        </span>
        <span class="axm-cmp-pole hi">${labelHi}</span>
      </div>`;
    const inspector = html`
      <aside class="axm-insp" aria-label=${tr("照片預覽")} style=${{ width: stacked ? undefined : insp }}>
        <div class="axm-insp-head">
          <span class=${`axm-mode ${mode}`}>${modeLabel}</span>
          <span class="axm-insp-id">${target != null ? `#${target}` : ""}</span>
          ${targetInfo?.name ? html`<span class="axm-insp-name" title=${targetInfo.name}>${targetInfo.name}</span>` : null}
        </div>
        <button type="button" class="axm-big"
                onClick=${() => open(target)} aria-label=${tr("開大圖")} disabled=${target == null || !ok}>
          ${target != null ? html`<img key=${target} src=${thumb(target)} alt="" draggable="false" />` : null}
        </button>
        <div class="axm-insp-actions">
          <button type="button" class="btn btn-primary" disabled=${locked || !ok || target == null || target === center}
                  onClick=${() => recentre(target)}>${tr("從這張走")}<kbd>C</kbd></button>
          <button type="button" class="btn btn-ghost" disabled=${target == null || !ok} onClick=${() => open(target)}>${tr("開大圖")}</button>
          <button type="button" class=${`btn btn-ghost axm-pin-btn ${isPinned ? "on" : ""}`}
                  aria-pressed=${isPinned} disabled=${target == null || !ok}
                  onClick=${() => togglePin(target)}>${isPinned ? tr("已釘選") : tr("釘選")}<kbd>P</kbd></button>
        </div>
        ${ok && target != null && target !== M.center && targetInfo && M.center_pct ? html`
          <div class="axm-cmp" aria-label=${tr("與中心的軸向對照")}>
            ${compareRow(m.x[0], m.x[1], M.center_pct.x, targetInfo.x)}
            ${compareRow(m.y[0], m.y[1], M.center_pct.y, targetInfo.y)}
            ${M.layered && m.layer && M.center_pct.layer != null && targetInfo.layer != null
              ? compareRow(m.layer[0], m.layer[1], M.center_pct.layer, targetInfo.layer) : null}
          </div>` : null}
        ${note ? html`
          <button type="button" class="axm-note" disabled=${noteLayer == null}
                  onClick=${() => noteLayer != null && pickLayer(noteLayer)}>${note}</button>` : null}
        ${pins.length ? html`
          <div class="axm-pins">
            <div class="axm-pins-head">
              <span>${tr("已釘選 ({n})", { n: pins.length })}</span>
              <button type="button" class="axm-pins-clear" onClick=${() => setPins([])}>${tr("清空")}</button>
            </div>
            <div class="axm-pins-list">
              ${pins.map(id => html`
                <div key=${id} class=${`axm-pin-item ${id === center ? "cur" : ""}`}>
                  <button type="button" class="axm-pin-thumb" title=${`#${id}`}
                          aria-label=${tr("開啟已釘選 #{id}", { id })}
                          onClick=${e => e.shiftKey ? recentre(id) : open(id)}>
                    <img src=${thumb(id)} alt="" draggable="false" />
                  </button>
                  <button type="button" class="axm-pin-go" disabled=${locked || id === center}
                          title=${tr("從這張走")} aria-label=${tr("從 #{id} 走", { id })}
                          onClick=${() => recentre(id)}>◎</button>
                  <button type="button" class="axm-pin-x" title=${tr("取消釘選")}
                          aria-label=${tr("取消釘選 #{id}", { id })}
                          onClick=${() => togglePin(id)}>×</button>
                </div>`)}
            </div>
          </div>` : null}
      </aside>`;

    // ---------- Map canvas ----------
    let stage;
    const retryLoad = () => { setFailure(null); setRetry(n => n + 1); };
    if (failure && !M) {
      stage = html`<div class="axm-msg" style=${{ width: size, height: size }}>
        <span role="alert">${failure}</span><button type="button" class="btn btn-ghost" onClick=${retryLoad}>${tr("重試")}</button></div>`;
    } else if (empty != null) {
      stage = html`<div class="axm-msg" style=${{ width: size, height: size }}><span>${empty}</span></div>`;
    } else if (!M) {
      stage = html`<div class="axm-msg loading" style=${{ width: size, height: size }}><span>${tr("正在載入地圖…")}</span></div>`;
    } else if (M.unavailable) {
      stage = html`<div class="axm-msg" style=${{ width: size, height: size }}><span>${M.unavailable}</span></div>`;
    } else {
      stage = html`<${Stage} size=${size} cell=${cell} view=${M.view} tiles=${tiles}
        info=${M.info} layoutKey=${`${M.map}|${M.center}|${M.count ?? count}|${M.dedupe ?? dedupe}`}
        planeKey=${`${M.map}|${M.center}|${li}`} trans=${trans} busy=${busy} locked=${locked} descriptionId=${`${uid}-hint`}
        hoverId=${hovId} selId=${sel != null && byId.has(sel) ? sel : null}
        onHover=${id => setHov(id)} onSelect=${id => setSel(id)} onRecentre=${recentre} onOpen=${open} onKey=${mapKeyDown} />`;
    }
    const offHome = ok && M.layered && li !== M.home;
    const rulerColumn = showRuler ? html`<div key="ruler" class="axm-ruler-col">${ruler()}</div>` : null;
    const mapColumn = html`
      <div key="map" class="axm-map-col">
        <div class="axm-frame">
          <span class="axm-ax top">↑ ${m.y[1]}</span>
          <span class="axm-ax bottom">↓ ${m.y[0]}</span>
          <span class="axm-ax left">← ${m.x[0]}</span>
          <span class="axm-ax right">${m.x[1]} →</span>
          ${ok && M.center_pct ? html`
            <div class="axm-rail-x" aria-hidden="true"><span style=${{ left: `${clamp(M.center_pct.x, 0, 1) * 100}%` }}></span></div>
            <div class="axm-rail-y" aria-hidden="true"><span style=${{ bottom: `${clamp(M.center_pct.y, 0, 1) * 100}%` }}></span></div>` : null}
          ${stage}
        </div>
        <div class="axm-legend">
          <span><i class="sw center"></i>${tr("中心")}</span>
          ${offHome && L.anchor !== M.center ? html`<span><i class="sw anchor"></i>${tr("這一層最像中心的")}</span>` : null}
        </div>
      </div>`;

    const close = () => { if (modal) onClose && onClose(); else setFs(false); };
    const enterFs = () => {
      fullscreenOpener.current = document.activeElement;
      if (shellRef.current) heldHeight.current = shellRef.current.getBoundingClientRect().height / uiScale();
      setFs(true);
    };
    const shell = html`
      <section ref=${shellRef} class=${`axm-shell ${fs ? "fs" : ""} ${stacked ? "compact" : ""}`} aria-label=${tr("視覺鄰域地圖")}
               role=${fs ? "dialog" : undefined} aria-modal=${fs ? "true" : undefined}>
        <div class="axm-head">
          <h2>${tr("視覺鄰域地圖")}</h2>
          <div class="axm-head-actions">
            <button type="button" class="btn btn-ghost" disabled=${rolling || busy} onClick=${reroll}>${rolling ? tr("抽選中…") : tr("換一張")}</button>
            <button ref=${fs ? closeRef : expandRef} type="button" class="btn btn-ghost" onClick=${() => fs ? close() : enterFs()}>
              ${fs ? html`${tr("關閉")}<kbd>Esc</kbd>` : tr("全螢幕")}
            </button>
          </div>
        </div>
        <div class="axm-bar">
          <div class="axm-tabs" role="tablist" aria-label=${tr("地圖類型")}>
            ${MAP_KEYS.map(key => html`
              <button key=${key} id=${`${uid}-${key}`} type="button" role="tab" aria-selected=${mapKey === key}
                      tabIndex=${mapKey === key ? 0 : -1} aria-controls=${`${uid}-panel`}
                      class=${`axm-tab ${mapKey === key ? "on" : ""}`}
                      onKeyDown=${e => {
                        const idx = MAP_KEYS.indexOf(key);
                        const next = e.key === "Home" ? 0
                          : e.key === "End" ? MAP_KEYS.length - 1
                          : e.key === "ArrowRight" ? (idx + 1) % MAP_KEYS.length
                          : e.key === "ArrowLeft" ? (idx - 1 + MAP_KEYS.length) % MAP_KEYS.length
                          : null;
                        if (next == null) return;
                        e.preventDefault(); const k = MAP_KEYS[next]; if (k !== mapKey) go({ map: k });
                        e.currentTarget.parentElement.querySelectorAll('[role="tab"]')[next].focus();
                      }}
                      onClick=${() => { if (mapKey !== key) go({ map: key }); }}>${mapText(key).tab}</button>`)}
          </div>
          <span class="grow"></span>
          <nav class="axm-trail" aria-label=${tr("探索路徑")}>
            <button type="button" class="btn btn-ghost" disabled=${pos === 0} onClick=${() => go({ pos: pos - 1 })}>${tr("← 上一站")}</button>
            <div class="axm-trail-list" ref=${trailRef}>
              ${hist.map((id, i) => html`
                <button key=${i} type="button" class=${`axm-trail-dot ${i === pos ? "cur" : ""}`}
                        title=${tr("第 {n} 站 #{id}", { n: i + 1, id })} aria-label=${tr("第 {n} 站 #{id}", { n: i + 1, id })} aria-current=${i === pos ? "step" : undefined}
                        onClick=${() => { if (i !== pos) go({ pos: i }); }}>
                  <img src=${thumb(id)} alt="" draggable="false" />
                </button>`)}
            </div>
            <button type="button" class="btn btn-ghost" disabled=${pos >= hist.length - 1} onClick=${() => go({ pos: pos + 1 })}>${tr("下一站 →")}</button>
          </nav>
        </div>
        <div class="axm-meta">
          <div class="axm-readout" role="status" aria-live="polite" aria-atomic="true">
            ${busy ? tr("正在載入地圖…") : ok ? html`
              ${tr("{n} 張照片", { n: tiles.length })}
              ${M.layered ? html`<span class="axm-meta-divider" aria-hidden="true">·</span>${tr("第 {n} 層，共 {m} 層", { n: li + 1, m: nL })}` : null}
              ${sel != null ? html`<span class="axm-meta-divider" aria-hidden="true">·</span>${tr("已選取")} #${sel}` : null}` : null}
          </div>
          <div class="axm-controls">
            <div class="axm-seg-group" role="group" aria-label=${tr("地圖張數")}>
              ${COUNT_OPTIONS.map(n => html`
                <button key=${n} type="button" class=${`axm-seg ${count === n ? "on" : ""}`}
                        aria-pressed=${count === n} disabled=${busy}
                        onClick=${() => {
                          if (count === n) return;
                          transRef.current = { kind: "fade", fast: true };
                          setCount(n);
                        }}>${n}</button>`)}
            </div>
            <button type="button" class=${`btn btn-ghost axm-toggle ${diverse ? "on" : ""}`}
                    aria-pressed=${diverse} disabled=${busy}
                    title=${tr("放寬相似度去重門檻，減少同系列連拍")}
                    onClick=${() => {
                      transRef.current = { kind: "fade", fast: true };
                      setDiverse(d => !d);
                    }}>${tr("多樣探索")}</button>
            ${ok && M.layered ? html`<button type="button" class="btn btn-ghost axm-home" disabled=${!offHome || locked} onClick=${() => pickLayer(M.home)}>${tr("回到中心層")}</button>` : null}
          </div>
          <details class="axm-help"><summary>${tr("操作說明")}</summary>
            <p id=${`${uid}-hint`}>${tr("點選預覽，再點浮動按鈕或 Shift+點擊／中鍵從這張走，雙擊開大圖。方向鍵移動，Enter 開大圖，C 從這張走，P 釘選；PageUp / PageDown 或在左側刻度滾輪換層。")}</p>
          </details>
        </div>
        ${failure && M ? html`<div class="axm-error" role="alert"><span>${tr("未能載入地圖，仍顯示上一張。") + " " + failure}</span><button type="button" class="btn btn-ghost" onClick=${retryLoad}>${tr("重試")}</button></div>` : null}
        <div id=${`${uid}-panel`} role="tabpanel" aria-labelledby=${`${uid}-${mapKey}`} aria-busy=${busy}
             class=${`axm-body ${stacked ? "stacked" : ""} ${!showRuler ? "no-ruler" : ""}`} style=${{ "--axm-ruler-width": `${RULER}px`, "--axm-size": `${size}px` }}>
          ${stacked ? [mapColumn, rulerColumn] : [rulerColumn, mapColumn]}
          ${inspector}
        </div>
      </section>`;
    // Portal fullscreen view to body so ancestors with transforms/zoom don't trap position: fixed.
    // Keep a same-height placeholder in place to prevent layout jump on close.
    if (!fs) return shell;
    return html`
      ${modal ? null : html`<div class="axm-hold" style=${{ height: heldHeight.current || 0 }}></div>`}
      ${ReactDOM.createPortal(shell, document.body)}`;
  };
})();
