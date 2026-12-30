/* Reusable visual first-time onboarding guide for Label & Review pages.
   Exports window.V2Guides (and globalThis.V2Guides for Node unit tests). */
(() => {
  const R = typeof React !== "undefined" ? React : {};
  const { useState, useEffect, useRef, useCallback } = R;
  const html = typeof htm !== "undefined" && R.createElement ? htm.bind(R.createElement) : null;

  const GUIDE_PREFIX = "lis.guide.seen.";
  const trFn = (s, p) => (typeof tr === "function" ? tr(s, p) : s);

  function guideKey(page) {
    return `${GUIDE_PREFIX}${page}`;
  }

  function hasSeenGuide(page) {
    try {
      if (typeof localStorage === "undefined" || !localStorage) return false;
      return localStorage.getItem(guideKey(page)) === "1";
    } catch (e) {
      return false;
    }
  }

  function markGuideSeen(page) {
    try {
      if (typeof localStorage === "undefined" || !localStorage) return;
      localStorage.setItem(guideKey(page), "1");
    } catch (e) {}
  }

  function resetGuideSeen(page) {
    try {
      if (typeof localStorage === "undefined" || !localStorage) return;
      localStorage.removeItem(guideKey(page));
    } catch (e) {}
  }

  function usePageGuide(page) {
    const [open, setOpen] = useState(() => !hasSeenGuide(page));
    const closeGuide = useCallback(() => {
      markGuideSeen(page);
      setOpen(false);
    }, [page]);
    const openGuide = useCallback(() => {
      setOpen(true);
    }, []);
    return { open, openGuide, closeGuide };
  }

  function GuideTriggerButton({ onClick, label }) {
    const text = label || trFn("教學示意");
    const IconCmp = (typeof window !== "undefined" && window.Icon) || null;
    return html`
      <button type="button" class="btn-icon v2g-trigger"
              title=${text} aria-label=${text} onClick=${onClick}>
        ${IconCmp ? html`<${IconCmp} name="help" size=${15} />` : "?"}
      </button>`;
  }

  // ---------- Stylized mini SVG sample scenes (zero text walls) ----------
  function SampleScene({ kind = "beach", className = "" }) {
    if (kind === "beach") {
      return html`
        <svg viewBox="0 0 180 120" class=${"v2g-svg " + className} aria-hidden="true">
          <defs>
            <linearGradient id="v2g-sky-b" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#354472" />
              <stop offset="55%" stop-color="#c97b63" />
              <stop offset="100%" stop-color="#f2c17d" />
            </linearGradient>
            <linearGradient id="v2g-sea-b" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#2c6f82" />
              <stop offset="100%" stop-color="#17384a" />
            </linearGradient>
          </defs>
          <rect width="180" height="76" fill="url(#v2g-sky-b)" />
          <circle cx="118" cy="54" r="16" fill="#ffe1a8" opacity="0.92" />
          <rect y="72" width="180" height="28" fill="url(#v2g-sea-b)" />
          <ellipse cx="118" cy="79" rx="22" ry="3.2" fill="#ffd89a" opacity="0.45" />
          <ellipse cx="118" cy="87" rx="14" ry="2.2" fill="#ffd89a" opacity="0.28" />
          <path d="M0 95 Q60 88 120 96 T180 94 V120 H0 Z" fill="#cfa472" />
          <path d="M22 100 Q34 62 28 34" stroke="#222a38" stroke-width="5" fill="none" stroke-linecap="round" />
          <path d="M28 34 Q10 26 2 42 M28 34 Q20 18 44 20 M28 34 Q46 28 54 44 M28 34 Q16 38 10 54" stroke="#1f3a3c" stroke-width="4" fill="none" stroke-linecap="round" />
        </svg>`;
    }
    if (kind === "mountain") {
      return html`
        <svg viewBox="0 0 180 120" class=${"v2g-svg " + className} aria-hidden="true">
          <defs>
            <linearGradient id="v2g-sky-m" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#1e2a45" />
              <stop offset="100%" stop-color="#5c7fa3" />
            </linearGradient>
          </defs>
          <rect width="180" height="120" fill="url(#v2g-sky-m)" />
          <circle cx="42" cy="28" r="10" fill="#eef3ff" opacity="0.88" />
          <polygon points="0,120 56,42 118,120" fill="#2e3f58" />
          <polygon points="44,58 56,42 68,58 60,55 56,60 51,55" fill="#dfe8f7" />
          <polygon points="62,120 126,34 180,104 180,120" fill="#202f44" />
          <polygon points="110,56 126,34 142,54 132,51 126,57 119,51" fill="#e8effc" />
          <path d="M0 98 Q60 88 120 100 T180 96 V120 H0 Z" fill="#183230" />
          <polygon points="24,102 32,76 40,102" fill="#102523" />
          <polygon points="146,104 156,70 166,104" fill="#102523" />
        </svg>`;
    }
    return html`
      <svg viewBox="0 0 180 120" class=${"v2g-svg " + className} aria-hidden="true">
        <defs>
          <linearGradient id="v2g-sky-c" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#14182a" />
            <stop offset="100%" stop-color="#2c3252" />
          </linearGradient>
        </defs>
        <rect width="180" height="120" fill="url(#v2g-sky-c)" />
        <rect x="14" y="42" width="28" height="78" fill="#1d2238" />
        <rect x="48" y="24" width="34" height="96" fill="#242945" />
        <rect x="88" y="50" width="30" height="70" fill="#1b2035" />
        <rect x="124" y="30" width="42" height="90" fill="#232842" />
        <g fill="#f0c27a" opacity="0.85">
          <rect x="21" y="52" width="5" height="6" rx="1" />
          <rect x="31" y="64" width="5" height="6" rx="1" />
          <rect x="56" y="34" width="6" height="6" rx="1" />
          <rect x="68" y="46" width="6" height="6" rx="1" />
          <rect x="56" y="60" width="6" height="6" rx="1" />
          <rect x="96" y="60" width="5" height="6" rx="1" />
          <rect x="132" y="42" width="6" height="6" rx="1" />
          <rect x="146" y="56" width="6" height="6" rx="1" />
          <rect x="132" y="72" width="6" height="6" rx="1" />
        </g>
        <rect y="102" width="180" height="18" fill="#111422" />
        <ellipse cx="64" cy="110" rx="16" ry="2.2" fill="#f0c27a" opacity="0.32" />
        <ellipse cx="144" cy="110" rx="18" ry="2.2" fill="#64a8be" opacity="0.32" />
      </svg>`;
  }

  // ---------- Labeler Slides ----------
  function LabelDemoStage({ activeChoice, sampleIdx, onTry }) {
    const scenes = ["beach", "mountain", "city"];
    const curScene = scenes[sampleIdx % scenes.length];
    const badgeMap = {
      1: { cls: "pos", text: `✓ ${trFn("符合")}` },
      [-1]: { cls: "neg", text: `✕ ${trFn("不符合")}` },
      0: { cls: "unc", text: `? ${trFn("不確定")}` },
    };
    const badge = activeChoice != null ? badgeMap[activeChoice.value] : null;
    return html`
      <div class="v2g-demo-stage">
        <div class="v2g-mini-frame">
          <div class="v2g-mini-tagpill">
            <span class="v2g-tagdot"></span>
            ${trFn("海邊")}？
          </div>
          <div class=${"v2g-mini-photo" + (activeChoice ? " is-flash" : "")} key=${sampleIdx}>
            <${SampleScene} kind=${curScene} />
          </div>
          ${badge ? html`
            <div key=${activeChoice.seq} class=${"v2g-flash " + badge.cls}>${badge.text}</div>` : null}
        </div>
        <div class="v2g-demo-btns" role="group" aria-label=${trFn("互動示範")}>
          <button type="button" class=${"v2g-dbtn pos" + (activeChoice && activeChoice.value === 1 ? " is-hit" : "")}
                  onClick=${() => onTry(1)}>
            <span class="kbd">1</span><span>✓ ${trFn("符合")}</span>
          </button>
          <button type="button" class=${"v2g-dbtn neg" + (activeChoice && activeChoice.value === -1 ? " is-hit" : "")}
                  onClick=${() => onTry(-1)}>
            <span class="kbd">2</span><span>✕ ${trFn("不符合")}</span>
          </button>
          <button type="button" class=${"v2g-dbtn unc" + (activeChoice && activeChoice.value === 0 ? " is-hit" : "")}
                  onClick=${() => onTry(0)}>
            <span class="kbd">3</span><span>? ${trFn("不確定")}</span>
          </button>
        </div>
      </div>`;
  }

  function LabelTrainFlow() {
    return html`
      <div class="v2g-flow-scene">
        <div class="v2g-flow-card">
          <div class="v2g-pip-row">
            <span class="v2g-pip-lbl pos">✓</span>
            <span class="v2g-pip pos on"></span>
            <span class="v2g-pip pos on"></span>
          </div>
          <div class="v2g-pip-row">
            <span class="v2g-pip-lbl neg">✕</span>
            <span class="v2g-pip neg on"></span>
            <span class="v2g-pip neg on"></span>
          </div>
          <span class="v2g-flow-cap">2 / 2</span>
        </div>

        <div class="v2g-flow-arrow" aria-hidden="true">
          <span></span><span></span><span></span>
        </div>

        <div class="v2g-train-pill">${trFn("訓練")}</div>

        <div class="v2g-flow-arrow" aria-hidden="true">
          <span></span><span></span><span></span>
        </div>

        <div class="v2g-score-grid">
          <div class="v2g-sg-item s1">
            <${SampleScene} kind="beach" />
            <span class="v2g-sg-pill pos">94%</span>
          </div>
          <div class="v2g-sg-item s2">
            <${SampleScene} kind="beach" />
            <span class="v2g-sg-pill pos">88%</span>
          </div>
          <div class="v2g-sg-item s3">
            <${SampleScene} kind="mountain" />
            <span class="v2g-sg-pill mut">14%</span>
          </div>
        </div>
      </div>`;
  }

  function LabelShortcutsScene() {
    const keys = [
      ["1", trFn("符合"), "pos"],
      ["2", trFn("不符合"), "neg"],
      ["3", trFn("不確定"), "unc"],
      ["Z", trFn("復原"), ""],
      ["V", trFn("原圖"), ""],
      ["← →", trFn("切換"), ""],
    ];
    return html`
      <div class="v2g-keys-scene">
        <div class="v2g-key-grid">
          ${keys.map(([k, lbl, cls]) => html`
            <div key=${k} class=${"v2g-key-tile " + cls}>
              <span class="v2g-keycap">${k}</span>
              <span class="v2g-key-lbl">${lbl}</span>
            </div>`)}
        </div>
        <div class="v2g-mode-split" aria-hidden="true">
          <div class="v2g-ms-box">
            <span class="v2g-ms-single"></span>
            <small>${trFn("逐張")}</small>
          </div>
          <span class="v2g-ms-swap">⇄</span>
          <div class="v2g-ms-box">
            <span class="v2g-ms-grid"><i></i><i></i><i></i><i></i></span>
            <small>${trFn("格狀批次")}</small>
          </div>
        </div>
      </div>`;
  }

  // ---------- Review Slides ----------
  function ReviewBandScene() {
    return html`
      <div class="v2g-band-scene">
        <div class="v2g-band-cards">
          <div class="v2g-band-card c1">
            <${SampleScene} kind="beach" />
            <span class="v2g-sg-pill warn">68%</span>
          </div>
          <div class="v2g-band-card c2">
            <${SampleScene} kind="city" />
            <span class="v2g-sg-pill warn">74%</span>
          </div>
        </div>
        <div class="v2g-band-bar">
          <div class="v2g-band-seg low">
            <small>${trFn("略過")}</small>
          </div>
          <div class="v2g-band-seg mid">
            <span class="v2g-band-focus">${trFn("覆核區段")}</span>
          </div>
          <div class="v2g-band-seg hi">
            <small>${trFn("自動貼標")} ✓</small>
          </div>
        </div>
        <div class="v2g-band-scale">
          <span>0%</span><span>50%</span><span>100%</span>
        </div>
      </div>`;
  }

  function ReviewLoopScene({ loopState, onTry }) {
    const isOk = loopState === "approve";
    const isNo = loopState === "reject";
    return html`
      <div class="v2g-loop-scene">
        <div class=${"v2g-loop-card" + (isOk ? " is-ok" : isNo ? " is-no" : "")}>
          <div class="v2g-loop-thumb">
            <${SampleScene} kind="beach" />
            <span class="v2g-loop-score">72%</span>
            ${isOk ? html`<span class="v2g-loop-stamp pos">✓ ${trFn("夕陽")}</span>` : null}
            ${isNo ? html`<span class="v2g-loop-stamp neg">✕</span>` : null}
          </div>
          <div class="v2g-loop-btns">
            <button type="button" class=${"v2g-dbtn pos" + (isOk ? " is-hit" : "")}
                    onClick=${() => onTry("approve")}>
              <span class="kbd">1</span><span>✓ ${trFn("接受")}</span>
            </button>
            <button type="button" class=${"v2g-dbtn neg" + (isNo ? " is-hit" : "")}
                    onClick=${() => onTry("reject")}>
              <span class="kbd">2</span><span>✕ ${trFn("拒絕")}</span>
            </button>
          </div>
        </div>
        <div class=${"v2g-loop-target" + (isOk ? " is-ok" : isNo ? " is-no" : "")}>
          <span class="v2g-loop-pulse"></span>
          <b>${isOk ? `✓ ${trFn("已貼標")}` : isNo ? `↻ ${trFn("模型修正")}` : trFn("AI 模型")}</b>
        </div>
      </div>`;
  }

  function ReviewViewsScene({ viewMode, onSwitch }) {
    const modes = [
      ["list", trFn("清單")],
      ["focus", trFn("逐張")],
      ["grid", trFn("批次")],
    ];
    return html`
      <div class="v2g-views-scene">
        <div class="v2g-views-seg" role="group" aria-label=${trFn("檢視模式示意")}>
          ${modes.map(([k, lbl]) => html`
            <button key=${k} type="button" class=${viewMode === k ? "active" : ""}
                    onClick=${() => onSwitch(k)}>${lbl}</button>`)}
        </div>
        <div class="v2g-wire-wrap">
          ${viewMode === "list" ? html`
            <div class="v2g-wire-list">
              ${[0, 1, 2].map(i => html`
                <div key=${i} class="v2g-wire-row">
                  <span class="v2g-wr-img"></span>
                  <span class="v2g-wr-lines"><i></i><b></b></span>
                  <span class="v2g-wr-btns"><em class="pos">✓</em><em class="neg">✕</em></span>
                </div>`)}
            </div>` : null}
          ${viewMode === "focus" ? html`
            <div class="v2g-wire-focus">
              <div class="v2g-wf-stage"><${SampleScene} kind="beach" /></div>
              <div class="v2g-wf-side">
                <i class="v2g-wf-title"></i>
                <i class="v2g-wf-bar"></i>
                <span class="v2g-wf-btn pos">1 ✓</span>
                <span class="v2g-wf-btn neg">2 ✕</span>
                <span class="v2g-wf-btn">3</span>
              </div>
            </div>` : null}
          ${viewMode === "grid" ? html`
            <div class="v2g-wire-grid-wrap">
              <div class="v2g-wire-batch"><i></i><em class="pos">✓</em><em class="neg">✕</em></div>
              <div class="v2g-wire-grid">
                ${[0, 1, 2, 3, 4, 5].map(i => html`
                  <div key=${i} class=${"v2g-wg-cell" + (i < 2 ? " sel" : "")}>
                    ${i < 2 ? html`<b>✓</b>` : null}
                  </div>`)}
              </div>
            </div>` : null}
        </div>
      </div>`;
  }

  function PageGuideModal({ page, open, onClose }) {
    const isLabel = page === "label";
    const total = 3;
    const [step, setStep] = useState(0);
    const [sampleIdx, setSampleIdx] = useState(0);
    const [demoChoice, setDemoChoice] = useState(null);
    const [demoInteracted, setDemoInteracted] = useState(false);
    const [loopState, setLoopState] = useState("idle");
    const [loopInteracted, setLoopInteracted] = useState(false);
    const [wireMode, setWireMode] = useState("list");
    const [wireInteracted, setWireInteracted] = useState(false);
    const containerRef = useRef(null);
    const flashTimer = useRef(null);
    const prevOpen = useRef(false);

    useEffect(() => {
      if (open && !prevOpen.current) {
        setStep(0);
        setSampleIdx(0);
        setDemoChoice(null);
        setDemoInteracted(false);
        setLoopState("idle");
        setLoopInteracted(false);
        setWireMode("list");
        setWireInteracted(false);
      }
      prevOpen.current = open;
    }, [open]);

    useEffect(() => () => clearTimeout(flashTimer.current), []);

    const triggerLabelDemo = useCallback((value, manual = false) => {
      if (manual) setDemoInteracted(true);
      clearTimeout(flashTimer.current);
      setDemoChoice({ value, seq: Date.now() });
      flashTimer.current = setTimeout(() => {
        setDemoChoice(null);
        setSampleIdx(i => (i + 1) % 3);
      }, 950);
    }, []);

    const triggerLoopDemo = useCallback((action, manual = false) => {
      if (manual) setLoopInteracted(true);
      setLoopState(action);
    }, []);

    // Gentle auto-play on label slide 0 until user interacts
    useEffect(() => {
      if (!open || !isLabel || step !== 0 || demoInteracted) return undefined;
      const pattern = [1, -1, 0];
      let idx = 0;
      const id = setInterval(() => {
        triggerLabelDemo(pattern[idx % pattern.length], false);
        idx += 1;
      }, 2400);
      return () => clearInterval(id);
    }, [open, isLabel, step, demoInteracted, triggerLabelDemo]);

    // Gentle auto-play on review slide 1 until user interacts
    useEffect(() => {
      if (!open || isLabel || step !== 1 || loopInteracted) return undefined;
      const states = ["approve", "reject"];
      let idx = 0;
      triggerLoopDemo(states[0], false);
      const id = setInterval(() => {
        idx = (idx + 1) % states.length;
        triggerLoopDemo(states[idx], false);
      }, 2200);
      return () => clearInterval(id);
    }, [open, isLabel, step, loopInteracted, triggerLoopDemo]);

    // Gentle auto-cycle on review slide 2 until user clicks
    useEffect(() => {
      if (!open || isLabel || step !== 2 || wireInteracted) return undefined;
      const order = ["list", "focus", "grid"];
      const id = setInterval(() => {
        setWireMode(m => order[(order.indexOf(m) + 1) % order.length]);
      }, 2200);
      return () => clearInterval(id);
    }, [open, isLabel, step, wireInteracted]);

    const onKeyDown = useCallback((e) => {
      if (e.key === "ArrowRight") {
        e.preventDefault();
        setStep(s => Math.min(total - 1, s + 1));
        return true;
      }
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        setStep(s => Math.max(0, s - 1));
        return true;
      }
      if (isLabel && step === 0 && !e.ctrlKey && !e.metaKey && !e.altKey) {
        if (e.key === "1") { e.preventDefault(); triggerLabelDemo(1, true); return true; }
        if (e.key === "2") { e.preventDefault(); triggerLabelDemo(-1, true); return true; }
        if (e.key === "3") { e.preventDefault(); triggerLabelDemo(0, true); return true; }
      }
      if (!isLabel && step === 1 && !e.ctrlKey && !e.metaKey && !e.altKey) {
        if (e.key === "1") { e.preventDefault(); triggerLoopDemo("approve", true); return true; }
        if (e.key === "2") { e.preventDefault(); triggerLoopDemo("reject", true); return true; }
      }
      return false;
    }, [isLabel, step, triggerLabelDemo, triggerLoopDemo]);

    const useFocus = (typeof window !== "undefined" && typeof window.useDialogFocus === "function")
      ? window.useDialogFocus
      : () => {};
    useFocus({ open, containerRef, onClose, trapFocusIn: true, lockScroll: true, onKeyDown });

    if (!open) return null;

    const slides = isLabel ? [
      { title: trFn("看圖按 1 · 2 · 3"), sub: trFn("選好標籤，快速判斷是否符合") },
      { title: trFn("正反各 2 張，解鎖 AI 學習"), sub: trFn("訓練後自動幫整座圖庫打分") },
      { title: trFn("單手快刷，按 Z 隨時復原"), sub: trFn("點照片可放大，也能切格狀批次") },
    ] : [
      { title: trFn("只審 AI 拿不準的照片"), sub: trFn("高信心已自動貼標，這裡只需把關中間區段") },
      { title: trFn("點 ✓ 貼標，點 ✕ 幫 AI 修正"), sub: trFn("每次決定都會讓下次辨識更準") },
      { title: trFn("三種檢視，隨手切換"), sub: trFn("點任意縮圖都能直接放大看原圖") },
    ];
    const meta = slides[step];
    const IconCmp = (typeof window !== "undefined" && window.Icon) || null;

    return html`
      <div class="v2g-backdrop" onClick=${(e) => { if (e.target === e.currentTarget) onClose(); }}>
        <div class="v2g-modal" role="dialog" aria-modal="true"
             aria-label=${isLabel ? trFn("標記教學示意") : trFn("覆核教學示意")}
             ref=${containerRef}>
          <div class="v2g-head">
            <span class="v2g-kicker">${isLabel ? trFn("標記快速示意") : trFn("覆核快速示意")}</span>
            <button type="button" class="btn-icon v2g-close" aria-label=${trFn("關閉（Esc）")}
                    onClick=${onClose}>
              ${IconCmp ? html`<${IconCmp} name="close" size=${15} />` : "×"}
            </button>
          </div>

          <div class="v2g-visual">
            ${isLabel && step === 0 ? html`<${LabelDemoStage} activeChoice=${demoChoice} sampleIdx=${sampleIdx}
              onTry=${(v) => triggerLabelDemo(v, true)} />` : null}
            ${isLabel && step === 1 ? html`<${LabelTrainFlow} />` : null}
            ${isLabel && step === 2 ? html`<${LabelShortcutsScene} />` : null}
            ${!isLabel && step === 0 ? html`<${ReviewBandScene} />` : null}
            ${!isLabel && step === 1 ? html`<${ReviewLoopScene} loopState=${loopState}
              onTry=${(a) => triggerLoopDemo(a, true)} />` : null}
            ${!isLabel && step === 2 ? html`<${ReviewViewsScene} viewMode=${wireMode}
              onSwitch=${(m) => { setWireInteracted(true); setWireMode(m); }} />` : null}
          </div>

          <div class="v2g-copy" key=${`${page}-${step}`}>
            <h2>${meta.title}</h2>
            <p>${meta.sub}</p>
          </div>

          <div class="v2g-foot">
            <div class="v2g-dots" role="tablist" aria-label=${trFn("步驟")}>
              ${slides.map((_, i) => html`
                <button key=${i} type="button" role="tab" aria-selected=${i === step}
                        aria-label=${`${i + 1} / ${total}`}
                        class=${"v2g-dot" + (i === step ? " active" : "")}
                        onClick=${() => setStep(i)}></button>`)}
            </div>
            <div class="v2g-actions">
              ${step === 0
                ? html`<button type="button" class="btn-ghost small" onClick=${onClose}>${trFn("跳過")}</button>`
                : html`<button type="button" class="btn-secondary small" onClick=${() => setStep(s => s - 1)}>${trFn("上一步")}</button>`}
              ${step < total - 1
                ? html`<button type="button" class="btn-accent-solid small" onClick=${() => setStep(s => s + 1)}>${trFn("下一步")}</button>`
                : html`<button type="button" class="btn-accent-solid small" onClick=${onClose}>${trFn("開始使用")}</button>`}
            </div>
          </div>
        </div>
      </div>`;
  }

  const exports = {
    GUIDE_PREFIX,
    hasSeenGuide,
    markGuideSeen,
    resetGuideSeen,
    usePageGuide,
    GuideTriggerButton,
    PageGuideModal,
  };

  if (typeof window !== "undefined") {
    window.V2Guides = exports;
  }
  if (typeof globalThis !== "undefined") {
    globalThis.V2Guides = exports;
  }
})();
