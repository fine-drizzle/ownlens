/* Manual media upload modal, global drag-and-drop overlay, and collapsible
   floating progress drawer (Google Photos Web / Immich style).
   Exposes:
     window.V2UploadHost    mounted once in App so uploads persist across views
     window.V2UploadUtils   pure queue/filter helpers (also unit-tested in Node)
   Loaded after v2-core.js and before app.js; app.js globals (Icon, api, put,
   post, fmtBytes, isActiveJob) are read at runtime. */
(() => {
  const R = typeof React !== "undefined" ? React : {};
  const { useState, useEffect, useRef, useCallback, useMemo } = R;
  const html = typeof htm !== "undefined" && R.createElement ? htm.bind(R.createElement) : null;

  const MAX_CONCURRENT = 2;
  const MAX_PREVIEWS = 40;
  const IGNORED_NAMES = new Set(["thumbs.db", ".ds_store", "desktop.ini"]);
  const DEFAULT_IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"];
  const DEFAULT_VIDEO_EXTS = [".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".wmv", ".ts", ".flv"];

  function fileExt(name) {
    const raw = String(name || "");
    const dot = raw.lastIndexOf(".");
    if (dot <= 0 || dot === raw.length - 1) return "";
    return raw.slice(dot).toLowerCase();
  }

  function isIgnoredJunkFile(name) {
    const base = String(name || "").replace(/\\/g, "/").split("/").pop().trim().toLowerCase();
    return !base || IGNORED_NAMES.has(base);
  }

  function isSupportedFile(name, config) {
    const ext = fileExt(name);
    if (!ext) return false;
    const imgExts = config && Array.isArray(config.image_exts) && config.image_exts.length
      ? config.image_exts : DEFAULT_IMAGE_EXTS;
    if (imgExts.includes(ext)) return true;
    const vidsOn = config ? Boolean(config.videos_enabled) : false;
    const vidExts = vidsOn && config && Array.isArray(config.video_exts)
      ? config.video_exts : (vidsOn ? DEFAULT_VIDEO_EXTS : []);
    return vidExts.includes(ext);
  }

  function isImageExt(name, config) {
    const ext = fileExt(name);
    const imgExts = config && Array.isArray(config.image_exts) && config.image_exts.length
      ? config.image_exts : DEFAULT_IMAGE_EXTS;
    return imgExts.includes(ext);
  }

  function filterCandidateFiles(rawFiles, config) {
    const accepted = [];
    let ignored = 0;
    let unsupported = 0;
    for (const file of rawFiles || []) {
      if (!file || isIgnoredJunkFile(file.name)) {
        ignored += 1;
        continue;
      }
      if (config && !isSupportedFile(file.name, config)) {
        unsupported += 1;
        continue;
      }
      accepted.push(file);
    }
    return { accepted, ignored, unsupported };
  }

  function buildUploadUrl(item) {
    const params = new URLSearchParams();
    params.set("filename", item.name || "upload");
    if (item.directoryId != null) params.set("directory_id", String(item.directoryId));
    if (item.useBuiltin) params.set("use_builtin", "true");
    if (item.collectionId != null) params.set("collection_id", String(item.collectionId));
    if (item.organizeByDate != null) params.set("organize_by_date", item.organizeByDate ? "true" : "false");
    if (item.skipDuplicates != null) params.set("skip_duplicates", item.skipDuplicates ? "true" : "false");
    if (item.lastModified > 0) params.set("last_modified_ms", String(Math.round(item.lastModified)));
    return `/api/uploads/file?${params.toString()}`;
  }

  function summarizeQueue(items) {
    let queued = 0;
    let uploading = 0;
    let uploaded = 0;
    let duplicate = 0;
    let failed = 0;
    let cancelled = 0;
    let totalBytes = 0;
    let sentBytes = 0;
    for (const it of items || []) {
      const sz = Math.max(0, Number(it.size) || 0);
      if (it.status === "cancelled") {
        cancelled += 1;
        continue;
      }
      totalBytes += sz;
      if (it.status === "queued") queued += 1;
      else if (it.status === "uploading") {
        uploading += 1;
        sentBytes += Math.min(sz, Math.max(0, Number(it.loaded) || 0));
      } else if (it.status === "uploaded") {
        uploaded += 1;
        sentBytes += sz;
      } else if (it.status === "duplicate") {
        duplicate += 1;
        sentBytes += sz;
      } else if (it.status === "failed") {
        failed += 1;
      }
    }
    const active = queued + uploading;
    const total = active + uploaded + duplicate + failed;
    const done = uploaded + duplicate;
    const pct = totalBytes > 0
      ? Math.min(100, Math.round((sentBytes / totalBytes) * 100))
      : (total > 0 ? Math.min(100, Math.round(((done + failed) / total) * 100)) : 0);
    return { queued, uploading, active, uploaded, duplicate, failed, cancelled, total, done, pct, totalBytes, sentBytes };
  }

  function createQueueController({
    transport,
    onComplete,
    onChange,
    onUnauthorized,
    maxConcurrent = MAX_CONCURRENT,
  }) {
    let seq = 0;
    let items = [];
    let running = new Map(); // id -> abort()
    let batchNeedsScan = false;
    let batchNeedsRefresh = false;

    const emit = () => onChange && onChange(items.map(it => ({ ...it })));

    const update = (id, patch) => {
      const idx = items.findIndex(x => x.id === id);
      if (idx < 0) return;
      items[idx] = { ...items[idx], ...patch };
      emit();
    };

    const maybeFinishBatch = () => {
      if (running.size > 0) return;
      if (items.some(x => x.status === "queued")) return;
      const shouldScan = batchNeedsScan;
      const shouldRefresh = batchNeedsRefresh;
      batchNeedsScan = false;
      batchNeedsRefresh = false;
      if (shouldScan || shouldRefresh) {
        onComplete && onComplete({ needsScan: shouldScan, needsRefresh: shouldRefresh });
      }
    };

    const pump = () => {
      while (running.size < maxConcurrent) {
        const next = items.find(x => x.status === "queued");
        if (!next) break;
        const id = next.id;
        update(id, { status: "uploading", progress: 0, loaded: 0, error: null });
        const handle = transport(next, {
          onProgress: (loaded, total) => {
            const pct = total > 0 ? Math.min(99, Math.round((loaded / total) * 100)) : 0;
            update(id, { loaded, progress: pct });
          },
          onDone: (res) => {
            running.delete(id);
            const cur = items.find(x => x.id === id);
            if (!cur || cur.status === "cancelled") {
              pump();
              maybeFinishBatch();
              return;
            }
            if (res && res.status === "duplicate") {
              if (res.added_to_collection) batchNeedsRefresh = true;
              update(id, { status: "duplicate", progress: 100, loaded: cur.size, result: res, error: null });
            } else {
              batchNeedsScan = true;
              update(id, { status: "uploaded", progress: 100, loaded: cur.size, result: res, error: null });
            }
            pump();
            maybeFinishBatch();
          },
          onError: (err) => {
            running.delete(id);
            if (err && err.status === 401 && onUnauthorized) onUnauthorized();
            const cur = items.find(x => x.id === id);
            if (cur && cur.status !== "cancelled") {
              update(id, {
                status: err && err.aborted ? "cancelled" : "failed",
                error: err && err.aborted ? null : ((err && err.message) || "upload failed"),
              });
            }
            pump();
            maybeFinishBatch();
          },
        });
        running.set(id, handle);
      }
      maybeFinishBatch();
    };

    return {
      getItems: () => items.map(it => ({ ...it })),
      enqueue(files, opts = {}) {
        const added = [];
        for (const file of files || []) {
          const item = {
            id: `u${++seq}`,
            file,
            name: file.name || "upload",
            size: Number(file.size) || 0,
            lastModified: Number(file.lastModified) || 0,
            type: file.type || "",
            directoryId: opts.directoryId ?? null,
            useBuiltin: Boolean(opts.useBuiltin),
            collectionId: opts.collectionId ?? null,
            organizeByDate: opts.organizeByDate ?? null,
            skipDuplicates: opts.skipDuplicates ?? null,
            status: "queued",
            progress: 0,
            loaded: 0,
            error: null,
            result: null,
            previewUrl: opts.previewFor ? opts.previewFor(file) : null,
          };
          items.push(item);
          added.push(item);
        }
        if (added.length) {
          emit();
          pump();
        }
        return added;
      },
      cancel(id) {
        const abort = running.get(id);
        update(id, { status: "cancelled", error: null });
        if (abort) {
          running.delete(id);
          abort();
        }
        pump();
        maybeFinishBatch();
      },
      cancelAll() {
        const aborts = [...running.values()];
        running.clear();
        items = items.map(it => (it.status === "queued" || it.status === "uploading"
          ? { ...it, status: "cancelled", error: null } : it));
        emit();
        aborts.forEach(fn => { try { fn(); } catch (e) {} });
        maybeFinishBatch();
      },
      retry(id) {
        const cur = items.find(x => x.id === id);
        if (!cur || (cur.status !== "failed" && cur.status !== "cancelled")) return;
        update(id, { status: "queued", progress: 0, loaded: 0, error: null });
        pump();
      },
      retryAllFailed() {
        let any = false;
        items = items.map(it => {
          if (it.status === "failed") {
            any = true;
            return { ...it, status: "queued", progress: 0, loaded: 0, error: null };
          }
          return it;
        });
        if (any) {
          emit();
          pump();
        }
      },
      clearFinished(onRevoke) {
        const kept = [];
        for (const it of items) {
          if (it.status === "queued" || it.status === "uploading") {
            kept.push(it);
          } else if (onRevoke && it.previewUrl) {
            onRevoke(it.previewUrl);
          }
        }
        items = kept;
        emit();
      },
      clearAll(onRevoke) {
        this.cancelAll();
        for (const it of items) {
          if (onRevoke && it.previewUrl) onRevoke(it.previewUrl);
        }
        items = [];
        emit();
      },
    };
  }

  function xhrTransport(item, { onProgress, onDone, onError }) {
    const xhr = new XMLHttpRequest();
    let settled = false;
    const finish = (fn, arg) => {
      if (settled) return;
      settled = true;
      fn(arg);
    };
    xhr.open("POST", buildUploadUrl(item), true);
    xhr.setRequestHeader("Content-Type", item.type || "application/octet-stream");
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable) onProgress(ev.loaded, ev.total);
    };
    xhr.onload = () => {
      let data = null;
      try { data = JSON.parse(xhr.responseText || "null"); } catch (e) {}
      if (xhr.status >= 200 && xhr.status < 300) {
        finish(onDone, data || { ok: true, status: "uploaded" });
        return;
      }
      const msg = (data && typeof data.detail === "string" && data.detail)
        || (data && data.detail && data.detail.message)
        || xhr.statusText
        || tr("上傳失敗（{status}）", { status: xhr.status });
      finish(onError, { message: msg, status: xhr.status });
    };
    xhr.onerror = () => finish(onError, { message: tr("網路連線中斷，請重試。") });
    xhr.onabort = () => finish(onError, { aborted: true });
    xhr.send(item.file);
    return () => {
      try { xhr.abort(); } catch (e) {}
    };
  }

  async function readEntryRecursive(entry, out) {
    if (!entry) return;
    if (entry.isFile) {
      await new Promise((resolve) => {
        entry.file((file) => { out.push(file); resolve(); }, () => resolve());
      });
      return;
    }
    if (entry.isDirectory) {
      const reader = entry.createReader();
      await new Promise((resolve) => {
        const readBatch = () => {
          reader.readEntries(async (entries) => {
            if (!entries || !entries.length) {
              resolve();
              return;
            }
            for (const child of entries) {
              await readEntryRecursive(child, out);
            }
            readBatch();
          }, () => resolve());
        };
        readBatch();
      });
    }
  }

  async function extractDroppedFiles(dataTransfer) {
    if (!dataTransfer) return [];
    const items = dataTransfer.items;
    if (items && items.length && typeof items[0].webkitGetAsEntry === "function") {
      const entries = [];
      for (const item of Array.from(items)) {
        if (item.kind !== "file") continue;
        const entry = item.webkitGetAsEntry();
        if (entry) entries.push(entry);
      }
      if (entries.length) {
        const out = [];
        for (const entry of entries) {
          await readEntryRecursive(entry, out);
        }
        return out;
      }
    }
    return dataTransfer.files ? Array.from(dataTransfer.files) : [];
  }

  window.V2UploadUtils = {
    IGNORED_NAMES,
    fileExt,
    isIgnoredJunkFile,
    isSupportedFile,
    isImageExt,
    filterCandidateFiles,
    buildUploadUrl,
    summarizeQueue,
    createQueueController,
  };

  if (typeof React === "undefined" || !html) return;

  function formatExts(list) {
    return (list || []).map(e => e.replace(/^\./, "").toUpperCase()).join(" / ");
  }

  function hasExternalFiles(dt) {
    if (!dt) return false;
    const types = Array.from(dt.types || []);
    return types.includes("Files") && !types.includes("application/x-lis-ref");
  }

  function insideSearchBar(target) {
    return Boolean(target && typeof target.closest === "function" && target.closest(".v2-search-wrap"));
  }

  function dispatchMediaRefresh() {
    window.dispatchEvent(new CustomEvent("media-restored", { detail: new Set() }));
  }

  function UploadModal({
    open, onClose, config, albums, initialAlbumId,
    onUpdateConfig, onEnqueueFiles, folderSupported,
  }) {
    const dialogRef = useRef(null);
    const fileInputRef = useRef(null);
    const folderInputRef = useRef(null);
    const [dragOver, setDragOver] = useState(false);
    const [dirId, setDirId] = useState("");
    const [albumId, setAlbumId] = useState("");

    useEffect(() => {
      if (!open) return;
      setDragOver(false);
      setDirId(config && config.default_directory_id != null ? String(config.default_directory_id) : "");
      setAlbumId(initialAlbumId != null ? String(initialAlbumId) : "");
    }, [open, initialAlbumId]); // eslint-disable-line

    useDialogFocus({
      open,
      containerRef: dialogRef,
      onClose,
      trapFocusIn: true,
      lockScroll: true,
      initialSelector: ".v2-upload-pick-primary",
    });

    if (!open) return null;

    const manualAlbums = (albums || []).filter(a => !a.smart);
    const dirs = (config && config.directories) || [];
    const organizeByDate = config ? Boolean(config.organize_by_date) : true;
    const skipDuplicates = config ? Boolean(config.skip_duplicates) : true;
    const imgExts = (config && config.image_exts) || DEFAULT_IMAGE_EXTS;
    const vidExts = (config && config.videos_enabled && config.video_exts) ? config.video_exts : [];
    const acceptAttr = [...imgExts, ...vidExts].join(",");
    const builtinId = config && config.builtin_dir_id;
    const otherDirs = dirs.filter(d => d.id !== builtinId);

    const pickOptions = () => ({
      directoryId: dirId ? Number(dirId) : (builtinId ?? null),
      useBuiltin: !dirId && builtinId == null,
      collectionId: albumId ? Number(albumId) : null,
      organizeByDate,
      skipDuplicates,
    });

    const handleFiles = (rawList) => {
      if (!rawList || !rawList.length) return;
      onEnqueueFiles(Array.from(rawList), pickOptions());
      onClose();
    };

    return html`
      <div class="v2-upload-backdrop" role="presentation" onClick=${(e) => { if (e.target === e.currentTarget) onClose(); }}>
        <div ref=${dialogRef} class="v2-upload-modal" role="dialog" aria-modal="true" aria-labelledby="v2-upload-title">
          <div class="v2-upload-modal-head">
            <div class="v2-upload-modal-title-wrap">
              <${Icon} name="upload" size=${18} />
              <h2 id="v2-upload-title">${tr("上傳媒體")}</h2>
            </div>
            <button type="button" class="v2-icon-x" aria-label=${tr("關閉")} title=${tr("關閉")} onClick=${onClose}>
              <${Icon} name="close" size=${16} />
            </button>
          </div>

          <div class=${"v2-upload-dropzone" + (dragOver ? " is-drag" : "")}
               onDragOver=${(e) => { if (hasExternalFiles(e.dataTransfer)) { e.preventDefault(); e.stopPropagation(); setDragOver(true); } }}
               onDragLeave=${(e) => { if (!e.currentTarget.contains(e.relatedTarget)) setDragOver(false); }}
               onDrop=${async (e) => {
                 if (!hasExternalFiles(e.dataTransfer)) return;
                 e.preventDefault(); e.stopPropagation(); setDragOver(false);
                 const files = await extractDroppedFiles(e.dataTransfer);
                 handleFiles(files);
               }}>
            <span class="v2-upload-drop-ico"><${Icon} name="upload" size=${26} /></span>
            <strong>${dragOver ? tr("放開即可開始上傳") : tr("拖放照片或影片到這裡")}</strong>
            <p>${tr("檔案只會儲存到這台電腦的本機資料夾，不會上傳至外部伺服器。")}</p>
            <div class="v2-upload-drop-acts">
              <button type="button" class="btn-primary v2-upload-pick-primary"
                      onClick=${() => fileInputRef.current && fileInputRef.current.click()}>
                ${tr("選擇照片或影片")}
              </button>
              ${folderSupported ? html`
                <button type="button" class="btn-secondary"
                        onClick=${() => folderInputRef.current && folderInputRef.current.click()}>
                  ${tr("選擇資料夾")}
                </button>` : null}
            </div>
            <input ref=${fileInputRef} type="file" multiple accept=${acceptAttr} hidden
                   onChange=${(e) => { const list = e.target.files ? Array.from(e.target.files) : []; e.target.value = ""; handleFiles(list); }} />
            ${folderSupported ? html`
              <input ref=${folderInputRef} type="file" multiple webkitdirectory="" directory="" hidden
                     onChange=${(e) => { const list = e.target.files ? Array.from(e.target.files) : []; e.target.value = ""; handleFiles(list); }} />` : null}
            <div class="v2-upload-formats">
              <span>${tr("圖片：{exts}", { exts: formatExts(imgExts) })}</span>
              ${vidExts.length ? html`<span> · ${tr("影片：{exts}", { exts: formatExts(vidExts) })}</span>` : null}
              ${config && config.free_bytes != null ? html`
                <span class="v2-upload-space"> · ${tr("剩餘空間 {size}", { size: fmtBytes(config.free_bytes) })}</span>` : null}
            </div>
          </div>

          <div class="v2-upload-options">
            <label class="v2-upload-field">
              <span>${tr("儲存資料夾")}</span>
              <select value=${dirId} onChange=${(e) => setDirId(e.target.value)}>
                <option value="">${tr("內建上傳資料夾（data/uploads）")}</option>
                ${otherDirs.map(d => html`<option key=${d.id} value=${String(d.id)}>${d.path}</option>`)}
              </select>
            </label>
            <label class="v2-upload-field">
              <span>${tr("加入相簿")}</span>
              <select value=${albumId} onChange=${(e) => setAlbumId(e.target.value)}>
                <option value="">${tr("不加入相簿")}</option>
                ${manualAlbums.map(a => html`<option key=${a.id} value=${String(a.id)}>${a.name}</option>`)}
              </select>
            </label>
            <label class="v2-upload-check">
              <input type="checkbox" checked=${organizeByDate}
                     onChange=${(e) => onUpdateConfig({ organize_by_date: e.target.checked })} />
              <span>${tr("依日期建立子資料夾（YYYY/MM）")}</span>
            </label>
            <label class="v2-upload-check">
              <input type="checkbox" checked=${skipDuplicates}
                     onChange=${(e) => onUpdateConfig({ skip_duplicates: e.target.checked })} />
              <span>${tr("略過圖庫中已存在的重複檔案")}</span>
            </label>
          </div>
        </div>
      </div>`;
  }

  function UploadDrawer({
    items, summary, open, collapsed, onToggleCollapse, onClose,
    onCancelItem, onCancelAll, onRetryItem, onRetryFailed, onClearFinished,
    scanState, onGoJobs,
  }) {
    if (!open || !items.length) return null;

    let headTitle = "";
    let headTone = "";
    if (summary.active > 0) {
      headTitle = tr("正在上傳 {done}/{total}（{pct}%）", {
        done: summary.done, total: summary.total, pct: summary.pct,
      });
      headTone = "is-active";
    } else if (summary.failed > 0) {
      headTitle = tr("上傳完成：{ok} 個成功、{failed} 個失敗", {
        ok: summary.uploaded + summary.duplicate, failed: summary.failed,
      });
      headTone = "is-warn";
    } else if (summary.uploaded === 0 && summary.duplicate > 0) {
      headTitle = tr("已略過 {n} 個重複檔案", { n: summary.duplicate });
      headTone = "is-ok";
    } else if (summary.uploaded > 0 && summary.duplicate > 0) {
      headTitle = tr("已上傳 {n} 個檔案（略過 {dup} 個重複）", { n: summary.uploaded, dup: summary.duplicate });
      headTone = "is-ok";
    } else if (summary.uploaded > 0) {
      headTitle = tr("已上傳 {n} 個檔案", { n: summary.uploaded });
      headTone = "is-ok";
    } else {
      headTitle = tr("已取消上傳");
    }

    const statusText = (it) => {
      if (it.status === "queued") return tr("排隊中");
      if (it.status === "uploading") return tr("上傳中 {pct}%", { pct: it.progress || 0 });
      if (it.status === "uploaded") return tr("已完成");
      if (it.status === "duplicate") return tr("已存在（略過）");
      if (it.status === "cancelled") return tr("已取消");
      return it.error || tr("失敗");
    };

    const showBar = summary.active > 0 || (scanState && (scanState.status === "running" || scanState.status === "queued"));

    return html`
      <aside class=${"v2-upload-drawer " + headTone + (collapsed ? " is-collapsed" : "")} aria-label=${tr("上傳進度")}>
        <div class="v2-upload-drawer-head">
          <button type="button" class="v2-upload-drawer-title" onClick=${onToggleCollapse}
                  aria-expanded=${!collapsed}>
            <span class="v2-upload-drawer-dot" aria-hidden="true"></span>
            <span class="v2-upload-drawer-text">${headTitle}</span>
          </button>
          <div class="v2-upload-drawer-acts">
            ${summary.failed > 0 && summary.active === 0 ? html`
              <button type="button" class="v2-upload-link" onClick=${onRetryFailed}>${tr("全部重試")}</button>` : null}
            ${summary.active > 0 ? html`
              <button type="button" class="v2-upload-link danger" onClick=${onCancelAll}>${tr("全部取消")}</button>` : null}
            <button type="button" class="v2-upload-icon-btn" onClick=${onToggleCollapse}
                    aria-label=${collapsed ? tr("展開上傳清單") : tr("收合上傳清單")}
                    title=${collapsed ? tr("展開上傳清單") : tr("收合上傳清單")}>
              <${Icon} name=${collapsed ? "chevronLeft" : "chevronDown"} size=${14}
                       style=${collapsed ? { transform: "rotate(90deg)" } : undefined} />
            </button>
            ${summary.active === 0 ? html`
              <button type="button" class="v2-upload-icon-btn" onClick=${onClose}
                      aria-label=${tr("關閉")} title=${tr("關閉")}>
                <${Icon} name="close" size=${14} />
              </button>` : null}
          </div>
        </div>
        ${showBar ? html`
          <div class="v2-upload-overall-bar">
            <div class=${summary.active > 0 ? "run" : "scan"}
                 style=${{ width: `${summary.active > 0 ? summary.pct : 100}%` }}></div>
          </div>` : null}

        ${!collapsed && scanState && scanState.status !== "idle" ? html`
          <div class=${"v2-upload-scan-bar is-" + scanState.status}>
            <span class="grow">
              ${scanState.status === "paused" ? tr("檔案已儲存，背景掃描已暫停")
                : scanState.status === "done" ? tr("索引完成，圖庫已更新")
                : scanState.status === "error" ? tr("索引啟動失敗，請到背景處理查看")
                : tr("正在建立縮圖與搜尋索引…")}
            </span>
            ${onGoJobs && (scanState.status === "running" || scanState.status === "queued" || scanState.status === "paused" || scanState.status === "error") ? html`
              <button type="button" class="v2-upload-link" onClick=${onGoJobs}>
                ${scanState.status === "paused" ? tr("前往設定") : tr("查看任務")}
              </button>` : null}
          </div>` : null}

        ${!collapsed ? html`
          <div class="v2-upload-list">
            ${items.map(it => html`
              <div class=${"v2-upload-item is-" + it.status} key=${it.id}>
                <div class="v2-upload-thumb">
                  ${it.previewUrl ? html`<img src=${it.previewUrl} alt="" />`
                    : html`<${Icon} name=${/\.(mp4|mov|mkv|webm|avi|m4v|wmv|ts|flv)$/i.test(it.name) ? "play" : "image"} size=${15} />`}
                </div>
                <div class="v2-upload-item-body">
                  <div class="v2-upload-item-top">
                    <span class="v2-upload-item-name" title=${it.name}>${it.name}</span>
                    <span class="v2-upload-item-size">${fmtBytes(it.size)}</span>
                  </div>
                  <div class="v2-upload-item-meta">
                    <span class="v2-upload-item-status" title=${statusText(it)}>${statusText(it)}</span>
                  </div>
                  ${it.status === "uploading" ? html`
                    <div class="v2-upload-item-bar"><div style=${{ width: `${it.progress || 0}%` }}></div></div>` : null}
                </div>
                <div class="v2-upload-item-act">
                  ${it.status === "queued" || it.status === "uploading" ? html`
                    <button type="button" class="v2-upload-icon-btn" title=${tr("取消")} aria-label=${tr("取消")}
                            onClick=${() => onCancelItem(it.id)}>
                      <${Icon} name="close" size=${13} />
                    </button>`
                    : it.status === "failed" || it.status === "cancelled" ? html`
                    <button type="button" class="v2-upload-icon-btn" title=${tr("重試")} aria-label=${tr("重試")}
                            onClick=${() => onRetryItem(it.id)}>
                      <${Icon} name="refresh" size=${13} />
                    </button>`
                    : null}
                </div>
              </div>`)}
          </div>
          ${summary.active === 0 && items.length > 0 ? html`
            <div class="v2-upload-drawer-foot">
              <button type="button" class="v2-upload-link" onClick=${onClearFinished}>${tr("清除紀錄")}</button>
            </div>` : null}
        ` : null}
      </aside>`;
  }

  window.V2UploadHost = function V2UploadHost({
    enabled, modalOpen, initialAlbumId, activeAlbum, albums, toast, onCloseModal, onGoJobs,
  }) {
    const [config, setConfig] = useState(null);
    const [items, setItems] = useState([]);
    const [drawerOpen, setDrawerOpen] = useState(false);
    const [collapsed, setCollapsed] = useState(false);
    const [globalDrag, setGlobalDrag] = useState(false);
    const [scanState, setScanState] = useState({ status: "idle", jobId: null });
    const dragDepthRef = useRef(0);
    const previewUrlsRef = useRef(new Set());
    const configRef = useRef(null);
    configRef.current = config;
    const scanPollRef = useRef(null);
    const aliveRef = useRef(true);
    const toastRef = useRef(toast);
    toastRef.current = toast;

    const folderSupported = useMemo(() => {
      if (typeof document === "undefined") return false;
      const el = document.createElement("input");
      return "webkitdirectory" in el || "directory" in el;
    }, []);

    const stopScanPoll = useCallback(() => {
      if (scanPollRef.current) {
        clearTimeout(scanPollRef.current);
        scanPollRef.current = null;
      }
    }, []);

    const loadConfig = useCallback(async () => {
      if (!enabled) return null;
      try {
        const data = await api("/api/uploads/config");
        if (aliveRef.current) setConfig(data);
        return data;
      } catch (e) {
        return null;
      }
    }, [enabled]);

    useEffect(() => {
      if (enabled) loadConfig();
    }, [enabled, loadConfig]);

    useEffect(() => {
      if (modalOpen) loadConfig();
    }, [modalOpen, loadConfig]);

    const pollScanJob = useCallback((jobId) => {
      stopScanPoll();
      const tick = async () => {
        if (!aliveRef.current) return;
        try {
          const rows = await api("/api/jobs?limit=20");
          const job = rows.find(j => j.id === jobId) || rows.find(j => j.kind === "scan_index");
          if (!job) {
            setScanState({ status: "done", jobId });
            dispatchMediaRefresh();
            return;
          }
          if (job.state === "queued" || job.state === "running") {
            setScanState({ status: job.paused ? "paused" : job.state, jobId: job.id });
            scanPollRef.current = setTimeout(tick, document.hidden ? 4000 : 1500);
            return;
          }
          if (job.state === "done") {
            setScanState({ status: "done", jobId: job.id });
            dispatchMediaRefresh();
            toastRef.current && toastRef.current(tr("上傳索引完成，圖庫已更新"));
            return;
          }
          setScanState({ status: "error", jobId: job.id });
        } catch (e) {
          scanPollRef.current = setTimeout(tick, 3000);
        }
      };
      scanPollRef.current = setTimeout(tick, 900);
    }, [stopScanPoll]);

    const controllerRef = useRef(null);
    if (!controllerRef.current) {
      controllerRef.current = createQueueController({
        transport: xhrTransport,
        onChange: (next) => { if (aliveRef.current) setItems(next); },
        onUnauthorized: () => window.dispatchEvent(new Event("unauthorized")),
        onComplete: async ({ needsScan, needsRefresh }) => {
          if (needsRefresh) dispatchMediaRefresh();
          if (!needsScan) return;
          try {
            const res = await post("/api/uploads/complete");
            if (!aliveRef.current) return;
            if (res && res.lane_paused) {
              setScanState({ status: "paused", jobId: res.job_id || null });
            } else if (res && res.job_id != null) {
              setScanState({ status: "queued", jobId: res.job_id });
              pollScanJob(res.job_id);
            } else {
              dispatchMediaRefresh();
            }
          } catch (err) {
            if (aliveRef.current) {
              setScanState({ status: "error", jobId: null });
              toastRef.current && toastRef.current(err.message);
            }
          }
        },
      });
    }

    useEffect(() => {
      aliveRef.current = true;
      return () => {
        aliveRef.current = false;
        stopScanPoll();
        for (const url of previewUrlsRef.current) {
          try { URL.revokeObjectURL(url); } catch (e) {}
        }
        previewUrlsRef.current.clear();
      };
    }, [stopScanPoll]);

    const summary = useMemo(() => summarizeQueue(items), [items]);

    useEffect(() => {
      if (!summary.active) return undefined;
      const warn = (e) => {
        e.preventDefault();
        e.returnValue = "";
      };
      window.addEventListener("beforeunload", warn);
      return () => window.removeEventListener("beforeunload", warn);
    }, [summary.active]);

    const updateConfig = useCallback(async (patch) => {
      try {
        const updated = await put("/api/uploads/config", patch);
        if (aliveRef.current) setConfig(updated);
      } catch (err) {
        toastRef.current && toastRef.current(err.message);
      }
    }, []);

    const makePreview = useCallback((file) => {
      if (previewUrlsRef.current.size >= MAX_PREVIEWS) return null;
      if (!isImageExt(file.name, configRef.current) && !(file.type || "").startsWith("image/")) return null;
      try {
        const url = URL.createObjectURL(file);
        previewUrlsRef.current.add(url);
        return url;
      } catch (e) {
        return null;
      }
    }, []);

    const revokePreview = useCallback((url) => {
      if (!url) return;
      previewUrlsRef.current.delete(url);
      try { URL.revokeObjectURL(url); } catch (e) {}
    }, []);

    const enqueueFiles = useCallback((rawFiles, opts = {}) => {
      const cfg = configRef.current;
      const { accepted, unsupported } = filterCandidateFiles(rawFiles, cfg);
      if (unsupported > 0) {
        toastRef.current && toastRef.current(
          tr("已略過 {n} 個不支援的檔案", { n: unsupported }),
        );
      }
      if (!accepted.length) {
        if (unsupported === 0 && rawFiles && rawFiles.length) {
          toastRef.current && toastRef.current(tr("沒有可上傳的媒體檔案"));
        }
        return;
      }
      setScanState(prev => (prev.status === "done" || prev.status === "error" ? { status: "idle", jobId: null } : prev));
      setDrawerOpen(true);
      setCollapsed(false);
      controllerRef.current.enqueue(accepted, {
        ...opts,
        previewFor: makePreview,
      });
    }, [makePreview]);

    // Global drag-and-drop overlay: yields to search bar (drag-to-search-by-image)
    // and ignores internal drags (application/x-lis-ref).
    useEffect(() => {
      if (!enabled || modalOpen) {
        dragDepthRef.current = 0;
        setGlobalDrag(false);
        return undefined;
      }
      const onDragEnter = (e) => {
        if (!hasExternalFiles(e.dataTransfer) || insideSearchBar(e.target)) {
          setGlobalDrag(false);
          return;
        }
        dragDepthRef.current += 1;
        setGlobalDrag(true);
      };
      const onDragOver = (e) => {
        if (!hasExternalFiles(e.dataTransfer)) return;
        if (insideSearchBar(e.target)) {
          setGlobalDrag(false);
          return;
        }
        e.preventDefault();
        if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
        setGlobalDrag(true);
      };
      const onDragLeave = (e) => {
        if (e.relatedTarget == null) {
          dragDepthRef.current = 0;
          setGlobalDrag(false);
          return;
        }
        dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
        if (dragDepthRef.current === 0) setGlobalDrag(false);
      };
      const onDrop = async (e) => {
        dragDepthRef.current = 0;
        setGlobalDrag(false);
        if (!hasExternalFiles(e.dataTransfer) || insideSearchBar(e.target)) return;
        e.preventDefault();
        const files = await extractDroppedFiles(e.dataTransfer);
        const cfg = configRef.current;
        const targetAlbumId = activeAlbum && !activeAlbum.smart ? activeAlbum.id : null;
        enqueueFiles(files, {
          directoryId: cfg && cfg.default_directory_id != null ? cfg.default_directory_id : null,
          collectionId: targetAlbumId,
          organizeByDate: cfg ? Boolean(cfg.organize_by_date) : true,
          skipDuplicates: cfg ? Boolean(cfg.skip_duplicates) : true,
        });
      };
      const resetDrag = () => { dragDepthRef.current = 0; setGlobalDrag(false); };
      window.addEventListener("dragenter", onDragEnter);
      window.addEventListener("dragover", onDragOver);
      window.addEventListener("dragleave", onDragLeave);
      window.addEventListener("drop", onDrop);
      window.addEventListener("dragend", resetDrag);
      return () => {
        window.removeEventListener("dragenter", onDragEnter);
        window.removeEventListener("dragover", onDragOver);
        window.removeEventListener("dragleave", onDragLeave);
        window.removeEventListener("drop", onDrop);
        window.removeEventListener("dragend", resetDrag);
      };
    }, [enabled, modalOpen, activeAlbum, enqueueFiles]);

    if (!enabled) return null;

    const targetAlbum = activeAlbum && !activeAlbum.smart ? activeAlbum : null;

    return html`
      <${React.Fragment}>
        ${globalDrag ? html`
          <div class="v2-drop-overlay" aria-hidden="true">
            <div class="v2-drop-overlay-card">
              <span class="v2-drop-overlay-ico"><${Icon} name="upload" size=${32} /></span>
              <strong>${targetAlbum
                ? tr("放開以上傳媒體並加入「{name}」", { name: targetAlbum.name })
                : tr("放開以上傳媒體到圖庫")}</strong>
              <span>${tr("若要以圖搜圖，請拖曳至上方搜尋框")}</span>
            </div>
          </div>` : null}
        <${UploadModal}
          open=${modalOpen}
          onClose=${onCloseModal}
          config=${config}
          albums=${albums}
          initialAlbumId=${initialAlbumId}
          onUpdateConfig=${updateConfig}
          onEnqueueFiles=${enqueueFiles}
          folderSupported=${folderSupported} />
        <${UploadDrawer}
          items=${items}
          summary=${summary}
          open=${drawerOpen}
          collapsed=${collapsed}
          onToggleCollapse=${() => setCollapsed(v => !v)}
          onClose=${() => {
            controllerRef.current.clearFinished(revokePreview);
            setDrawerOpen(false);
            setScanState({ status: "idle", jobId: null });
          }}
          onCancelItem=${(id) => controllerRef.current.cancel(id)}
          onCancelAll=${() => controllerRef.current.cancelAll()}
          onRetryItem=${(id) => controllerRef.current.retry(id)}
          onRetryFailed=${() => controllerRef.current.retryAllFailed()}
          onClearFinished=${() => {
            controllerRef.current.clearFinished(revokePreview);
            if (!controllerRef.current.getItems().length) {
              setDrawerOpen(false);
              setScanState({ status: "idle", jobId: null });
            }
          }}
          scanState=${scanState}
          onGoJobs=${onGoJobs} />
      <//>`;
  };
})();
