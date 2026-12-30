/* Persistent neutral skips in the album recommendation drawer. */
(function () {
  const html = htm.bind(React.createElement);
  const { useEffect, useState } = React;

  window.AlbumRecommendationSkips = function AlbumRecommendationSkips({ collectionId, revision, onChanged, toast }) {
    const [skips, setSkips] = useState({ items: [], total: 0 });
    const [loadedFor, setLoadedFor] = useState(null);
    const [busy, setBusy] = useState(false);

    useEffect(() => {
      if (!collectionId) {
        setSkips({ items: [], total: 0 });
        setLoadedFor(null);
        return;
      }
      let active = true;
      api(`/api/collections/${collectionId}/recommendation-skips`)
        .then((result) => {
          if (active) {
            setSkips(result);
            setLoadedFor(collectionId);
          }
        })
        .catch((error) => { if (active) toast(error.message); });
      return () => { active = false; };
    }, [collectionId, revision]);

    if (loadedFor !== collectionId || !skips.total) return null;

    const restore = async (item) => {
      if (busy) return;
      setBusy(true);
      const base = `/api/collections/${collectionId}/recommendation-skips`;
      try {
        if (item) {
          await post(`${base}/restore`, {
            items: [{ type: item.type, id: item.id, video_id: item.video_id }],
          });
        } else {
          await del(base);
        }
        const current = await api(base);
        setSkips(current);
        toast(item ? tr("已恢復這筆略過，推薦更新後會重新顯示") : tr("已恢復全部略過，推薦更新後會重新顯示"));
        if (onChanged) onChanged();
      } catch (error) {
        toast(error.message);
      } finally {
        setBusy(false);
      }
    };

    return html`<details class="album-skip-manager">
      <summary>${tr("已略過 {count} 筆", { count: skips.total })} <span>${tr("查看與恢復")}</span></summary>
      <p class="mutetext">${tr("略過只隱藏推薦，不會當成「不適合」。恢復後會重新產生推薦。")}</p>
      <div class="album-skip-list">
        ${skips.items.map((item) => html`<div class="album-skip-row" key=${`${item.type}:${item.id}`}>
          <span class="album-skip-name" title=${item.name || `${item.type} #${item.id}`}>
            ${item.name || `${item.type} #${item.id}`}
          </span>
          <span class="mutetext">${item.type === "video" ? tr("影片") : tr("照片")}</span>
          <button type="button" class="small" disabled=${busy} onClick=${() => restore(item)}>${tr("恢復")}</button>
        </div>`)}
      </div>
      ${skips.total > skips.items.length ? html`<p class="mutetext">${tr("目前顯示最近 {count} 筆。", { count: skips.items.length })}</p>` : null}
      <button type="button" class="small" disabled=${busy} onClick=${() => restore(null)}>
        ${tr("恢復全部 {count} 筆", { count: skips.total })}
      </button>
    </details>`;
  };
})();
