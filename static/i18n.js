/* 介面語言(與 app/i18n.py 同一套規則)。
   原文(繁體中文)就是 key:tr("目前 {n} 個條件", { n })。
   叫 tr 不叫 t:這份程式到處用 t 當區域變數(tabs.map(t => …)),會把 t() 遮住。沒翻到的字串顯示原文。
   字典由伺服器依 lis_lang cookie / Accept-Language 決定,在這支檔之前以
   <script src="/i18n/<lang>.js"> 同步載入,設定 window.LIS_LANG / LIS_MESSAGES /
   LIS_LANGUAGES;換語言就寫 cookie 再重新載入整頁 —— 模組層級的常數(選單、
   分頁名稱)在載入時就翻好了,不必每個都改成函式。
   字典的值也可以是 { one, other }(CLDR 複數類別,依 params.n 選)。 */
(() => {
  const SOURCE = "zh-Hant";
  const lang = window.LIS_LANG || SOURCE;
  const messages = window.LIS_MESSAGES || {};
  let plural = null;
  try { plural = new Intl.PluralRules(lang); } catch (e) {}

  const fill = (text, params) => !params ? text
    : text.replace(/\{(\w+)\}/g, (m, k) => (Object.prototype.hasOwnProperty.call(params, k) && params[k] != null ? String(params[k]) : m));

  window.tr = function tr(source, params) {
    let text = messages[source];
    if (text == null || text === "") text = source;
    if (typeof text === "object") {
      const n = Number(String(params && params.n != null ? params.n : 0).replace(/,/g, ""));
      text = (plural && text[plural.select(n)]) || text.other || source;
    }
    return fill(text, params);
  };

  window.i18n = {
    SOURCE,
    lang,
    languages: window.LIS_LANGUAGES || [{ code: SOURCE, name: "繁體中文" }],
    // 換語言:寫 cookie(伺服器協商與 API 訊息都看它)後整頁重新載入。
    setLang(code) {
      document.cookie = `lis_lang=${encodeURIComponent(code)}; path=/; max-age=${60 * 60 * 24 * 365 * 5}; samesite=lax`;
      window.location.reload();
    },
    // 數字、日期照介面語言排版(不是瀏覽器的預設地區)。
    num(n, opts) { return n == null ? "" : Number(n).toLocaleString(lang, opts); },
    date(d, opts) { return new Date(d).toLocaleString(lang, opts); },
  };
})();
