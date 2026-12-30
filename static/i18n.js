/* UI localization (mirrors app/i18n.py conventions).
   Source text (Traditional Chinese) is the key: tr("目前 {n} 個條件", { n }).
   Named tr instead of t because t is widely used as a local variable (tabs.map(t => ...)) and
   would shadow t(). Missing translations fall back to the source string.
   The server picks the dictionary from the lis_lang cookie / Accept-Language and loads
   <script src="/i18n/<lang>.js"> synchronously before this file, setting window.LIS_LANG /
   LIS_MESSAGES / LIS_LANGUAGES. Switching language sets the cookie and reloads so module-level
   constants (menus, tab labels) are translated at load time without turning every constant into a function.
   Dictionary values may also be { one, other } objects (CLDR plural categories selected by params.n). */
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
    // Switch language: persist cookie (used by server negotiation and API messages), then reload.
    setLang(code) {
      document.cookie = `lis_lang=${encodeURIComponent(code)}; path=/; max-age=${60 * 60 * 24 * 365 * 5}; samesite=lax`;
      window.location.reload();
    },
    // Format numbers and dates using the UI language rather than the browser default locale.
    num(n, opts) { return n == null ? "" : Number(n).toLocaleString(lang, opts); },
    date(d, opts) { return new Date(d).toLocaleString(lang, opts); },
  };
})();
