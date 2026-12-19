// Runs before first paint as a classic script (the CSP allows only same-origin
// scripts, so this cannot be inline): apply a stored theme, the sidebar's
// collapsed state and the resolved language, so a remembered choice never
// flashes the other appearance.
(function () {
  var root = document.documentElement, theme = null, lang = null, rail = null;
  try {
    theme = localStorage.getItem('markitai.theme');
    lang = localStorage.getItem('markitai.lang');
    rail = localStorage.getItem('markitai.sidebar');
  } catch (error) { /* Defaults apply. */ }
  if (theme === 'light' || theme === 'dark') root.setAttribute('data-theme', theme);
  if (rail === 'collapsed') root.setAttribute('data-rail', '');
  if (lang !== 'en' && lang !== 'zh' && lang !== 'ja') {
    var first = String(navigator.language || '').toLowerCase();
    lang = first.indexOf('zh') === 0 ? 'zh' : first.indexOf('ja') === 0 ? 'ja' : 'en';
  }
  root.lang = lang === 'zh' ? 'zh-CN' : lang;
  // Start the modules for a direct visit alongside the application.
  function hint(name) {
    var preload = document.createElement('link');
    preload.rel = 'modulepreload';
    preload.href = '/ui/' + name + '.js';
    document.head.appendChild(preload);
  }
  if (lang !== 'en') hint('i18n-' + lang);
  var path = location.pathname.replace(/\/+$/, '');
  if (path === '/jobs' || /^\/settings(?:\/(?:appearance|access|models|config))?$/.test(path)) {
    hint(path === '/jobs' ? 'viewers' : 'settings');
    hint('shared-lazy');
  }
  if (lang === 'zh') document.title = '文档与网页转 Markdown · Markitai';
  if (lang === 'ja') document.title = '文書とウェブページを Markdown に · Markitai';
}());
