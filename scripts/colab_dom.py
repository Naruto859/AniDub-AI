"""Helpers to click and read inside Colab's shadow DOM via CDP."""

CLICK_BY_TEXT = r"""
(() => {
  const wanted = %s;
  const hits = [];
  function walk(root, depth) {
    if (!root || depth > 12) return;
    for (const el of root.querySelectorAll('*')) {
      const label = (el.innerText || el.getAttribute('aria-label') || '').trim();
      if (label && label.toLowerCase() === wanted) hits.push(el);
      if (el.shadowRoot) walk(el.shadowRoot, depth + 1);
    }
  }
  walk(document, 0);
  if (!hits.length) return JSON.stringify({ok: false, count: 0});
  const el = hits[0];
  el.scrollIntoView({block: 'center'});
  el.click();
  return JSON.stringify({ok: true, count: hits.length, tag: el.tagName,
                         text: (el.innerText || '').slice(0, 60)});
})()
"""

READ_STATE = r"""
(() => {
  const texts = [];
  function walk(root, depth) {
    if (!root || depth > 12) return;
    for (const el of root.querySelectorAll('*')) {
      if (el.shadowRoot) walk(el.shadowRoot, depth + 1);
    }
    if (root.host) texts.push((root.host.innerText || '').trim());
  }
  const body = document.body.innerText || '';
  const bar = document.querySelector('colab-status-bar');
  return JSON.stringify({
    url: location.href,
    title: document.title,
    connected: /Connected|Reconnect/.test(body),
    ramLine: (body.match(/(RAM|Disk)[^\n]{0,40}/g) || []).slice(0, 4),
    tail: body.slice(-200),
    statusBar: bar && bar.shadowRoot ? (bar.shadowRoot.textContent || '').slice(0, 200) : null,
  });
})()
"""
