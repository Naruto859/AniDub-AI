"""Drive Colab through Boss's logged-in Chrome (CDP on 9222)."""

import asyncio
import json
import sys
import time

sys.path.insert(0, "/root/AniDub-AI/scripts")
from cdp_novnc import _send, click, js_in, tabs  # noqa: E402


def find_pos(tab_id, label, exact=True):
    expr = r"""(() => {
      const want = %s; const exact = %s; const hits = [];
      function walk(root, d) {
        if (!root || d > 14) return;
        for (const el of root.querySelectorAll('*')) {
          const t = (el.innerText || '').trim();
          const ok = exact ? t === want : t.toLowerCase().includes(want.toLowerCase());
          if (ok) hits.push(el);
          if (el.shadowRoot) walk(el.shadowRoot, d + 1);
        }
      }
      walk(document, 0);
      if (!hits.length) return 'none';
      const el = hits[hits.length - 1];
      const r = el.getBoundingClientRect();
      return JSON.stringify({x: r.x + r.width / 2, y: r.y + r.height / 2, w: r.width, h: r.height});
    })()""" % (json.dumps(label), "true" if exact else "false")
    return js_in(tab_id, expr)


def menu_click(tab_id, label, exact=True, pause=2.0):
    pos = find_pos(tab_id, label, exact)
    if pos == "none":
        return False
    p = json.loads(pos)
    click(tab_id, p["x"], p["y"])
    time.sleep(pause)
    return True


def set_file_input(tab_id, path):
    """Attach a local file to Colab's hidden upload input via CDP."""
    tab = [t for t in tabs() if t["id"] == tab_id][0]
    loop = asyncio.new_event_loop()
    doc = loop.run_until_complete(_send(tab["webSocketDebuggerUrl"], [
        ("DOM.enable", {}),
        ("DOM.getDocument", {"depth": -1, "pierce": True}),
    ]))
    root_id = doc[-1]["result"]["root"]["nodeId"]
    found = loop.run_until_complete(_send(tab["webSocketDebuggerUrl"], [
        ("DOM.querySelectorAll", {"nodeId": root_id, "selector": "input[type=file]"}),
    ]))
    ids = found[-1]["result"]["nodeIds"]
    if not ids:
        return "no-input"
    res = loop.run_until_complete(_send(tab["webSocketDebuggerUrl"], [
        ("DOM.setFileInputFiles", {"nodeId": ids[0], "files": [path]}),
    ]))
    return json.dumps(res[-1].get("result", res[-1].get("error", {})))


if __name__ == "__main__":
    tab_id = sys.argv[1]
    action = sys.argv[2]
    if action == "text":
        print(js_in(tab_id, "document.body.innerText.slice(0, 1500)"))
    elif action == "pos":
        print(find_pos(tab_id, sys.argv[3], sys.argv[4:] != ["loose"]))
    elif action == "click":
        print(menu_click(tab_id, sys.argv[3], sys.argv[4:] != ["loose"]))
    elif action == "upload":
        print(set_file_input(tab_id, sys.argv[3]))
