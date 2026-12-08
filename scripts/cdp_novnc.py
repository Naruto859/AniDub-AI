"""Minimal CDP client for the chrome-novnc profile (Boss's logged-in Chrome)."""

import asyncio
import json
import urllib.request

import websockets

BASE = "http://127.0.0.1:9222"


def new_tab(url):
    req = urllib.request.Request("%s/json/new?%s" % (BASE, url), method="PUT")
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)


def tabs():
    with urllib.request.urlopen("%s/json/list" % BASE, timeout=20) as r:
        return json.load(r)


async def _eval(ws_url, expr, timeout=30):
    async with websockets.connect(ws_url, max_size=20 * 1024 * 1024) as ws:
        await ws.send(json.dumps({"id": 1, "method": "Runtime.evaluate",
                                  "params": {"expression": expr, "awaitPromise": True,
                                             "returnByValue": True, "timeout": timeout * 1000}}))
        while True:
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=timeout + 10))
            if msg.get("id") == 1:
                res = msg.get("result", {}).get("result", {})
                return res.get("value", res)


def js_in(tab_id, expr, timeout=30):
    tab = [t for t in tabs() if t["id"] == tab_id][0]
    return asyncio.new_event_loop().run_until_complete(_eval(tab["webSocketDebuggerUrl"], expr, timeout))


async def _send(ws_url, calls):
    out = []
    async with websockets.connect(ws_url, max_size=20 * 1024 * 1024) as ws:
        for i, (method, params) in enumerate(calls, start=1):
            await ws.send(json.dumps({"id": i, "method": method, "params": params}))
        for _ in calls:
            while True:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=60))
                if msg.get("id"):
                    out.append(msg)
                    break
    return out


def click(tab_id, x, y, settle=0.12):
    """Real trusted mouse click through CDP (Colab ignores synthetic .click())."""
    import time

    tab = [t for t in tabs() if t["id"] == tab_id][0]
    base = {"x": x, "y": y, "button": "left", "clickCount": 1}
    calls = [("Input.dispatchMouseEvent", dict(base, type="mouseMoved")),
             ("Input.dispatchMouseEvent", dict(base, type="mousePressed")),
             ("Input.dispatchMouseEvent", dict(base, type="mouseReleased"))]
    asyncio.new_event_loop().run_until_complete(_send(tab["webSocketDebuggerUrl"], calls))
    time.sleep(settle)


def type_text(tab_id, text):
    tab = [t for t in tabs() if t["id"] == tab_id][0]
    asyncio.new_event_loop().run_until_complete(
        _send(tab["webSocketDebuggerUrl"], [("Input.insertText", {"text": text})]))

