#!/usr/bin/env python3
"""Run one Colab cell reliably.

Colab scrolls inside an inner container, so a plain scrollIntoView() from the
page context leaves the cell off-screen and coordinate clicks land nowhere.
This helper asks the browser to scroll the node into view through the DOM
domain, then clicks the run button at its real viewport position.
"""
import asyncio
import json
import sys

import websockets


async def call(ws, counter, method, params=None):
    counter[0] += 1
    await ws.send(json.dumps({"id": counter[0], "method": method, "params": params or {}}))
    while True:
        msg = json.loads(await ws.recv())
        if msg.get("id") == counter[0]:
            return msg


async def run_cell(ws_url, cell_index):
    async with websockets.connect(ws_url, max_size=64 * 1024 * 1024) as ws:
        counter = [0]
        await call(ws, counter, "DOM.enable")
        await call(ws, counter, "Runtime.enable")
        expr = "document.querySelectorAll('.cell')[%d]" % cell_index
        ev = await call(ws, counter, "Runtime.evaluate",
                        {"expression": expr, "objectGroup": "colab", "returnByValue": False})
        object_id = ev["result"]["result"]["objectId"]
        node = await call(ws, counter, "DOM.requestNode", {"objectId": object_id})
        node_id = node["result"]["nodeId"]
        await call(ws, counter, "DOM.scrollIntoViewIfNeeded", {"nodeId": node_id})
        await asyncio.sleep(0.8)
        rect = await call(ws, counter, "Runtime.callFunctionOn",
                          {"objectId": object_id, "returnByValue": True,
                           "functionDeclaration": "function(){const r=this.getBoundingClientRect();"
                                                 "return JSON.stringify({x:r.x,y:r.y,w:r.width,h:r.height});}"})
        geo = json.loads(rect["result"]["result"]["value"])
        cx = geo["x"] + geo["w"] / 2
        cy = geo["y"] + min(24.0, geo["h"] / 2)
        await call(ws, counter, "Input.dispatchMouseEvent",
                   {"type": "mousePressed", "x": cx, "y": cy, "button": "left", "clickCount": 1})
        await call(ws, counter, "Input.dispatchMouseEvent",
                   {"type": "mouseReleased", "x": cx, "y": cy, "button": "left", "clickCount": 1})
        await asyncio.sleep(0.6)
        for key_type in ("rawKeyDown", "keyUp"):
            await call(ws, counter, "Input.dispatchKeyEvent",
                       {"type": key_type, "modifiers": 2, "key": "Enter", "code": "Enter",
                        "windowsVirtualKeyCode": 13, "nativeVirtualKeyCode": 13})
        return True


if __name__ == "__main__":
    ws_url = sys.argv[1]
    index = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    ok = asyncio.new_event_loop().run_until_complete(run_cell(ws_url, index))
    print("triggered" if ok else "failed")
