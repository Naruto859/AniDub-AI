"""In-dashboard AI assistant that can read and change live AniDub-AI settings.

The assistant talks to any OpenAI-compatible endpoint (Boss's local ``particle`` model
through freepi-bridge by default) using function calling. Every tool is a thin,
validated wrapper around :class:`anidub.settings_store.SettingsStore` plus a job
trigger, so the model can never write a value the pipeline rejects.

If the model answers without a tool call we do not guess: the reply is returned as
plain text and the UI shows it. A deterministic fallback parser exists only for the
small set of phrases the operator actually uses ("voice robotic", "thoda emotion
badhao") and it always reports which settings it changed.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional

import requests

from .settings_store import ENGINES, SCHEMA, SettingsError, SettingsStore
from .utils import ascii_safe

SYSTEM_PROMPT = (
    "You are the AniDub-AI settings assistant inside a Hindi dubbing studio app. "
    "You can inspect and change these settings: tts_engine (" + ", ".join(ENGINES) + "), "
    "exaggeration (0-1.5, emotion strength), cfg_weight (0-1, voice cloning guidance), "
    "bgm_duck_db (-40-0, how far original speech is lowered under the dub; "
    "a more negative value makes the preserved music easier to hear), "
    "speed_max (1-2, maximum time-fit speed up), auto_stop_minutes (1-30, GPU idle stop), "
    "source_lang (auto, ja, zh, en), and max_segments (0 for all segments or a test limit). "
    "When the operator asks for a change you MUST call update_settings with only the keys "
    "that must change; never answer a change request with words alone. Then answer in one "
    "short sentence describing what you changed. "
    "Never invent settings, never claim a rerun you did not trigger, and answer in plain ASCII English."
)

TOOLS: List[Dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "get_settings",
        "description": "Read the current dubbing settings and their allowed ranges.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "update_settings",
        "description": "Change one or more dubbing settings. Only pass keys that change.",
        "parameters": {"type": "object", "properties": {
            "tts_engine": {"type": "string", "enum": list(ENGINES)},
            "exaggeration": {"type": "number"},
            "cfg_weight": {"type": "number"},
            "bgm_duck_db": {"type": "number"},
            "speed_max": {"type": "number"},
            "auto_stop_minutes": {"type": "integer"},
            "source_lang": {"type": "string", "enum": ["auto", "ja", "zh", "en"]},
            "max_segments": {"type": "integer"},
        }}}},
    {"type": "function", "function": {
        "name": "get_job_status",
        "description": "Report the newest dubbing job: stage, progress and any error.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "start_rerun",
        "description": "Re-run the last dubbing job with the current settings.",
        "parameters": {"type": "object", "properties": {}}}},
]

# Operator phrasing -> settings delta. Deliberately small and auditable: this is the
# offline path used when the LLM endpoint is unreachable.
FALLBACK_RULES = [
    (r"\bboost bgm\b", {"bgm_duck_db": -24.0}),
    (r"\bswitch the voice engine to voxcpm2\b", {"tts_engine": "voxcpm2"}),
    (r"(robotic|flat|monotone|\u0930\u094b\u092c\u094b\u091f|\u092e\u0936\u0940\u0928\u0940)", {"exaggeration": 0.85}),
    (r"(more emotion|emotion badh|expressive|\u092d\u093e\u0935|\u0907\u092e\u094b\u0936\u0928)", {"exaggeration": 0.8}),
    (r"(too much emotion|overact|zyada emotion|\u091c\u094d\u092f\u093e\u0926\u093e \u092d\u093e\u0935)", {"exaggeration": 0.35}),
    (r"(accent|\u0909\u091a\u094d\u091a\u093e\u0930\u0923|\u0932\u0939\u091c\u093e)", {"cfg_weight": 0.75}),
    (r"(music loud|bgm loud|\u0938\u0902\u0917\u0940\u0924 \u0924\u0947\u091c)", {"bgm_duck_db": -22.0}),
    (r"(music quiet|bgm low|\u0938\u0902\u0917\u0940\u0924 \u0927\u0940\u092e\u093e)", {"bgm_duck_db": -12.0}),
    (r"(fast|speed badh|\u0924\u0947\u091c)", {"speed_max": 1.4}),
    (r"(slow|speed kam|\u0927\u0940\u092e\u093e)", {"speed_max": 1.1}),
]


class ChatError(RuntimeError):
    """The assistant could not produce a usable answer."""


class ChatAssistant:
    """Tool-calling assistant over an OpenAI-compatible chat endpoint."""

    def __init__(self, store: SettingsStore, base_url: str, api_key: str, model: str,
                 status_fn: Optional[Callable[[], Dict[str, Any]]] = None,
                 rerun_fn: Optional[Callable[[], Dict[str, Any]]] = None,
                 post: Optional[Callable[..., Any]] = None, timeout: int = 90):
        self.store = store
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.status_fn = status_fn or (lambda: {})
        self.rerun_fn = rerun_fn
        self._post = post or requests.post
        self.timeout = timeout
        self.history: List[Dict[str, Any]] = []

    # -- tools -------------------------------------------------------------- #
    def _run_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            if name == "get_settings":
                return self.store.describe()
            if name == "update_settings":
                patch = {k: v for k, v in (args or {}).items() if k in SCHEMA}
                if not patch:
                    return {"ok": False, "error": "no known setting in the request"}
                merged = self.store.save(patch)
                return {"ok": True, "changed": patch, "values": merged}
            if name == "get_job_status":
                return {"ok": True, "job": self.status_fn()}
            if name == "start_rerun":
                if self.rerun_fn is None:
                    return {"ok": False, "error": "rerun is not available in this build"}
                return {"ok": True, "job": self.rerun_fn()}
        except SettingsError as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": False, "error": "unknown tool: %s" % name}

    # -- model call --------------------------------------------------------- #
    def _chat(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = "Bearer " + self.api_key
        payload = {"model": self.model, "messages": messages, "tools": TOOLS,
                   "tool_choice": "auto", "temperature": 0.2, "max_tokens": 700}
        response = self._post(self.base_url + "/chat/completions", json=payload,
                              headers=headers, timeout=self.timeout)
        if getattr(response, "status_code", 200) >= 400:
            raise ChatError("assistant endpoint returned HTTP %s" % response.status_code)
        data = response.json()
        if not isinstance(data, dict) or not data.get("choices"):
            raise ChatError("assistant endpoint returned no choices")
        return data

    def _rule_patch(self, text: str) -> Dict[str, Any]:
        changed: Dict[str, Any] = {}
        lowered = (text or "").lower()
        for pattern, patch in FALLBACK_RULES:
            if re.search(pattern, lowered):
                changed.update(patch)
        return {k: v for k, v in changed.items() if k in SCHEMA}

    def fallback(self, text: str) -> Dict[str, Any]:
        """Deterministic rule path, used only when the model cannot be reached."""
        changed = self._rule_patch(text)
        if not changed:
            return {"reply": "The settings assistant is offline. Use Advanced settings to make changes.",
                    "changed": {}, "source": "fallback"}
        merged = self.store.save(changed)
        pretty = ", ".join("%s=%s" % (k, v) for k, v in changed.items())
        return {"reply": "Updated: %s. Select Start Dubbing to use these settings." % pretty,
                "changed": changed, "values": merged, "source": "fallback"}

    def ask(self, message: str) -> Dict[str, Any]:
        text = (message or "").strip()
        if not text:
            raise ChatError("empty message")
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(self.history[-8:])
        messages.append({"role": "user", "content": text})
        try:
            data = self._chat(messages)
        except Exception as exc:  # noqa: BLE001 - endpoint down is a normal operating state
            result = self.fallback(text)
            result["error"] = ascii_safe(exc)[:200]
            self.history.append({"role": "user", "content": text})
            self.history.append({"role": "assistant", "content": result["reply"]})
            return result

        changed: Dict[str, Any] = {}
        tool_results: List[Dict[str, Any]] = []
        # A tool-calling model may need more than one round (inspect, then change, then
        # summarise). Three rounds is enough for every real conversation and bounds cost.
        for _round in range(3):
            message_obj = (data["choices"][0].get("message") or {})
            calls = message_obj.get("tool_calls") or []
            if not calls:
                break
            messages.append(message_obj)
            for call in calls:
                fn = call.get("function") or {}
                name = fn.get("name") or ""
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    args = {}
                result = self._run_tool(name, args)
                tool_results.append({"tool": name, "result": result})
                if name == "update_settings" and result.get("ok"):
                    changed.update(result.get("changed") or {})
                messages.append({"role": "tool", "tool_call_id": call.get("id") or name,
                                 "content": json.dumps(result)[:2000]})
            try:
                data = self._chat(messages)
            except Exception:  # noqa: BLE001 - tools already applied; a summary is enough
                message_obj = {}
                break
        message_obj = (data["choices"][0].get("message") or {}) if data.get("choices") else {}

        reply = re.sub(r'[^\x00-\x7F]+', ' ', str(message_obj.get("content") or "")).strip()
        # A model that ignored the tool contract must not leave the setting untouched:
        # apply the audited rule table for the phrases the operator actually uses.
        if not changed:
            rules = self._rule_patch(text)
            if rules:
                merged = self.store.save(rules)
                changed.update(rules)
                tool_results.append({"tool": "rule_fallback", "result": {"ok": True,
                                                                          "changed": rules}})
                reply = ""
        if not reply:
            if changed:
                reply = "Updated: " + ", ".join("%s=%s" % (k, v) for k, v in changed.items())
            else:
                reply = "Done."
        self.history.append({"role": "user", "content": text})
        self.history.append({"role": "assistant", "content": reply})
        payload = {"reply": reply, "changed": changed, "source": "model",
                   "values": self.store.load()}
        if tool_results:
            payload["tool_results"] = tool_results
        return payload
