"""Stage 5 - anime-style Hindi translation with emotion and non-speech tagging.

Contract with the LLM (batched JSON):
    [{"id": 12, "hindi": "...", "keep_original": false, "exaggeration": 0.5}, ...]

Rules:
  * non-speech (laugh, scream, grunt, gasp, cry, crowd) -> keep_original true, hindi ""
  * exaggeration 0.3 calm / 0.5 normal / 0.85 shouting, battle, dramatic
  * Hindi text stays inside JSON only; it is never written to code or logs
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from common import (PipelineError, ascii_safe, chunked, clamp_exaggeration, ensure_dirs,
                    file_fingerprint, log, mark_done, normalize_translation_items, read_json,
                    validate_translation_payload, write_json)

SYSTEM_PROMPT = (
    "You are a professional anime dubbing adapter for Hindi audiences. "
    "For each subtitle segment you receive, produce natural, conversational Hindi that an "
    "Indian voice actor would actually say in an anime - not literal translation, not formal "
    "shounen-narration prose. Keep character names, honorifics and made-up technique names in "
    "their original romanized form. Keep the line short enough to be spoken in the same "
    "duration as the original. "
    "Match the original speaking rate: roughly three to four Hindi syllables per second "
    "of the segment duration, so a 3 second line is a full sentence and not a fragment - "
    "dubbing that leaves long silences sounds out of sync. "
    "If a segment is not speech (laughing, screaming, battle grunts, gasping, crying, crowd "
    "noise, song vocals) set keep_original to true and leave hindi empty. "
    "Set exaggeration per segment: 0.3 calm narration, 0.5 normal conversation, 0.85 for "
    "shouting, rage, battle cries or dramatic reveals. "
    'Reply with a JSON object of the form {"lines": [...]} where every input id appears '
    'exactly once and every object contains exactly these keys: "id", "hindi", '
    '"keep_original", "exaggeration".'
)


def build_request(segments: Sequence[Dict[str, Any]], model: str,
                  api_mode: str = "chat_completions", english_subtitles: bool = False) -> Dict[str, Any]:
    """Build the request payload for one batch (OpenAI chat or Anthropic messages shape)."""
    compact = [{"id": int(s["id"]), "speaker": s.get("speaker", ""),
                "start": s.get("start", 0.0), "end": s.get("end", 0.0),
                "duration": round(float(s.get("end", 0.0)) - float(s.get("start", 0.0)), 2),
                "text": s.get("text", "")} for s in segments]
    user = ("Translate these anime dialogue segments into Hindi. Return JSON only.\n"
            + json.dumps(compact, ensure_ascii=True))
    prompt = SYSTEM_PROMPT
    if english_subtitles:
        prompt += ' Include an "english" field with plain ASCII English dialogue for subtitles.'
    if api_mode == "anthropic_messages":
        return {
            "model": model,
            "max_tokens": 8000,
            "temperature": 0.4,
            "system": prompt,
            "messages": [{"role": "user", "content": user}],
        }
    return {
        "model": model,
        "temperature": 0.4,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": prompt},
                     {"role": "user", "content": user}],
    }


def request_target(base_url: str, api_mode: str) -> str:
    """Resolve the full endpoint URL for the configured wire shape."""
    base = (base_url or "").rstrip("/")
    if api_mode == "anthropic_messages":
        return base + ("" if base.endswith("/messages") else "/v1/messages"
                       if not base.endswith("/v1") else "/messages")
    return base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions")


def request_headers(api_key: str, api_mode: str) -> Dict[str, str]:
    headers = {"Content-Type": "application/json", "User-Agent": "AniDub-AI/0.1"}
    if api_mode == "anthropic_messages":
        headers["anthropic-version"] = "2023-06-01"
        if api_key:
            headers["x-api-key"] = api_key
        return headers
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    return headers


def extract_content(body: str, api_mode: str) -> str:
    """Pull the assistant text out of either response envelope."""
    try:
        envelope = json.loads(body)
    except json.JSONDecodeError as exc:
        raise PipelineError("LLM envelope is not JSON: %s" % ascii_safe(exc)) from exc
    if api_mode == "anthropic_messages":
        blocks = envelope.get("content") or []
        parts = [b.get("text", "") for b in blocks if isinstance(b, dict)
                 and b.get("type") == "text"]
        if not parts:
            raise PipelineError("anthropic envelope has no text block")
        return "".join(parts)
    try:
        return envelope["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise PipelineError("unexpected LLM envelope: %s" % ascii_safe(exc)) from exc


def parse_response(body: str) -> List[Dict[str, Any]]:
    """Extract the JSON list from a model answer, tolerating a {"lines": [...]} wrapper."""
    text = (body or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.+?)\s*```", text, re.S)
    if fenced:
        text = fenced.group(1)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PipelineError("LLM did not return JSON: %s" % ascii_safe(exc)) from exc
    if isinstance(data, dict):
        for key in ("lines", "segments", "data", "items"):
            if isinstance(data.get(key), list):
                return data[key]
        raise PipelineError("LLM JSON has no line list")
    if isinstance(data, list):
        return data
    raise PipelineError("LLM JSON is neither a list nor an object")


def _post(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: int) -> str:
    import urllib.error
    import urllib.request

    request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                     headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        detail = ascii_safe(exc.read().decode("utf-8", "replace"))[:300]
        raise PipelineError("LLM HTTP %s: %s" % (exc.code, detail)) from exc
    except Exception as exc:  # noqa: BLE001
        raise PipelineError("LLM request failed: %s" % ascii_safe(exc)[:200]) from exc


def translate(workdir: Path, asr: Dict[str, Any], config: Dict[str, Any],
              force: bool = False) -> Dict[str, Any]:
    dirs = ensure_dirs(workdir)
    out_path = Path(dirs["tts"]) / "lines.json"
    segments: List[Dict[str, Any]] = list(asr.get("segments") or [])
    if not segments:
        raise PipelineError("stage 5 has no segments to translate")

    max_segments = int(config.get("max_segments") or 0)
    if max_segments > 0:
        segments = segments[:max_segments]
        log("smoke-test mode: translating only the first %d segments" % max_segments, "stage5")

    if not force and out_path.is_file():
        cached = read_json(out_path, {})
        if cached.get("lines"):
            log("reusing %d translated lines" % len(cached["lines"]), "stage5")
            return cached

    base_url = (config.get("llm_base_url") or "").rstrip("/")
    api_key = config.get("llm_api_key") or ""
    model = config.get("llm_model") or "gpt-4o-mini"
    timeout = int(config.get("llm_timeout_seconds") or 180)
    api_mode = (config.get("llm_api_mode") or "chat_completions").strip()
    if api_mode not in ("chat_completions", "anthropic_messages"):
        raise PipelineError("llm_api_mode must be chat_completions or anthropic_messages")
    if not base_url:
        raise PipelineError("llm_base_url is not configured")
    url = request_target(base_url, api_mode)
    headers = request_headers(api_key, api_mode)

    default_exag = float(config.get("exaggeration_default") or 0.5)
    results: List[Dict[str, Any]] = []
    for batch_index, batch in enumerate(chunked(segments, int(config.get("llm_batch_segments") or 40))):
        payload = build_request(batch, model, api_mode, bool(config.get("studio_exports")))
        body = _post(url, headers, payload, timeout)
        content = extract_content(body, api_mode)

        items = parse_response(content)
        items = normalize_translation_items(items)
        ids = [int(seg["id"]) for seg in batch]
        ok, errors = validate_translation_payload(items, ids)
        if not ok:
            raise PipelineError("translation schema rejected: %s" % "; ".join(errors[:4]))

        by_id = {int(item["id"]): item for item in items}
        for seg in batch:
            item = by_id[int(seg["id"])]
            keep = bool(item["keep_original"])
            results.append({
                "id": int(seg["id"]),
                "speaker": seg.get("speaker"),
                "start": seg.get("start"),
                "end": seg.get("end"),
                "source_text": seg.get("text"),
                "hindi": "" if keep else str(item["hindi"]).strip(),
                "keep_original": keep,
                "exaggeration": clamp_exaggeration(item["exaggeration"], default_exag),
                "overlap": bool(seg.get("overlap")),
            })
            if config.get("studio_exports") and isinstance(item.get("english"), str):
                results[-1]["english"] = re.sub(r'[^\x00-\x7F]+', ' ', str(item["english"])).strip()
        log("batch %d translated (%d lines)" % (batch_index + 1, len(batch)), "stage5")

    payload = {"lines": results, "line_count": len(results),
               "kept_original": sum(1 for r in results if r["keep_original"]),
               "model": model}
    write_json(out_path, payload)
    mark_done(workdir, "stage5", file_fingerprint([Path(workdir) / "asr" / "segments.json"]),
              {"lines": len(results), "kept_original": payload["kept_original"]})
    log("translation done: %d lines, %d kept in original audio"
        % (len(results), payload["kept_original"]), "stage5")
    return payload
