import json
import re
from typing import Any, Dict

import httpx

from . import config

_SYSTEM_PROMPT = (
    "You are a resume parser. Extract the candidate data into JSON only. "
    "Return a single JSON object matching this schema:\n"
    "{\n"
    "  \"language\": \"en\",\n"
    "  \"template\": \"modern\",\n"
    "  \"profile\": {\"name\": \"\", \"email\": \"\", \"phone\": \"\", "
    "\"summary\": \"\", \"location\": \"\", \"linkedin\": \"\", \"website\": \"\"},\n"
    "  \"education\": [{\"id\": \"\", \"school\": \"\", \"degree\": \"\", \"year\": \"\"}],\n"
    "  \"experience\": [{\"id\": \"\", \"company\": \"\", \"role\": \"\", "
    "\"startDate\": \"\", \"endDate\": \"\", \"description\": \"\", "
    "\"highlights\": [\"\"], \"location\": \"\", \"tags\": []}],\n"
    "  \"skills\": [\"\"]\n"
    "}\n"
    "Rules: return valid JSON only, no markdown. Use empty strings or empty arrays when missing. "
    "Dates should be formatted as \"MMM YYYY\" or \"Present\"."
)


class LlamaClientError(RuntimeError):
    pass


def _build_payload(text: str, model: str) -> Dict[str, Any]:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": f"Resume text:\n{text}"},
        ],
        "temperature": 0.2,
        "max_tokens": 2048,
    }


def _request_chat_completion(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    service_name: str,
) -> str:
    try:
        response = httpx.post(url, json=payload, headers=headers, timeout=config.REQUEST_TIMEOUT_SECS)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise LlamaClientError(f"{service_name} request failed: {exc}") from exc

    data = response.json()
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LlamaClientError(f"Unexpected {service_name} response shape") from exc


def _extract_json(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", text)
    if fenced and fenced.group(1):
        return json.loads(fenced.group(1))

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start : end + 1])

    raise json.JSONDecodeError("No JSON object found", text, 0)


def parse_resume(text: str) -> Dict[str, Any]:
    if not text.strip():
        raise LlamaClientError("Empty input")

    url = config.LLAMA_BASE_URL.rstrip("/") + "/v1/chat/completions"
    headers = {}
    if config.LLAMA_API_KEY:
        headers["Authorization"] = f"Bearer {config.LLAMA_API_KEY}"

    payload = _build_payload(text, config.LLAMA_MODEL)
    content = _request_chat_completion(url, payload, headers, "llama.cpp")
    try:
        return _extract_json(content)
    except json.JSONDecodeError as exc:
        raise LlamaClientError("Invalid JSON returned by llama.cpp") from exc


def parse_resume_deepseek(text: str) -> Dict[str, Any]:
    if not text.strip():
        raise LlamaClientError("Empty input")
    if not config.DEEPSEEK_API_KEY:
        raise LlamaClientError("DEEPSEEK_API_KEY is not set for fallback")

    url = config.DEEPSEEK_BASE_URL.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {config.DEEPSEEK_API_KEY}"}
    payload = _build_payload(text, config.DEEPSEEK_MODEL)
    content = _request_chat_completion(url, payload, headers, "deepseek")
    try:
        return _extract_json(content)
    except json.JSONDecodeError as exc:
        raise LlamaClientError("Invalid JSON returned by deepseek") from exc


def parse_resume_with_fallback(text: str) -> Dict[str, Any]:
    try:
        return parse_resume(text)
    except LlamaClientError as exc:
        try:
            return parse_resume_deepseek(text)
        except LlamaClientError as fallback_exc:
            raise LlamaClientError(
                f"{exc}; DeepSeek fallback failed: {fallback_exc}"
            ) from fallback_exc
