"""Providers: Gemini, Anthropic and anything that speaks the OpenAI chat format (OpenAI, DeepSeek, Groq, OpenRouter, Ollama, vLLM, LM Studio...).

Keys are read from the environment when the provider is used, never stored in the object and never printed.
`images` may be file paths, raw bytes, or (bytes, mime) tuples.
"""
import base64
import mimetypes
import os
import time
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from . import _http
from .core import Blocked, Reply


def _image(item: Any) -> Tuple[str, str]:
    """-> (base64 text, mime type)"""
    if isinstance(item, tuple):
        data, mime = item
    elif isinstance(item, (bytes, bytearray)):
        data, mime = bytes(item), "image/jpeg"
    else:
        p = Path(item)
        data, mime = p.read_bytes(), mimetypes.guess_type(p.name)[0] or "image/jpeg"
    return base64.b64encode(data).decode("ascii"), mime


class Provider:
    name = "provider"
    vision = True

    def complete(self, prompt: str, *, system=None, images=None, json=False, max_tokens=None, temperature=None, timeout=60) -> Reply:
        raise NotImplementedError

    def _key(self, env: str, required: bool = True) -> str:
        k = os.environ.get(env, "")
        if required and not k:
            raise RuntimeError(f"no key: set {env}")
        return k


class Gemini(Provider):
    """Google Gemini. `models` are tried in order: a model that says 429 (quota) / 404 / 503 hands over to the next one."""
    name = "gemini"
    DEFAULT_MODELS = ["gemini-flash-latest", "gemini-flash-lite-latest", "gemini-2.5-flash-lite"]

    def __init__(self, models: Optional[Sequence[str]] = None, key_env: str = "GEMINI_API_KEY", thinking: bool = False,
                 media_resolution: str = ""):
        """media_resolution: e.g. "MEDIA_RESOLUTION_LOW" reads pictures at low resolution (about a quarter of the tokens)."""
        self.models = list(models or ([os.environ["GEMINI_MODEL"]] if os.environ.get("GEMINI_MODEL") else []) + self.DEFAULT_MODELS)
        self.key_env, self.thinking, self.media_resolution = key_env, thinking, media_resolution

    def complete(self, prompt, *, system=None, images=None, json=False, max_tokens=None, temperature=None, timeout=60) -> Reply:
        key = self._key(self.key_env)
        parts: List[dict] = [{"text": prompt}]
        for im in images or []:
            b64, mime = _image(im)
            parts.append({"inline_data": {"mime_type": mime, "data": b64}})
        body: dict = {"contents": [{"parts": parts}]}
        if system:
            body["system_instruction"] = {"parts": [{"text": system}]}
        gen: dict = {}
        if json:
            gen["responseMimeType"] = "application/json"
        if max_tokens:
            gen["maxOutputTokens"] = int(max_tokens)
        if temperature is not None:
            gen["temperature"] = temperature
        if self.media_resolution:
            gen["mediaResolution"] = self.media_resolution
        if not self.thinking:
            gen["thinkingConfig"] = {"thinkingBudget": 0}                   # thinking tokens are billed and rarely needed
        if gen:
            body["generationConfig"] = gen
        last = ""
        for m in self.models:
            for attempt in range(2):
                status, data = _http.post_json(f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent",
                                               {"x-goog-api-key": key}, body, timeout)
                if status == 200:
                    block = (data.get("promptFeedback") or {}).get("blockReason") or ((data.get("candidates") or [{}])[0].get("finishReason") == "SAFETY" and "SAFETY")
                    if block:                                               # Gemini itself refused to look at / answer this: not a failure to retry elsewhere
                        raise Blocked(f"blocked by Gemini's own safety filter ({block})")
                    try:
                        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                    except (KeyError, IndexError, TypeError):
                        text = ""
                    if text:
                        u = data.get("usageMetadata") or {}
                        tin = int(u.get("promptTokenCount") or 0)
                        return Reply(text, self.name, m, tin, max(int(u.get("totalTokenCount") or 0) - tin, int(u.get("candidatesTokenCount") or 0)))
                    last = f"{m}: empty answer"
                    break
                last = f"{m}: HTTP {status}"
                if status == 400 and "thinkingConfig" in gen:                # a few models refuse "thinking off": ask the normal way
                    gen.pop("thinkingConfig")
                    continue
                if status in (404, 429):
                    break
                time.sleep(1.5)
        raise RuntimeError(f"all Gemini models failed ({last})")


class OpenAICompat(Provider):
    """Any server with POST {base_url}/chat/completions (OpenAI, DeepSeek, Groq, OpenRouter, Ollama, vLLM, LM Studio...)."""

    def __init__(self, name: str, base_url: str, model: str, key_env: str = "", vision: bool = False, key_required: bool = True,
                 json_wrap: bool = False):
        self.name, self.base_url, self.model, self.key_env, self.vision = name, base_url.rstrip("/"), model, key_env, vision
        self.key_required, self.json_wrap = key_required, json_wrap

    def complete(self, prompt, *, system=None, images=None, json=False, max_tokens=None, temperature=None, timeout=60) -> Reply:
        key = self._key(self.key_env, self.key_required) if self.key_env else ""
        text = prompt
        if json and self.json_wrap:                                          # some servers only allow an object in JSON mode
            text += '\n\nReturn your answer as a JSON object of the form {"result": <the JSON you were asked for>}.'
        content: Any = text
        if images:
            content = [{"type": "text", "text": text}] + [{"type": "image_url", "image_url": {"url": "data:%s;base64,%s" % (m, b)}}
                                                           for b, m in (_image(i) for i in images)]
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
        body: dict = {"model": self.model, "messages": msgs, "stream": False}
        if json:
            body["response_format"] = {"type": "json_object"}
        if max_tokens:
            body["max_tokens"] = int(max_tokens)
        if temperature is not None:
            body["temperature"] = temperature
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        last = ""
        for attempt in range(2):
            status, data = _http.post_json(f"{self.base_url}/chat/completions", headers, body, timeout)
            if status == 200:
                try:
                    out = (data["choices"][0]["message"]["content"] or "").strip()
                except (KeyError, IndexError, TypeError):
                    out = ""
                if out:
                    if json and self.json_wrap:
                        import json as _j
                        try:
                            obj = _j.loads(out)
                            out = _j.dumps(obj["result"] if isinstance(obj, dict) and "result" in obj else obj)
                        except ValueError:
                            pass
                    u = data.get("usage") or {}
                    return Reply(out, self.name, self.model, int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0))
                last = "empty answer"
                continue
            last = f"HTTP {status}"
            if status in (400, 401, 402, 403, 404):                          # retrying will not help (bad key, no balance, wrong model)
                break
        raise RuntimeError(f"{self.name} failed ({last})")


class Anthropic(Provider):
    """Anthropic Claude (Messages API)."""
    name = "anthropic"

    def __init__(self, model: str = "", key_env: str = "ANTHROPIC_API_KEY", max_tokens: int = 1800):
        self.model = model or os.environ.get("ANTHROPIC_MODEL") or "claude-sonnet-5-5"
        self.key_env, self.default_max = key_env, max_tokens

    def complete(self, prompt, *, system=None, images=None, json=False, max_tokens=None, temperature=None, timeout=60) -> Reply:
        key = self._key(self.key_env)
        content: List[dict] = [{"type": "image", "source": {"type": "base64", "media_type": m, "data": b}} for b, m in (_image(i) for i in images or [])]
        content.append({"type": "text", "text": prompt})
        sysmsg = (system or "") + ("\nReply with one JSON value and nothing else." if json else "")
        body: dict = {"model": self.model, "max_tokens": int(max_tokens or self.default_max), "messages": [{"role": "user", "content": content}]}
        if sysmsg.strip():
            body["system"] = sysmsg.strip()
        if temperature is not None:
            body["temperature"] = temperature
        last = ""
        for attempt in range(2):
            status, data = _http.post_json("https://api.anthropic.com/v1/messages",
                                           {"x-api-key": key, "anthropic-version": "2023-06-01"}, body, timeout)
            if status == 200:
                out = "".join(b.get("text", "") for b in (data.get("content") or []) if isinstance(b, dict) and b.get("type") == "text").strip()
                if out:
                    u = data.get("usage") or {}
                    return Reply(out, self.name, self.model, int(u.get("input_tokens") or 0), int(u.get("output_tokens") or 0))
                last = "empty answer"
                continue
            last = f"HTTP {status}"
            if status in (400, 401, 403, 404):
                break
        raise RuntimeError(f"anthropic failed ({last})")


# ---- ready-made presets (all read their key from the environment)
def gemini(models: Optional[Sequence[str]] = None, **kw) -> Gemini:
    return Gemini(models, **kw)


def deepseek(model: str = "", base_url: str = "") -> OpenAICompat:
    return OpenAICompat("deepseek", base_url or os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com",
                        model or os.environ.get("DEEPSEEK_MODEL") or "deepseek-chat", "DEEPSEEK_API_KEY", vision=False, json_wrap=True)


def openai(model: str = "gpt-4o-mini", base_url: str = "https://api.openai.com/v1") -> OpenAICompat:
    return OpenAICompat("openai", base_url, model, "OPENAI_API_KEY", vision=True)


def groq(model: str = "llama-3.3-70b-versatile") -> OpenAICompat:
    return OpenAICompat("groq", "https://api.groq.com/openai/v1", model, "GROQ_API_KEY", vision=False)


def openrouter(model: str = "openai/gpt-4o-mini") -> OpenAICompat:
    return OpenAICompat("openrouter", "https://openrouter.ai/api/v1", model, "OPENROUTER_API_KEY", vision=True)


def ollama(model: str = "llama3.2", base_url: str = "http://localhost:11434/v1", vision: bool = False) -> OpenAICompat:
    return OpenAICompat("ollama", base_url, model, "", vision=vision, key_required=False)


def anthropic(model: str = "", **kw) -> Anthropic:
    return Anthropic(model, **kw)
