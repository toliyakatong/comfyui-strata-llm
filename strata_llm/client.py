"""Small, dependency-free HTTP client for the Strata inference server.

Only the standard library is used.  Proxy environment variables are deliberately ignored
(localhost talking to localhost should never go through a system proxy).

Endpoints used (Strata 0.1.93 / terminal 0.2.x):

* ``GET  /v1/status``            - what the running server serves (model, context, vision, loaded)
* ``POST /v1/tokenize``          - exact prompt token count of a chat request (images included)
* ``POST /v1/chat/completions``  - OpenAI-compatible non-streaming chat completion
* ``POST /unload?wait=<s>``      - release the model (GPU/RAM) between requests (JSON control endpoint)
"""
from __future__ import annotations

import json
import os
import socket
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

USER_AGENT = "comfyui-strata-llm/1.0"

DEFAULT_TIMEOUT_S = 5.0
PROBE_TIMEOUT_S = 4.0
TOKENIZE_TIMEOUT_S = 180.0
UNLOAD_WAIT_S = 60.0


def _env_timeout(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


#: How long one inference may take (cold model start + prefill + thinking + answer).
CHAT_TIMEOUT_S = _env_timeout("STRATA_CHAT_TIMEOUT_S", 1800.0)


class StrataError(RuntimeError):
    """A failure while talking to Strata.  The message is meant to be shown to the user as is."""


class StrataConnectionError(StrataError):
    """Strata could not be reached at all (connection refused, reset, timeout): nothing answered."""


def normalize_root(base_url: str) -> str:
    """``http://127.0.0.1:8080`` (also accepts the ``/v1`` form) -> ``http://127.0.0.1:8080``."""
    text = (base_url or "").strip()
    if not text:
        raise StrataError("未配置 Strata 服务地址")
    if "://" not in text:
        text = "http://" + text
    parts = urllib.parse.urlsplit(text)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise StrataError(f"Strata 服务地址无效：{base_url!r}（应形如 http://127.0.0.1:8080）")
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3].rstrip("/")
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def _decode(raw: bytes, *, quiet: bool = False) -> Any:
    try:
        return json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        if quiet:
            return None
        text = raw.decode("utf-8", errors="replace").strip()
        raise StrataError(f"Strata 返回了无法解析的响应：{text[:300] or '(空响应)'}") from None


def _http_error_message(code: int, raw: bytes) -> str:
    data = _decode(raw, quiet=True)
    message = ""
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            message = str(err.get("message") or err.get("type") or "").strip()
        elif isinstance(err, str):
            message = err.strip()
        if not message:
            message = str(data.get("message") or data.get("detail") or "").strip()
    if not message:
        message = raw.decode("utf-8", errors="replace").strip()[:600] or "(空响应)"
    if code == 401:
        message = f"Strata 服务要求有效的 API Key（{message}）；请在「Strata 配置」节点填写 api_key"
    return f"Strata 返回 HTTP {code}：{message}"


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and value > 0:
        return int(value)
    return None


class StrataClient:
    def __init__(self, base_url: str, api_key: str = "", timeout: float = DEFAULT_TIMEOUT_S):
        self.root = normalize_root(base_url)
        self.api_key = (api_key or "").strip()
        self.timeout = float(timeout)
        # ProxyHandler({}) disables system/env proxies for this opener (localhost stays direct).
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    # ------------------------------------------------------------------ transport
    def _send(self, method: str, path: str, body: Any = None, timeout: float | None = None) -> tuple[int, bytes]:
        """-> (HTTP status, raw body).  Transport failures raise StrataError."""
        url = self.root + path
        data = None
        headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        wait = float(timeout or self.timeout)
        try:
            with self._opener.open(request, timeout=wait) as response:
                return int(response.status), response.read()
        except urllib.error.HTTPError as exc:
            try:
                raw = exc.read()
            except Exception:  # noqa: BLE001 - body already gone; status is what matters
                raw = b""
            return int(exc.code), raw
        except urllib.error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, (TimeoutError, socket.timeout)):
                raise StrataConnectionError(
                    f"连接 Strata 超时（{self.root}，{wait:.0f}s）：服务可能尚未就绪或正在启动") from None
            reason_text = str(reason).strip().rstrip("。.")
            raise StrataConnectionError(
                f"无法连接 Strata 服务（{self.root}）：{reason_text}。请确认 Strata 已启动，且端口与所选配置一致；"
                f"也可在「Strata 配置」节点填写 base_url 覆盖。") from None
        except (TimeoutError, socket.timeout):
            raise StrataConnectionError(f"等待 Strata 响应超时（{self.root}，{wait:.0f}s）：{path}") from None
        except OSError as exc:
            raise StrataConnectionError(f"请求 Strata 失败（{self.root}{path}）：{exc}") from None

    # ------------------------------------------------------------------ API
    def get_status(self, timeout: float = PROBE_TIMEOUT_S) -> dict:
        """GET /v1/status (falls back to /health on servers that do not have it)."""
        code, raw = self._send("GET", "/v1/status", timeout=timeout)
        if code == 404:
            code, raw = self._send("GET", "/health", timeout=timeout)
            if code >= 400:
                raise StrataError(_http_error_message(code, raw))
            health = _decode(raw)
            if not isinstance(health, dict):
                raise StrataError("Strata /health 返回了无法识别的响应")
            ctx = _positive_int(health.get("max_context"))
            return {
                "service": health.get("service") or "strata",
                "model": health.get("model"),
                "loaded": bool(health.get("loaded", True)),
                "context": {"native": ctx, "max_positions": ctx},
                "cache_max_tokens": ctx,
                "vision": {"enabled": bool(health.get("images"))},
                "auto_load": True,
            }
        if code >= 400:
            raise StrataError(_http_error_message(code, raw))
        data = _decode(raw)
        if not isinstance(data, dict):
            raise StrataError("Strata /v1/status 返回了无法识别的响应")
        return data

    def tokenize(self, messages: list, reasoning_effort: str | None = None,
                 timeout: float = TOKENIZE_TIMEOUT_S) -> int:
        """Exact number of prompt tokens the chat request would occupy (images included)."""
        body: dict[str, Any] = {"messages": messages}
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
        code, raw = self._send("POST", "/v1/tokenize", body, timeout=timeout)
        if code >= 400:
            raise StrataError(_http_error_message(code, raw))
        data = _decode(raw)
        count = data.get("count") if isinstance(data, dict) else None
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise StrataError("Strata /v1/tokenize 返回了无法识别的计数")
        return count

    def chat(self, messages: list, *, max_tokens: int, model: str | None = None,
             reasoning_effort: str | None = None, seed: int | None = None,
             timeout: float | None = None) -> dict:
        """POST /v1/chat/completions without streaming; returns the parsed answer."""
        payload: dict[str, Any] = {
            "messages": messages,
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        if model:
            payload["model"] = model
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        if seed is not None:
            payload["seed"] = int(seed)
        code, raw = self._send("POST", "/v1/chat/completions", payload,
                               timeout=timeout or CHAT_TIMEOUT_S)
        if code >= 400:
            raise StrataError(_http_error_message(code, raw))
        data = _decode(raw)
        if not isinstance(data, dict):
            raise StrataError("Strata /v1/chat/completions 返回了无法识别的响应")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise StrataError("Strata 返回了空的 choices（没有生成任何结果）")
        choice = choices[0]
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        content = message.get("content")
        if content is None:
            content = ""
        elif isinstance(content, list):
            content = "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
        elif not isinstance(content, str):
            content = str(content)
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        if not isinstance(reasoning, str):
            reasoning = str(reasoning)
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        return {
            "content": content,
            "reasoning": reasoning,
            "finish_reason": choice.get("finish_reason"),
            "usage": usage,
            "timings": data.get("timings") if isinstance(data.get("timings"), dict) else None,
            "model": data.get("model"),
        }

    def unload(self, wait_s: float = UNLOAD_WAIT_S) -> str:
        """POST /unload (JSON control endpoint).  -> "unloaded" | "not loaded" | "busy" | "unsupported" | ..."""
        wait = max(0.0, float(wait_s or 0))
        path = "/unload" + (f"?wait={wait:g}" if wait > 0 else "")
        code, raw = self._send("POST", path, {}, timeout=max(15.0, wait + 15.0))
        data = _decode(raw, quiet=True)
        if code == 409:
            status = data.get("status") if isinstance(data, dict) else None
            return str(status or "busy")
        if code >= 400:
            raise StrataError(_http_error_message(code, raw))
        if not isinstance(data, dict):
            raise StrataError("Strata /unload 返回了无法识别的响应")
        return str(data.get("status") or "unknown")
